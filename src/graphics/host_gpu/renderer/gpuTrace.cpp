#include "graphics/host_gpu/renderer/gpuTrace.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fmt/format.h>
#include <iterator>
#include <string>

namespace Libs::Graphics::GpuTrace {
namespace {

constexpr uint32_t RingSize = 64;

// Seqlock: the dump can read while another thread records, and only consistent slots are shown.
struct Slot {
	std::atomic<uint32_t> sequence {0};
	Entry                 entry {};
};

Slot                  g_ring[RingSize];
std::atomic<uint64_t> g_records {0};
std::atomic<uint64_t> g_last_submit_tick {0};

const char* KindName(Kind kind) {
	switch (kind) {
		case Kind::DrawIndexed: return "drawIndexed";
		case Kind::DrawAuto: return "drawAuto";
		case Kind::DrawIndexedIndirect: return "drawIndexedIndirect";
		case Kind::DrawIndirect: return "drawIndirect";
		case Kind::DispatchDirect: return "dispatchDirect";
		case Kind::DispatchIndirect: return "dispatchIndirect";
		case Kind::Submit: return "submit";
	}
	return "unknown";
}

const char* StageName(Stage stage) {
	switch (stage) {
		case Stage::None: return "none";
		case Stage::Vs: return "vs";
		case Stage::Ls: return "ls";
		case Stage::Hs: return "hs";
		case Stage::Tes: return "tes";
		case Stage::Ps: return "ps";
		case Stage::Cs: return "cs";
		case Stage::Mesh: return "mesh";
	}
	return "unknown";
}

bool ReadSlot(uint64_t ticket, Entry& entry) {
	auto&      slot     = g_ring[ticket % RingSize];
	const auto expected = static_cast<uint32_t>(ticket * 2u + 2u);
	for (uint32_t attempt = 0; attempt < 4; attempt++) {
		if (slot.sequence.load(std::memory_order_acquire) != expected) {
			return false;
		}
		entry = slot.entry;
		if (slot.sequence.load(std::memory_order_acquire) == expected) {
			return true;
		}
	}
	return false;
}

} // namespace

void SetStage(Entry& entry, const ShaderStageRuntime& runtime, Stage stage, uint64_t shader_addr) {
	if (!runtime) {
		return;
	}
	const auto& program     = runtime.module->info;
	const auto& images      = program.info.images;
	const auto& resources   = *runtime.resources;
	entry.stage             = stage;
	entry.shader_hash       = program.shader_hash;
	entry.module_id         = runtime.module->id;
	entry.shader_addr       = shader_addr;
	entry.snapshot_mismatch = resources.images.size() != images.size();
	for (uint32_t i = 0; i < images.size(); i++) {
		const auto& image = images[i];
		if (!image.written || !image.atomic) {
			continue;
		}
		if (entry.image_count >= MaxImages) {
			entry.images_truncated = true;
			break;
		}
		auto& info    = entry.images[entry.image_count++];
		info.index    = i;
		info.atomic64 = image.atomic64;
		if (i < resources.images.size()) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			info.format      = static_cast<uint32_t>(descriptor.Format());
			info.address     = descriptor.Base40();
			info.unsupported = !ShaderRecompiler::IR::IsSupportedAtomicImageFormat(
			    descriptor.Format(), image.atomic64);
		} else {
			info.unsupported = true;
		}
	}
}

void Record(const Entry& entry) {
	if (entry.kind == Kind::Submit) {
		g_last_submit_tick.store(entry.tick, std::memory_order_release);
	}
	const auto ticket = g_records.fetch_add(1, std::memory_order_relaxed);
	auto&      slot   = g_ring[ticket % RingSize];
	slot.sequence.store(static_cast<uint32_t>(ticket * 2u + 1u), std::memory_order_relaxed);
	slot.entry = entry;
	slot.sequence.store(static_cast<uint32_t>(ticket * 2u + 2u), std::memory_order_release);
}

void Dump(const char* result, uint64_t wait_tick, uint64_t known_tick, uint64_t last_tick) {
	const auto  records   = g_records.load(std::memory_order_acquire);
	const auto  submitted = g_last_submit_tick.load(std::memory_order_acquire);
	std::string text;
	fmt::format_to(std::back_inserter(text),
	               "[GPUTRACE] gpu lost: result={} wait_tick={} known_tick={} last_tick={} "
	               "last_submit_tick={} entries={}\n",
	               result, wait_tick, known_tick, last_tick, submitted, records);
	const auto shown = std::min<uint64_t>(records, RingSize);
	for (uint64_t i = 0; i < shown; i++) {
		const auto ticket = records - 1 - i;
		Entry      entry;
		if (!ReadSlot(ticket, entry)) {
			fmt::format_to(std::back_inserter(text), "[GPUTRACE] #{} ticket={} (overwritten)\n", i,
			               ticket);
			continue;
		}
		// The newest submit covers every recorded command whose tick it already assigned.
		const auto is_submitted = entry.tick != 0 && entry.tick <= submitted;
		fmt::format_to(std::back_inserter(text),
		               "[GPUTRACE] #{} ticket={} st={} frame={} tick={} known={} kind={} "
		               "stage={} hash=0x{:016x} mod=0x{:016x} addr=0x{:016x} pipe=0x{:016x} "
		               "count={}/{}/{} args=0x{:016x} modsnap={} imgs={}",
		               i, ticket, is_submitted ? 1 : 0, entry.frame, entry.tick, entry.known_tick,
		               KindName(entry.kind), StageName(entry.stage), entry.shader_hash,
		               entry.module_id, entry.shader_addr, entry.pipeline, entry.count[0],
		               entry.count[1], entry.count[2], entry.args_addr,
		               entry.snapshot_mismatch ? 1 : 0, entry.image_count);
		if (entry.skipped) {
			text += " skip=1";
		}
		if (entry.images_truncated) {
			text += '+';
		}
		for (uint32_t image = 0; image < entry.image_count; image++) {
			const auto& info = entry.images[image];
			fmt::format_to(std::back_inserter(text), " [{} fmt={} addr=0x{:016x} unsup={} a64={}]",
			               info.index, info.format, info.address, info.unsupported ? 1 : 0,
			               info.atomic64 ? 1 : 0);
		}
		text += '\n';
	}
	if (records == 0) {
		text += "[GPUTRACE] ring empty\n";
	}
	Log::WriteToConsoleAndLog(text);
}

} // namespace Libs::Graphics::GpuTrace
