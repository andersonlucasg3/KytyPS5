#include "graphics/guest_gpu/command_processor/pipelinePrefetch.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "libs/agc.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr uint32_t DefaultLookaheadWindowDwords = 2048;
constexpr uint32_t DefaultLookaheadWindowEvents = 32;
constexpr uint32_t MaxSkipLogs                  = 64;

// Scan window of the lookahead: KYTY_LOOKAHEAD_DWORDS (clamped to 256..65536) and
// KYTY_LOOKAHEAD_EVENTS (clamped to 4..4096). Read once and logged once for the run.
struct LookaheadWindow {
	uint32_t dwords = DefaultLookaheadWindowDwords;
	uint32_t events = DefaultLookaheadWindowEvents;
};

const LookaheadWindow& GetLookaheadWindow() {
	static const LookaheadWindow window = [] {
		const auto read = [](const char* name, uint32_t fallback, uint32_t min, uint32_t max) {
			const char* value = std::getenv(name);
			if (value == nullptr || value[0] == '\0') {
				return fallback;
			}
			char*      end    = nullptr;
			const auto parsed = std::strtoul(value, &end, 10);
			if (end == value || *end != '\0') {
				return fallback;
			}
			return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, min, max));
		};
		LookaheadWindow result;
		result.dwords = read("KYTY_LOOKAHEAD_DWORDS", DefaultLookaheadWindowDwords, 256, 65536);
		result.events = read("KYTY_LOOKAHEAD_EVENTS", DefaultLookaheadWindowEvents, 4, 4096);
		LOGF("GPU: pipeline prefetch lookahead window dw=%" PRIu32 " events=%" PRIu32 "\n",
		     result.dwords, result.events);
		return result;
	}();
	return window;
}

// Sets the lookahead's shader cache policy for one scan and restores it on every exit.
class LookaheadCacheOnlyScope {
public:
	explicit LookaheadCacheOnlyScope(bool cache_only): m_set(cache_only) {
		if (m_set) {
			SetLookaheadCacheOnly(true);
		}
	}
	~LookaheadCacheOnlyScope() {
		if (m_set) {
			SetLookaheadCacheOnly(false);
		}
	}
	KYTY_CLASS_NO_COPY(LookaheadCacheOnlyScope);

private:
	bool m_set;
};

bool IsDrawOpcode(uint32_t opcode) {
	switch (opcode) {
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_AUTO:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_MULTI_INST: return true;
		default: return false;
	}
}

bool IsDispatchOpcode(uint32_t opcode) {
	return opcode == Pm4::IT_DISPATCH_DIRECT || opcode == Pm4::IT_DISPATCH_INDIRECT;
}

// Packets whose handlers only order GPU work or touch guest memory and caches, never the render
// state a pipeline key is built from. The scan advances over them without running the handler.
bool IsStateNeutralOpcode(uint32_t opcode) {
	switch (opcode) {
		// CpOpEventWrite: TriggerEvent writes occlusion results/labels, no render registers.
		case Pm4::IT_EVENT_WRITE:
		// CpOpReleaseMem: labels, occlusion counters and scheduler flushes, no render registers.
		case Pm4::IT_RELEASE_MEM:
		// CpOpMemSemaphore: guest counter and PM4 suspension, no render registers.
		case Pm4::IT_MEM_SEMAPHORE:
		// CpOpAcquireMem: texture writeback only.
		case Pm4::IT_ACQUIRE_MEM:
		// No handler: the real path rejects it, so it never mutates render state.
		case Pm4::IT_SURFACE_SYNC:
		// CpOpGetLodStats: mip statistics and the guest report buffer only.
		case Pm4::IT_GET_LOD_STATS: return true;
		default: return false;
	}
}

// Packets that make later execution depend on the guest or that have side effects.
bool IsLookaheadStopOpcode(uint32_t opcode) {
	switch (opcode) {
		case Pm4::IT_INDIRECT_BUFFER:
		case Pm4::IT_COND_EXEC:
		case Pm4::IT_WAIT_REG_MEM:
		case Pm4::IT_WAIT_REG_MEM_64:
		case Pm4::IT_WRITE_DATA:
		case Pm4::IT_DMA_DATA:
		case Pm4::IT_COPY_DATA:
		case Pm4::IT_CLEAR_STATE:
		case Pm4::IT_REWIND:
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
		case Pm4::IT_SET_PREDICATION:
		case Pm4::IT_SET_CONFIG_REG:
		case Pm4::IT_SET_QUEUE_REG:
		case Pm4::IT_CONTEXT_CONTROL:
		case Pm4::IT_CP_DMA:
		case Pm4::IT_DISPATCH_DRAW: return true;
		default: return false;
	}
}

// Mirrors graphicsRun.cpp: IndirectDrawOffsets. False when the GPU cannot read the records and
// the real path writes their offsets into the shader's user SGPRs.
bool LookaheadIndirectOffsets(const IndirectDrawRegisters& registers,
                              ShaderIndirectOffsets&       offsets) {
	offsets = {};
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void LogGraphicsKey(const GraphicsPipelineKey& key) {
	const auto hash = XXH3_64bits(&key, sizeof(key));

	static std::unordered_set<uint64_t> logged;
	if (!logged.insert(hash).second) {
		return;
	}
	LOGF("PSO prefetch: graphics key=0x%016" PRIx64 " stages=(0x%016" PRIx64 ",0x%016" PRIx64
	     ",0x%016" PRIx64 ",0x%016" PRIx64 ")"
	     " colors=%" PRIu32 " depth=0x%08" PRIx32 " samples=%" PRIu32 " topology=%" PRIu32 "\n",
	     hash, key.stage_ids[0], key.stage_ids[1], key.stage_ids[2], key.stage_ids[3],
	     key.rendering.color_count, static_cast<uint32_t>(key.rendering.depth_format),
	     key.static_params.samples, static_cast<uint32_t>(key.static_params.topology));
}

void LogComputeKey(uint64_t id, uint32_t group_x, uint32_t group_y, uint32_t group_z,
                   bool use_thread_dimensions) {
	static std::unordered_set<uint64_t> logged;
	if (!logged.insert(id).second) {
		return;
	}
	LOGF("PSO prefetch: compute id=0x%016" PRIx64 " groups=%" PRIu32 "x%" PRIu32 "x%" PRIu32
	     " thread_dimensions=%u\n",
	     id, group_x, group_y, group_z, static_cast<uint32_t>(use_thread_dimensions));
}

void LogSkip(const char* kind, const char* reason) {
	static uint32_t skipped = 0;
	if (skipped >= MaxSkipLogs) {
		return;
	}
	skipped++;
	LOGF("PSO prefetch: skipped %s: %s\n", kind, reason != nullptr ? reason : "unsupported state");
}

// A UCONFIG packet may carry a flip, a queue reset or an AGC control block instead of a
// register write. Those change execution, so the scan stops before them.
bool IsUserDataControlPacket(const CommandProcessor& cp, uint32_t cmd_id, const uint32_t* payload) {
	if ((KYTY_PM4_R(cmd_id) != 1u && !cp.IsAsyncComputeQueue()) ||
	    payload[0] != Pm4::SQ_THREAD_TRACE_USERDATA_2) {
		return false;
	}
	switch (payload[1] & 0xff000000u) {
		case Pm4::USERDATA_TAG_FLIP:
		case Pm4::USERDATA_TAG_WAIT_FLIP_DONE:
		case Pm4::USERDATA_TAG_RESET_QUEUE: return true;
		default: break;
	}
	return Agc::AgcIsInternalDataPacket(cmd_id, payload);
}

// Why a lookahead scan stopped. Logged per scan and counted in the periodic aggregate.
enum class LookaheadStop : uint8_t {
	EndOfBuffer,
	WindowDwords,
	WindowEvents,
	Empty,
	Truncated,
	Predicated,
	InvalidNop,
	UserDataControl,
	NoHandler,
	StopOpcode,
	UnknownOpcode,
	CommandId,
	DispatchArgs,
};

const char* LookaheadStopName(LookaheadStop stop) {
	switch (stop) {
		case LookaheadStop::EndOfBuffer: return "end";
		case LookaheadStop::WindowDwords: return "window_dw";
		case LookaheadStop::WindowEvents: return "window_events";
		case LookaheadStop::Empty: return "empty";
		case LookaheadStop::Truncated: return "truncated";
		case LookaheadStop::Predicated: return "predicated";
		case LookaheadStop::InvalidNop: return "nop";
		case LookaheadStop::UserDataControl: return "userdata";
		case LookaheadStop::NoHandler: return "no_handler";
		case LookaheadStop::StopOpcode: return "stop";
		case LookaheadStop::UnknownOpcode: return "unknown";
		case LookaheadStop::CommandId: return "cmd_id";
		case LookaheadStop::DispatchArgs: return "dispatch_args";
	}
	return "?";
}

constexpr uint32_t MaxScanLogs       = 100;
constexpr auto     ScanLogInterval   = std::chrono::milliseconds {20};
constexpr auto     ScanStatsInterval = std::chrono::seconds {5};
constexpr size_t   MaxStopReasons    = 8;

// The lookahead runs on the GPU thread, one scan at a time, so the totals need no locking.
struct LookaheadStats {
	uint64_t scans              = 0;
	uint64_t scanned_dw         = 0;
	uint64_t events             = 0;
	uint64_t attempts           = 0;
	uint64_t enqueued           = 0;
	uint64_t deduped            = 0;
	uint64_t dropped            = 0;
	uint64_t skipped            = 0;
	uint64_t shader_misses      = 0;
	uint64_t queue              = 0;
	uint64_t queue_peak         = 0;
	uint64_t workers            = 0;
	uint64_t workers_peak       = 0;
	uint64_t last_attempts      = 0;
	uint64_t last_enqueued      = 0;
	uint64_t last_deduped       = 0;
	uint64_t last_dropped       = 0;
	uint64_t last_shader_misses = 0;
	std::unordered_map<uint32_t, uint64_t> stops;
	uint32_t logged_scans = 0;
	std::chrono::steady_clock::time_point next_scan_log;
	std::chrono::steady_clock::time_point next_stats;
};

LookaheadStats& LookaheadScanStats() {
	static LookaheadStats stats;
	return stats;
}

void RecordLookaheadScan(const PipelineCache::PrefetchCounters& counters, uint32_t scanned_dw,
                         uint32_t events, uint32_t skipped, LookaheadStop stop, uint32_t opcode) {
	auto&      stats = LookaheadScanStats();
	const auto now   = std::chrono::steady_clock::now();

	const auto attempts      = counters.attempts - stats.last_attempts;
	const auto enqueued      = counters.enqueued - stats.last_enqueued;
	const auto deduped       = counters.deduped - stats.last_deduped;
	const auto dropped       = counters.dropped - stats.last_dropped;
	const auto shader_misses = counters.shader_misses - stats.last_shader_misses;
	stats.last_attempts      = counters.attempts;
	stats.last_enqueued      = counters.enqueued;
	stats.last_deduped       = counters.deduped;
	stats.last_dropped       = counters.dropped;
	stats.last_shader_misses = counters.shader_misses;

	stats.scans++;
	stats.scanned_dw += scanned_dw;
	stats.events += events;
	stats.skipped += skipped;
	stats.shader_misses += shader_misses;
	stats.attempts += attempts;
	stats.enqueued += enqueued;
	stats.deduped += deduped;
	stats.dropped += dropped;
	stats.queue        = counters.queue;
	stats.queue_peak   = std::max(stats.queue_peak, counters.queue_peak);
	stats.workers      = counters.workers;
	stats.workers_peak = std::max(stats.workers_peak, counters.workers_peak);
	stats.stops[(static_cast<uint32_t>(stop) << 8u) | (opcode & 0xffu)]++;

	if (stats.logged_scans < MaxScanLogs && now >= stats.next_scan_log) {
		stats.logged_scans++;
		stats.next_scan_log = now + ScanLogInterval;
		std::string where = LookaheadStopName(stop);
		if (opcode != 0) {
			where += fmt::format(":{}", Pm4::OpcodeName(opcode));
		}
		LOGF("PSO lookahead: dw=%" PRIu32 " events=%" PRIu32 " att=%" PRIu64 " enq=%" PRIu64
		     " dedup=%" PRIu64 " skip=%" PRIu32 " stop=0x%02" PRIx32 "(%s)\n",
		     scanned_dw, events, attempts, enqueued, deduped, skipped, opcode & 0xffu,
		     where.c_str());
	}

	if (stats.next_stats == std::chrono::steady_clock::time_point {}) {
		stats.next_stats = now + ScanStatsInterval;
		return;
	}
	if (now < stats.next_stats) {
		return;
	}
	stats.next_stats = now + ScanStatsInterval;

	std::vector<std::pair<uint32_t, uint64_t>> top(stats.stops.begin(), stats.stops.end());
	std::sort(top.begin(), top.end(),
	          [](const auto& lhs, const auto& rhs) { return lhs.second > rhs.second; });
	const auto  top_count = std::min<size_t>(top.size(), MaxStopReasons);
	std::string reasons;
	for (size_t i = 0; i < top_count; i++) {
		if (i != 0) {
			reasons += ' ';
		}
		const auto  key   = top[i].first;
		const auto  op    = key & 0xffu;
		std::string where = LookaheadStopName(static_cast<LookaheadStop>(key >> 8u));
		if (op != 0) {
			where += fmt::format(":{}", Pm4::OpcodeName(op));
		}
		reasons += fmt::format("0x{:02x}({}):{}", op, where, top[i].second);
	}
	const auto scans = static_cast<double>(stats.scans);
	const auto line  = fmt::format(
	    "PSO lookahead stats: scans={} dw_avg={:.1f} events_avg={:.2f} att_avg={:.2f} "
	    "enq_avg={:.2f} dedup_avg={:.2f} shader_misses={} skipped={} dropped={} queue={} "
	    "queue_peak={} workers={} workers_peak={} stops={}",
	    stats.scans, static_cast<double>(stats.scanned_dw) / scans,
	    static_cast<double>(stats.events) / scans, static_cast<double>(stats.attempts) / scans,
	    static_cast<double>(stats.enqueued) / scans, static_cast<double>(stats.deduped) / scans,
	    stats.shader_misses, stats.skipped, stats.dropped, stats.queue, stats.queue_peak,
	    stats.workers, stats.workers_peak, reasons.empty() ? "none" : reasons);
	LOGF("%s\n", line.c_str());
}

} // namespace

bool PipelinePrefetchEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PREFETCH_PIPELINES");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return false;
		}
		LOGF("GPU: pipeline prefetch lookahead enabled (KYTY_PREFETCH_PIPELINES=%s)\n", value);
		return true;
	}();
	return enabled;
}

bool PipelinePrefetchCompileEnabled() {
	static const bool enabled = [] {
		if (!PipelinePrefetchEnabled()) {
			return false;
		}
		const char* value = std::getenv("KYTY_PREFETCH_COMPILE");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return false;
		}
		LOGF("GPU: pipeline prefetch compilation enabled (KYTY_PREFETCH_COMPILE=%s)\n", value);
		return true;
	}();
	return enabled;
}

bool PipelinePrefetchCacheOnlyEnabled() {
	static const bool enabled = [] {
		if (!PipelinePrefetchEnabled()) {
			return false;
		}
		const char* value = std::getenv("KYTY_PREFETCH_CACHE_ONLY");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return false;
		}
		LOGF("GPU: pipeline prefetch cache-only mode enabled (KYTY_PREFETCH_CACHE_ONLY=%s)\n", value);
		return true;
	}();
	return enabled;
}

bool IsPipelinePrefetchOpcode(uint32_t opcode) {
	return IsDrawOpcode(opcode) || IsDispatchOpcode(opcode);
}

void CommandProcessor::PipelineLookahead(std::span<const uint32_t> commands, uint32_t offset_dw) {
	const bool diagnostics = PipelinePrefetchCompileEnabled() || PipelinePrefetchCacheOnlyEnabled();
	const auto report      = [&](uint32_t scanned_dw, uint32_t event_count, uint32_t skipped,
	                             LookaheadStop stop, uint32_t opcode) {
		if (!diagnostics) {
			return;
		}
		RecordLookaheadScan(m_renderer.GetPipelineCache().GetPrefetchCounters(), scanned_dw,
		                    event_count, skipped, stop, opcode);
	};
	if (commands.empty() || offset_dw >= commands.size()) {
		report(0, 0, 0, LookaheadStop::Empty, 0);
		return;
	}
	const auto total_dw   = static_cast<uint32_t>(commands.size());
	const auto first_size = Pm4::PacketSizeDw(commands[offset_dw]);
	if (first_size > total_dw - offset_dw) {
		report(0, 0, 0, LookaheadStop::Truncated, (commands[offset_dw] >> 8u) & 0xffu);
		return;
	}
	offset_dw += first_size;

	// A cache-only scan never compiles: GetProgram serves cached programs and counts the misses.
	const LookaheadCacheOnlyScope cache_only(PipelinePrefetchCacheOnlyEnabled());

	CommandProcessor sim(m_renderer, m_interrupt_event_id);
	sim.GetCtx()                           = m_ctx;
	sim.GetUcfg()                          = m_ucfg;
	sim.GetShCtx()                         = m_sh_ctx;
	sim.m_index_type_and_size              = m_index_type_and_size;
	sim.m_index_buffer_size                = m_index_buffer_size;
	sim.m_index_base_addr                  = m_index_base_addr;
	sim.m_draw_indirect_args_base_addr     = m_draw_indirect_args_base_addr;
	sim.m_dispatch_indirect_args_base_addr = m_dispatch_indirect_args_base_addr;
	sim.m_num_instances                    = m_num_instances;
	sim.m_num_instances_addr               = m_num_instances_addr;

	Common::LockGuard lock(m_renderer.GetMutex());

	const auto&   window      = GetLookaheadWindow();
	uint32_t      scanned     = 0;
	uint32_t      events      = 0;
	uint32_t      skipped     = 0;
	uint32_t      stop_opcode = 0;
	LookaheadStop stop_reason = LookaheadStop::EndOfBuffer;
	bool          stopped     = false;
	const auto    stop_scan   = [&](LookaheadStop reason, uint32_t opcode_value) {
		stop_reason = reason;
		stop_opcode = opcode_value;
		stopped     = true;
	};
	while (offset_dw < total_dw && scanned < window.dwords && events < window.events) {
		const auto header    = commands[offset_dw];
		const auto remaining = total_dw - offset_dw;
		const auto packet_dw = Pm4::PacketSizeDw(header);
		if (header == 0x80000000u || packet_dw == 1u) {
			offset_dw++;
			scanned++;
			continue;
		}
		const auto opcode = (header >> 8u) & 0xffu;
		if (remaining < 2 || packet_dw > remaining) {
			stop_scan(LookaheadStop::Truncated, opcode);
			break;
		}
		if ((header & 1u) != 0) {
			stop_scan(LookaheadStop::Predicated, opcode);
			break;
		}
		const auto  cmd_id   = header & ~1u;
		const auto* payload  = commands.data() + offset_dw + 1;
		uint32_t    consumed = packet_dw;

		if (opcode == Pm4::IT_NOP) {
			const auto r = KYTY_PM4_R(cmd_id);
			if (r != Pm4::R_ZERO && r != Pm4::R_PUSH_MARKER && r != Pm4::R_POP_MARKER) {
				stop_scan(LookaheadStop::InvalidNop, opcode);
				break;
			}
		} else if (opcode == Pm4::IT_SET_CONTEXT_REG || opcode == Pm4::IT_SET_SH_REG ||
		           opcode == Pm4::IT_SET_UCONFIG_REG || opcode == Pm4::IT_SET_UCONFIG_REG_INDEX) {
			if (opcode == Pm4::IT_SET_UCONFIG_REG || opcode == Pm4::IT_SET_UCONFIG_REG_INDEX) {
				if (packet_dw < 3 || IsUserDataControlPacket(sim, cmd_id, payload)) {
					stop_scan(LookaheadStop::UserDataControl, opcode);
					break;
				}
			}
			const auto handler = g_cp_op_func[opcode];
			if (handler == nullptr) {
				stop_scan(LookaheadStop::NoHandler, opcode);
				break;
			}
			consumed = handler(sim, cmd_id, payload, remaining, total_dw) + 1;
			if (consumed > remaining) {
				stop_scan(LookaheadStop::Truncated, opcode);
				break;
			}
		} else if (opcode == Pm4::IT_SET_BASE || opcode == Pm4::IT_INDEX_TYPE ||
		           opcode == Pm4::IT_INDEX_BUFFER_SIZE || opcode == Pm4::IT_INDEX_BASE ||
		           opcode == Pm4::IT_NUM_INSTANCES) {
			const auto handler = g_cp_op_func[opcode];
			if (handler == nullptr) {
				stop_scan(LookaheadStop::NoHandler, opcode);
				break;
			}
			consumed = handler(sim, cmd_id, payload, remaining, total_dw) + 1;
			if (consumed > remaining) {
				stop_scan(LookaheadStop::Truncated, opcode);
				break;
			}
		} else if (opcode == Pm4::IT_PFP_SYNC_ME || IsStateNeutralOpcode(opcode)) {
			// Orders GPU work only; no render state changes and no handler side effects here.
		} else if (IsDrawOpcode(opcode)) {
			bool                  indexed        = true;
			uint32_t              count          = 0;
			uint32_t              instance_count = 1;
			bool                  indirect       = false;
			bool                  has_event      = true;
			ShaderIndirectOffsets offsets;

			switch (opcode) {
				case Pm4::IT_DRAW_INDEX_2: {
					if (cmd_id != 0xc0042700u) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					count = payload[3];
					break;
				}
				case Pm4::IT_DRAW_INDEX_OFFSET_2: {
					if (cmd_id != 0xc0033500u) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					count = payload[2];
					break;
				}
				case Pm4::IT_DRAW_INDEX_MULTI_INST: {
					if (cmd_id != 0xc0073a00u) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					instance_count = payload[0] != 0 ? payload[0] : 1;
					count          = payload[6];
					break;
				}
				case Pm4::IT_DRAW_INDEX_AUTO: {
					if (cmd_id != 0xc0012d00u) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					indexed = false;
					count   = payload[0];
					break;
				}
				case Pm4::IT_DRAW_INDIRECT:
				case Pm4::IT_DRAW_INDEX_INDIRECT: {
					indexed = opcode == Pm4::IT_DRAW_INDEX_INDIRECT;
					if (cmd_id != (indexed ? 0xc0032500u : 0xc0032400u)) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					const auto draw_initiator = payload[3];
					if ((draw_initiator & ~0x20u) != (indexed ? 0u : 2u) ||
					    sim.m_draw_indirect_args_base_addr == 0) {
						// The real draw rejects this state; do not derive a key for it.
						has_event = false;
						break;
					}
					const IndirectDrawRegisters registers {
					    payload[1] & 0xffffu, payload[2] & 0xffffu,
					    indexed && (payload[2] & (1u << 28u)) != 0 ? payload[1] >> 16u
					                                               : Pm4::SH_NOP,
					    Pm4::SH_NOP};
					indirect = LookaheadIndirectOffsets(registers, offsets);
					count    = 1;
					// On a CPU fallback the record offsets are unknown and the draw patches the
					// shader's user SGPRs, so this key can differ from the real draw's and go
					// unused. The scan continues; the queue cap and the dedup bound the waste.
					break;
				}
				case Pm4::IT_DRAW_INDIRECT_MULTI:
				case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: {
					indexed = opcode == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI;
					if (cmd_id != (indexed ? 0xc0083800u : 0xc0082c00u)) {
						stop_scan(LookaheadStop::CommandId, opcode);
						break;
					}
					if (payload[4] == 0) {
						// The packet's count bound is zero, so it draws nothing.
						has_event = false;
						break;
					}
					if (sim.m_draw_indirect_args_base_addr == 0) {
						// The real draw rejects this state; do not derive a key for it.
						has_event = false;
						break;
					}
					const IndirectDrawRegisters registers {
					    payload[1] & 0xffffu, payload[2] & 0xffffu,
					    indexed && (payload[3] & (1u << 28u)) != 0 ? payload[1] >> 16u
					                                               : Pm4::SH_NOP,
					    (payload[3] >> 31u) != 0 ? payload[3] & 0xffffu : Pm4::SH_NOP};
					indirect = LookaheadIndirectOffsets(registers, offsets);
					count    = 1;
					// Same speculative risk as the single-indirect case above.
					break;
				}
				default: {
					stop_scan(LookaheadStop::UnknownOpcode, opcode);
					break;
				}
			}
			if (stopped) {
				break;
			}

			if (!has_event) {
				skipped++;
				offset_dw += consumed;
				scanned += consumed;
				continue;
			}
			events++;
			const char* reason = nullptr;
			const auto  key    = m_renderer.GetPipelineCache().LookaheadGraphicsPipeline(
			    sim.GetCtx(), sim.GetUcfg(), sim.GetShCtx(), count, instance_count, indirect,
			    offsets, &reason);
			if (!key) {
				LogSkip(indexed ? "future indexed draw" : "future auto draw", reason);
			} else {
				LogGraphicsKey(*key);
			}
		} else if (IsDispatchOpcode(opcode)) {
			if (opcode == Pm4::IT_DISPATCH_DIRECT) {
				if (cmd_id != 0xc0031500u) {
					stop_scan(LookaheadStop::CommandId, opcode);
					break;
				}
				const auto mode = payload[3];
				sim.GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
				events++;
				const bool use_thread_dimensions =
				    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
				const char* reason = nullptr;
				const auto  id     = m_renderer.GetPipelineCache().LookaheadComputePipelineId(
				    sim.GetShCtx().GetCs(), sim.IsAsyncComputeQueue(), payload[0], payload[1],
				    payload[2], use_thread_dimensions, &reason);
				if (!id) {
					LogSkip("future dispatch", reason);
				} else {
					LogComputeKey(*id, payload[0], payload[1], payload[2], use_thread_dimensions);
				}
			} else {
				uint32_t mode = 0;
				if (cmd_id == 0xc0011600u) {
					if (sim.GetDispatchIndirectArgsBaseAddress() == 0) {
						stop_scan(LookaheadStop::DispatchArgs, opcode);
						break;
					}
					mode = payload[1];
				} else if (cmd_id == 0xc0021600u) {
					mode = payload[2];
				} else {
					stop_scan(LookaheadStop::CommandId, opcode);
					break;
				}
				// The groups come from guest memory at draw time; only the wave size is static.
				sim.GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
				events++;
				LogSkip("future dispatch", "indirect dispatch arguments");
			}
		} else if (IsLookaheadStopOpcode(opcode)) {
			stop_scan(LookaheadStop::StopOpcode, opcode);
			break;
		} else {
			stop_scan(LookaheadStop::UnknownOpcode, opcode);
			break;
		}

		offset_dw += consumed;
		scanned += consumed;
	}

	if (!stopped) {
		if (offset_dw >= total_dw) {
			stop_reason = LookaheadStop::EndOfBuffer;
		} else if (scanned >= window.dwords) {
			stop_reason = LookaheadStop::WindowDwords;
		} else {
			stop_reason = LookaheadStop::WindowEvents;
		}
	}
	report(scanned, events, skipped, stop_reason, stop_opcode);
}

} // namespace Libs::Graphics
