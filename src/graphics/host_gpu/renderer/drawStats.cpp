#include "graphics/host_gpu/renderer/drawStats.h"

#include "common/logging/log.h"
#include "common/trace.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fmt/format.h>
#include <thread>

namespace Libs::Graphics::DrawStats {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto LogInterval = std::chrono::seconds {5};

constexpr size_t PhaseCount = static_cast<size_t>(Phase::Count);

// Running totals. Each [DRAW] line reports the delta since the previous line, so the counters
// need no other state than the last snapshot.
enum class Sum : size_t {
	Calls, // DrawIndex/DrawAuto calls.
	Draws, // Calls that reached ExecutePreparedDraw.
	TotalNs,
	Frames, // Completed frames observed by the draws they contained.
	FrameDraws,
	Count
};

constexpr size_t SumCount = static_cast<size_t>(Sum::Count);

// Leaked on purpose: GPU threads keep recording while exit runs static destructors, and the
// logger thread lives until the process ends.
struct Stats {
	std::atomic<uint64_t> totals[SumCount] {};
	std::atomic<uint64_t> phase_ns[PhaseCount] {};
	std::atomic<uint64_t> phase_count[PhaseCount] {};
	std::atomic<uint64_t> phase_peak[PhaseCount] {};
	std::atomic<uint64_t> total_peak {0};
	std::atomic<uint64_t> frame_peak {0};
	// Only the render thread writes the current frame; the reader only uses the aggregates above.
	std::atomic<uint64_t> frame {UINT64_MAX};
	std::atomic<uint64_t> frame_draws {0};
	uint64_t              last[SumCount] {};
	uint64_t              last_phase_ns[PhaseCount] {};
	uint64_t              last_phase_count[PhaseCount] {};
	Clock::time_point     last_log = Clock::now();
};

void Add(std::atomic<uint64_t>& counter, uint64_t value = 1) noexcept {
	counter.fetch_add(value, std::memory_order_relaxed);
}

void Add(Stats& stats, Sum sum, uint64_t value = 1) noexcept {
	Add(stats.totals[static_cast<size_t>(sum)], value);
}

void Raise(std::atomic<uint64_t>& counter, uint64_t value) noexcept {
	auto previous = counter.load(std::memory_order_relaxed);
	while (previous < value &&
	       !counter.compare_exchange_weak(previous, value, std::memory_order_relaxed)) {
	}
}

[[nodiscard]] double Ms(uint64_t ns) {
	return static_cast<double>(ns) / 1.0e6;
}

// Trace names of the phases; spans go to the "draw" category and the traced duration is the same
// delta the [DRAW] line aggregates.
[[nodiscard]] const char* PhaseName(Phase phase) {
	static constexpr const char* names[PhaseCount] = {
	    "draw.prepare", "draw.programs", "draw.bindings", "draw.buffers", "draw.pipeline",
	    "draw.create",  "draw.targets",  "draw.record",   "draw.flush"};
	const auto index = static_cast<size_t>(phase);
	return index < PhaseCount ? names[index] : "draw.unknown";
}

struct PhaseDelta {
	uint64_t count = 0;
	uint64_t ns    = 0;
	uint64_t peak  = 0;

	[[nodiscard]] double AvgMs() const {
		return count == 0 ? 0.0 : Ms(ns) / static_cast<double>(count);
	}
	[[nodiscard]] double PeakMs() const { return Ms(peak); }
};

void LogStats(Stats& stats) {
	const auto now = Clock::now();
	const auto dt  = std::chrono::duration<double>(now - stats.last_log).count();
	stats.last_log = now;
	if (dt <= 0.0) {
		return;
	}
	const auto delta = [&stats](Sum sum) {
		auto&      counter = stats.totals[static_cast<size_t>(sum)];
		auto&      last    = stats.last[static_cast<size_t>(sum)];
		const auto value   = counter.load(std::memory_order_relaxed);
		const auto diff    = value - last;
		last               = value;
		return diff;
	};
	const auto take = [&stats](Phase phase) {
		const auto index        = static_cast<size_t>(phase);
		auto&      ns_counter   = stats.phase_ns[index];
		auto&      ns_last      = stats.last_phase_ns[index];
		const auto ns           = ns_counter.load(std::memory_order_relaxed);
		const auto ns_delta     = ns - ns_last;
		ns_last                 = ns;
		auto&      count_counter = stats.phase_count[index];
		auto&      count_last    = stats.last_phase_count[index];
		const auto count         = count_counter.load(std::memory_order_relaxed);
		const auto count_delta   = count - count_last;
		count_last               = count;
		return PhaseDelta {.count = count_delta, .ns = ns_delta,
		                   .peak  = stats.phase_peak[index].exchange(0, std::memory_order_relaxed)};
	};
	const auto rate = [dt](uint64_t count) { return static_cast<double>(count) / dt; };

	const auto calls       = delta(Sum::Calls);
	const auto draws       = delta(Sum::Draws);
	const auto total_ns    = delta(Sum::TotalNs);
	const auto frames      = delta(Sum::Frames);
	const auto frame_draws = delta(Sum::FrameDraws);
	const auto total_peak  = stats.total_peak.exchange(0, std::memory_order_relaxed);
	const auto frame_peak  = stats.frame_peak.exchange(0, std::memory_order_relaxed);
	const auto prepare     = take(Phase::Prepare);
	const auto programs    = take(Phase::Programs);
	const auto bindings    = take(Phase::Bindings);
	const auto buffers     = take(Phase::Buffers);
	const auto pipeline    = take(Phase::Pipeline);
	const auto create      = take(Phase::Create);
	const auto targets     = take(Phase::Targets);
	const auto record      = take(Phase::Record);
	const auto flush       = take(Phase::Flush);

	const auto skipped    = calls > draws ? calls - draws : 0;
	const auto accounted  = prepare.ns + bindings.ns + buffers.ns + pipeline.ns + targets.ns +
	                       record.ns;
	const auto other_avg_ms = draws == 0 ? 0.0
	                                    : Ms(total_ns > accounted ? total_ns - accounted : 0) /
	                                          static_cast<double>(draws);
	const auto total_avg_ms = draws == 0 ? 0.0 : Ms(total_ns) / static_cast<double>(draws);
	const auto frame_avg =
	    frames == 0 ? 0.0 : static_cast<double>(frame_draws) / static_cast<double>(frames);
	const auto lookup_count = pipeline.count > create.count ? pipeline.count - create.count : 0;
	const auto lookup_ns    = pipeline.ns > create.ns ? pipeline.ns - create.ns : 0;
	const auto lookup_avg_ms =
	    lookup_count == 0 ? 0.0 : Ms(lookup_ns) / static_cast<double>(lookup_count);

	const auto line = fmt::format(
	    "[DRAW] dt={:.2f}s calls={} ({:.1f}/s) draws={} ({:.1f}/s) skipped={} | total_ms "
	    "avg={:.2f} max={:.2f} | prep_ms avg={:.2f} max={:.2f} programs avg={:.2f} max={:.2f} | "
	    "bindings_ms avg={:.2f} max={:.2f} | buffers_ms avg={:.2f} max={:.2f} | pipeline_ms "
	    "avg={:.2f} max={:.2f} lookup avg={:.2f} create={} avg={:.2f} max={:.2f} | targets_ms "
	    "avg={:.2f} max={:.2f} | record_ms avg={:.2f} max={:.2f} | other_ms avg={:.2f} | "
	    "frames={} draw_frame avg={:.1f} max={} | flush={} ({:.1f}/s) ms avg={:.2f} max={:.2f}",
	    dt, calls, rate(calls), draws, rate(draws), skipped, total_avg_ms, Ms(total_peak),
	    prepare.AvgMs(), prepare.PeakMs(), programs.AvgMs(), programs.PeakMs(), bindings.AvgMs(),
	    bindings.PeakMs(), buffers.AvgMs(), buffers.PeakMs(), pipeline.AvgMs(), pipeline.PeakMs(),
	    lookup_avg_ms, create.count, create.AvgMs(), create.PeakMs(), targets.AvgMs(),
	    targets.PeakMs(), record.AvgMs(), record.PeakMs(), other_avg_ms, frames, frame_avg,
	    frame_peak, flush.count, rate(flush.count), flush.AvgMs(), flush.PeakMs());
	LOGF("%s\n", line.c_str());
}

Stats& Get() {
	// The logger thread starts with the first record and stays for the process lifetime; it only
	// reads the counters, so no lock is needed.
	static Stats* stats = [] {
		auto* created = new Stats;
		std::thread([created] {
			for (;;) {
				std::this_thread::sleep_for(LogInterval);
				LogStats(*created);
			}
		}).detach();
		return created;
	}();
	return *stats;
}

} // namespace

uint64_t NowNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
	        .count());
}

void NoteCall() {
	auto& stats = Get();
	Add(stats, Sum::Calls);
}

void NoteDraw(uint64_t total_ns, uint64_t frame) {
	auto& stats = Get();
	Add(stats, Sum::Draws);
	Add(stats, Sum::TotalNs, total_ns);
	Raise(stats.total_peak, total_ns);
	// A frame is complete when a later draw names another one; frames without draws are not seen.
	const auto observed = stats.frame.load(std::memory_order_relaxed);
	if (observed != frame) {
		if (observed != UINT64_MAX) {
			const auto draws = stats.frame_draws.load(std::memory_order_relaxed);
			Add(stats, Sum::Frames);
			Add(stats, Sum::FrameDraws, draws);
			Raise(stats.frame_peak, draws);
		}
		stats.frame.store(frame, std::memory_order_relaxed);
		stats.frame_draws.store(0, std::memory_order_relaxed);
	}
	Add(stats.frame_draws);
}

void NotePhase(Phase phase, uint64_t ns) {
	auto&      stats = Get();
	const auto index = static_cast<size_t>(phase);
	Add(stats.phase_ns[index], ns);
	Add(stats.phase_count[index]);
	Raise(stats.phase_peak[index], ns);
	Common::Trace::SpanNs("draw", PhaseName(phase), NowNs() - ns, ns);
}

} // namespace Libs::Graphics::DrawStats
