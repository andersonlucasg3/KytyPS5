#include "graphics/host_gpu/renderer/gpuWaitStats.h"

#include "common/logging/log.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <fmt/format.h>
#include <string>
#include <thread>

namespace Libs::Graphics::GpuWaitStats {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto LogInterval = std::chrono::seconds {5};

// Running totals. Each [WAITS] line reports the delta since the previous line, so the counters
// need no other state than the last snapshot.
enum class Sum : size_t {
	Submits,
	UnmapCalls,
	UnmapRanges,
	UnmapBytes,
	UnmapFinish,
	UnmapFinishRanges,
	UnmapFinishBytes,
	ReasonBuffer,
	ReasonTexture,
	ReasonPriority,
	UnmapFinishNs,
	UnmapWaitopNs,
	CommandFinish,
	CommandFinishNs,
	CommandWait,
	CommandWaitNs,
	WaitPriority,
	WaitPriorityNs,
	SemaphoreCalls,
	SemaphoreWaits,
	SemaphoreWaitNs,
	Submit,
	SubmitNs,
	SubmitLock,
	SubmitLockNs,
	PresentLock,
	PresentLockNs,
	SyncBounceCalls,
	SyncBounceBlocked,
	SyncBounceNs,
	CommandBuffers,
	CommandBufferDwords,
	BlockedPolls,
	Count
};

// Peaks are drained (exchanged to zero) by each line, so they cover the interval.
enum class Peak : size_t {
	UnmapFinishNs,
	UnmapWaitopNs,
	CommandFinishNs,
	CommandWaitNs,
	WaitPriorityNs,
	SemaphoreWaitNs,
	SubmitNs,
	SubmitLockNs,
	PresentLockNs,
	SyncBounceNs,
	Count
};

// Leaked on purpose: GPU threads keep recording while exit runs static destructors, and the
// logger thread lives until the process ends.
struct Stats {
	std::atomic<uint64_t> totals[static_cast<size_t>(Sum::Count)] {};
	std::atomic<uint64_t> peaks[static_cast<size_t>(Peak::Count)] {};
	uint64_t              last[static_cast<size_t>(Sum::Count)] {};
	Clock::time_point     last_log = Clock::now();
};

void Add(Stats& stats, Sum sum, uint64_t value = 1) noexcept {
	stats.totals[static_cast<size_t>(sum)].fetch_add(value, std::memory_order_relaxed);
}

void Raise(Stats& stats, Peak peak, uint64_t value) noexcept {
	auto& counter  = stats.peaks[static_cast<size_t>(peak)];
	auto  previous = counter.load(std::memory_order_relaxed);
	while (previous < value &&
	       !counter.compare_exchange_weak(previous, value, std::memory_order_relaxed)) {
	}
}

[[nodiscard]] double Ms(uint64_t ns) {
	return static_cast<double>(ns) / 1.0e6;
}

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
	const auto peak = [&stats](Peak peak) {
		return stats.peaks[static_cast<size_t>(peak)].exchange(0, std::memory_order_relaxed);
	};
	const auto rate   = [dt](uint64_t count) { return static_cast<double>(count) / dt; };
	const auto avg_ms = [](uint64_t ns, uint64_t count) {
		return count == 0 ? 0.0 : Ms(ns) / static_cast<double>(count);
	};
	const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

	const auto submits           = delta(Sum::Submits);
	const auto unmap_calls       = delta(Sum::UnmapCalls);
	const auto unmap_ranges      = delta(Sum::UnmapRanges);
	const auto unmap_bytes       = delta(Sum::UnmapBytes);
	const auto unmap_finish      = delta(Sum::UnmapFinish);
	const auto finish_ranges     = delta(Sum::UnmapFinishRanges);
	const auto finish_bytes      = delta(Sum::UnmapFinishBytes);
	const auto buffer_reason     = delta(Sum::ReasonBuffer);
	const auto texture_reason    = delta(Sum::ReasonTexture);
	const auto priority_reason   = delta(Sum::ReasonPriority);
	const auto finish_ns         = delta(Sum::UnmapFinishNs);
	const auto waitop_ns         = delta(Sum::UnmapWaitopNs);
	const auto command_finish    = delta(Sum::CommandFinish);
	const auto command_finish_ns = delta(Sum::CommandFinishNs);
	const auto command_wait      = delta(Sum::CommandWait);
	const auto command_wait_ns   = delta(Sum::CommandWaitNs);
	const auto wait_priority     = delta(Sum::WaitPriority);
	const auto wait_priority_ns  = delta(Sum::WaitPriorityNs);
	const auto semaphore_calls   = delta(Sum::SemaphoreCalls);
	const auto semaphore_waits   = delta(Sum::SemaphoreWaits);
	const auto semaphore_ns      = delta(Sum::SemaphoreWaitNs);
	const auto submit            = delta(Sum::Submit);
	const auto submit_ns         = delta(Sum::SubmitNs);
	const auto submit_lock       = delta(Sum::SubmitLock);
	const auto submit_lock_ns    = delta(Sum::SubmitLockNs);
	const auto present_lock      = delta(Sum::PresentLock);
	const auto present_lock_ns   = delta(Sum::PresentLockNs);
	const auto bounce_calls      = delta(Sum::SyncBounceCalls);
	const auto bounce_blocked    = delta(Sum::SyncBounceBlocked);
	const auto bounce_ns         = delta(Sum::SyncBounceNs);
	const auto command_buffers   = delta(Sum::CommandBuffers);
	const auto command_dwords    = delta(Sum::CommandBufferDwords);
	const auto blocked_polls     = delta(Sum::BlockedPolls);

	const auto line = fmt::format(
	    "[WAITS] dt={:.2f}s submits={} ({:.1f}/s) | unmap_calls={} ({:.1f}/s) unmap_finish={} "
	    "({:.1f}/s) unmap_ranges={} unmap_bytes={:.2f}MiB finish_ranges={} finish_bytes={:.2f}MiB "
	    "unmap_finish_ms avg={:.2f} max={:.2f} unmap_waitop_ms avg={:.2f} max={:.2f} reasons "
	    "buffer={} texture={} priority={} | cs_finish={} ({:.1f}/s) ms avg={:.2f} max={:.2f} | "
	    "cs_wait={} ({:.1f}/s) ms avg={:.2f} max={:.2f} | waitop={} ({:.1f}/s) ms avg={:.2f} "
	    "max={:.2f} | sem_wait={} ({:.1f}/s) blocked={} ({:.1f}/s) ms avg={:.2f} max={:.2f} | "
	    "submit={} ({:.1f}/s) ms avg={:.2f} max={:.2f} lock_ms avg={:.2f} max={:.2f} | "
	    "present_lock={} ms avg={:.2f} max={:.2f} | bounce={} ({:.1f}/s) blocked={} ({:.1f}/s) "
	    "ms avg={:.2f} max={:.2f} | dcb={} dw avg={:.0f} | blocked_polls={} ({:.1f}/s)",
	    dt, submits, rate(submits), unmap_calls, rate(unmap_calls), unmap_finish,
	    rate(unmap_finish), unmap_ranges, mib(unmap_bytes), finish_ranges, mib(finish_bytes),
	    avg_ms(finish_ns, unmap_finish), Ms(peak(Peak::UnmapFinishNs)),
	    avg_ms(waitop_ns, unmap_finish), Ms(peak(Peak::UnmapWaitopNs)), buffer_reason,
	    texture_reason, priority_reason, command_finish, rate(command_finish),
	    avg_ms(command_finish_ns, command_finish), Ms(peak(Peak::CommandFinishNs)), command_wait,
	    rate(command_wait), avg_ms(command_wait_ns, command_wait), Ms(peak(Peak::CommandWaitNs)),
	    wait_priority, rate(wait_priority), avg_ms(wait_priority_ns, wait_priority),
	    Ms(peak(Peak::WaitPriorityNs)), semaphore_calls, rate(semaphore_calls), semaphore_waits,
	    rate(semaphore_waits), avg_ms(semaphore_ns, semaphore_waits),
	    Ms(peak(Peak::SemaphoreWaitNs)), submit, rate(submit), avg_ms(submit_ns, submit),
	    Ms(peak(Peak::SubmitNs)), avg_ms(submit_lock_ns, submit_lock),
	    Ms(peak(Peak::SubmitLockNs)), present_lock, avg_ms(present_lock_ns, present_lock),
	    Ms(peak(Peak::PresentLockNs)), bounce_calls, rate(bounce_calls), bounce_blocked,
	    rate(bounce_blocked), avg_ms(bounce_ns, bounce_blocked), Ms(peak(Peak::SyncBounceNs)),
	    command_buffers,
	    command_buffers == 0 ? 0.0
	                         : static_cast<double>(command_dwords) /
	                               static_cast<double>(command_buffers),
	    blocked_polls, rate(blocked_polls));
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

void NoteSubmit() {
	auto& stats = Get();
	Add(stats, Sum::Submits);
}

void NoteUnmapCall(uint64_t ranges, uint64_t bytes) {
	auto& stats = Get();
	Add(stats, Sum::UnmapCalls);
	Add(stats, Sum::UnmapRanges, ranges);
	Add(stats, Sum::UnmapBytes, bytes);
}

void NoteUnmapFinish(uint64_t ranges, uint64_t bytes, bool buffer, bool texture, bool priority,
                     uint64_t finish_ns, uint64_t waitop_ns) {
	auto& stats = Get();
	Add(stats, Sum::UnmapFinish);
	Add(stats, Sum::UnmapFinishRanges, ranges);
	Add(stats, Sum::UnmapFinishBytes, bytes);
	if (buffer) {
		Add(stats, Sum::ReasonBuffer);
	}
	if (texture) {
		Add(stats, Sum::ReasonTexture);
	}
	if (priority) {
		Add(stats, Sum::ReasonPriority);
	}
	Add(stats, Sum::UnmapFinishNs, finish_ns);
	Raise(stats, Peak::UnmapFinishNs, finish_ns);
	Add(stats, Sum::UnmapWaitopNs, waitop_ns);
	Raise(stats, Peak::UnmapWaitopNs, waitop_ns);
}

void NoteSemaphoreWaitCall() {
	auto& stats = Get();
	Add(stats, Sum::SemaphoreCalls);
}

void NoteSemaphoreBlocked(uint64_t ns) {
	auto& stats = Get();
	Add(stats, Sum::SemaphoreWaits);
	Add(stats, Sum::SemaphoreWaitNs, ns);
	Raise(stats, Peak::SemaphoreWaitNs, ns);
}

void NotePoint(Point point, uint64_t ns) {
	auto& stats = Get();
	switch (point) {
		case Point::CommandFinish:
			Add(stats, Sum::CommandFinish);
			Add(stats, Sum::CommandFinishNs, ns);
			Raise(stats, Peak::CommandFinishNs, ns);
			break;
		case Point::CommandWait:
			Add(stats, Sum::CommandWait);
			Add(stats, Sum::CommandWaitNs, ns);
			Raise(stats, Peak::CommandWaitNs, ns);
			break;
		case Point::WaitPriorityOperations:
			Add(stats, Sum::WaitPriority);
			Add(stats, Sum::WaitPriorityNs, ns);
			Raise(stats, Peak::WaitPriorityNs, ns);
			break;
		case Point::Submit:
			Add(stats, Sum::Submit);
			Add(stats, Sum::SubmitNs, ns);
			Raise(stats, Peak::SubmitNs, ns);
			break;
		case Point::SubmitLock:
			Add(stats, Sum::SubmitLock);
			Add(stats, Sum::SubmitLockNs, ns);
			Raise(stats, Peak::SubmitLockNs, ns);
			break;
		case Point::PresentLock:
			Add(stats, Sum::PresentLock);
			Add(stats, Sum::PresentLockNs, ns);
			Raise(stats, Peak::PresentLockNs, ns);
			break;
	}
}

void NoteSyncBounceCall() {
	Add(Get(), Sum::SyncBounceCalls);
}

void NoteSyncBounceBlocked(uint64_t ns) {
	auto& stats = Get();
	Add(stats, Sum::SyncBounceBlocked);
	Add(stats, Sum::SyncBounceNs, ns);
	Raise(stats, Peak::SyncBounceNs, ns);
}

void NoteCommandBuffer(uint64_t dwords) {
	auto& stats = Get();
	Add(stats, Sum::CommandBuffers);
	Add(stats, Sum::CommandBufferDwords, dwords);
}

void NoteBlockedPoll() {
	Add(Get(), Sum::BlockedPolls);
}

} // namespace Libs::Graphics::GpuWaitStats
