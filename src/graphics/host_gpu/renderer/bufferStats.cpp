#include "graphics/host_gpu/renderer/bufferStats.h"

#include "common/logging/log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::BufferStats {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto LogInterval = std::chrono::seconds {5};
// The address sample locks the stats mutex, so it runs at most once per call and per interval
// even when downloads arrive in bursts; the top list only covers the sampled calls, which the
// line counts as `sampled`.
constexpr uint64_t SampleIntervalNs = 10'000'000;

// Running totals. Each [BUF] line reports the delta since the previous line, so the counters
// need no other state than the last snapshot.
enum class Sum : size_t {
	Calls,     // Every DownloadBufferMemory call, with or without copies.
	Downloads, // Calls that found a dirty range and recorded a transfer.
	Copies,    // Packed vk::BufferCopy ranges in those calls.
	Bytes,     // Their total size, as packed into the download buffer.
	Samples,   // Downloads the top list was sampled from.
	Sync,          // Synchronous downloads that waited on the current tick.
	SyncNs,        // Time spent in CommandScheduler::Wait + WaitPriorityOperations.
	Async,         // Asynchronous downloads, published by a priority operation.
	Prefetch,      // Asynchronous downloads queued by BufferCache's prefetch.
	PrefetchBytes, // Guest bytes those prefetch downloads covered.
	Count
};

// Peaks are drained (exchanged to zero) by each line, so they cover the interval.
enum class Peak : size_t {
	Bytes, // Largest single download.
	SyncNs,
	Count
};

// Leaked on purpose: the GPU thread keeps recording while exit runs static destructors, and the
// logger thread lives until the process ends.
struct Stats {
	bool                  enabled = false;
	std::atomic<uint64_t> totals[static_cast<size_t>(Sum::Count)] {};
	std::atomic<uint64_t> peaks[static_cast<size_t>(Peak::Count)] {};
	// Downloaded bytes per buffer address since the previous line; both the sample path and the
	// logger take the lock, and only the logger reads the map.
	std::mutex                             sample_mutex;
	std::unordered_map<uint64_t, uint64_t> sample_bytes;
	std::atomic<uint64_t>                  last_sample_ns {0};
	uint64_t                               last[static_cast<size_t>(Sum::Count)] {};
	Clock::time_point                      last_log = Clock::now();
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

[[nodiscard]] double MiB(uint64_t bytes) {
	return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

[[nodiscard]] double KiB(uint64_t bytes) {
	return static_cast<double>(bytes) / 1024.0;
}

bool StatsEnabledFromEnv() {
	// On unless the variable is "0", like the [DRAW] line.
	const char* value = std::getenv("KYTY_BUF_STATS");
	return value == nullptr || std::strcmp(value, "0") != 0;
}

void SampleBuffer(Stats& stats, uint64_t address, uint64_t bytes) {
	const auto now  = NowNs();
	auto       last = stats.last_sample_ns.load(std::memory_order_relaxed);
	if (now - last < SampleIntervalNs ||
	    !stats.last_sample_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	Add(stats, Sum::Samples);
	std::lock_guard lock(stats.sample_mutex);
	stats.sample_bytes[address] += bytes;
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
	const auto peak = [&stats](Peak value) {
		return stats.peaks[static_cast<size_t>(value)].exchange(0, std::memory_order_relaxed);
	};
	const auto rate = [dt](uint64_t count) { return static_cast<double>(count) / dt; };
	const auto avg  = [](uint64_t total, uint64_t count) {
		return count == 0 ? 0.0 : static_cast<double>(total) / static_cast<double>(count);
	};

	const auto calls     = delta(Sum::Calls);
	const auto downloads = delta(Sum::Downloads);
	const auto copies    = delta(Sum::Copies);
	const auto bytes     = delta(Sum::Bytes);
	const auto samples   = delta(Sum::Samples);
	const auto sync           = delta(Sum::Sync);
	const auto sync_ns        = delta(Sum::SyncNs);
	const auto async          = delta(Sum::Async);
	const auto prefetch       = delta(Sum::Prefetch);
	const auto prefetch_bytes = delta(Sum::PrefetchBytes);

	std::vector<std::pair<uint64_t, uint64_t>> top;
	{
		std::lock_guard lock(stats.sample_mutex);
		top.reserve(stats.sample_bytes.size());
		for (const auto& [address, value]: stats.sample_bytes) {
			top.emplace_back(address, value);
		}
		stats.sample_bytes.clear();
	}
	std::sort(top.begin(), top.end(), [](const auto& lhs, const auto& rhs) {
		return lhs.second > rhs.second;
	});
	if (top.size() > 3) {
		top.resize(3);
	}
	std::string top_text;
	for (const auto& [address, value]: top) {
		top_text += fmt::format(" 0x{:016x}={:.2f}MiB", address, MiB(value));
	}
	if (top_text.empty()) {
		top_text = " none";
	}

	const auto wait_s     = Ms(sync_ns) / 1000.0;
	const auto wait_share = dt > 0.0 ? 100.0 * wait_s / dt : 0.0;
	const auto line       = fmt::format(
	    "[BUF] dt={:.2f}s calls={} ({:.1f}/s) downloads={} ({:.1f}/s) copies={} ({:.1f}/s) "
	    "bytes={:.2f}MiB ({:.2f}MiB/s) avg={:.1f}KiB max={:.1f}KiB | sync={} ({:.1f}/s) "
	    "wait_s={:.2f} ({:.1f}%) wait_ms avg={:.2f} max={:.2f} waits/s={:.1f} | async={} "
	    "prefetch={} ({:.1f}/s) prefetch_bytes={:.2f}MiB | sampled={} top{}",
	    dt, calls, rate(calls), downloads, rate(downloads), copies, rate(copies), MiB(bytes),
	    MiB(bytes) / dt, avg(bytes, downloads) / 1024.0, KiB(peak(Peak::Bytes)), sync,
	    rate(sync), wait_s, wait_share, avg(sync_ns, sync) / 1.0e6, Ms(peak(Peak::SyncNs)),
	    rate(sync), async, prefetch, rate(prefetch), MiB(prefetch_bytes), samples, top_text);
	LOGF("%s\n", line.c_str());
}

Stats& Get() {
	// The logger thread starts with the first record and stays for the process lifetime; it only
	// reads the counters, so no lock is needed outside the address samples.
	static Stats* stats = [] {
		auto* created    = new Stats;
		created->enabled = StatsEnabledFromEnv();
		if (!created->enabled) {
			return created;
		}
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

void NoteCall(uint64_t buffer_address, uint64_t copies, uint64_t bytes) {
	auto& stats = Get();
	if (!stats.enabled) {
		return;
	}
	Add(stats, Sum::Calls);
	if (copies == 0) {
		return;
	}
	Add(stats, Sum::Downloads);
	Add(stats, Sum::Copies, copies);
	Add(stats, Sum::Bytes, bytes);
	Raise(stats, Peak::Bytes, bytes);
	SampleBuffer(stats, buffer_address, bytes);
}

void NoteSyncWait(uint64_t ns) {
	auto& stats = Get();
	if (!stats.enabled) {
		return;
	}
	Add(stats, Sum::Sync);
	Add(stats, Sum::SyncNs, ns);
	Raise(stats, Peak::SyncNs, ns);
}

void NoteAsync() {
	auto& stats = Get();
	if (!stats.enabled) {
		return;
	}
	Add(stats, Sum::Async);
}

void NotePrefetch(uint64_t bytes) {
	auto& stats = Get();
	if (!stats.enabled) {
		return;
	}
	Add(stats, Sum::Prefetch);
	Add(stats, Sum::PrefetchBytes, bytes);
}

} // namespace Libs::Graphics::BufferStats
