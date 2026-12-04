#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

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

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto LogInterval = std::chrono::seconds {5};

// KYTY_OCCLUSION_QUERIES: "0" keeps the pool away, so the dumps stay always-visible, and "1" starts
// the queries without --occlusion-queries. Anything else, including an unset variable, follows the
// config and the runtime enable at the first dump.
enum class Forced : uint8_t {
	Off,
	Config,
	On,
};

Forced ForcedFromEnv() {
	// Read once: the mode cannot change behind a pool's back.
	static const Forced forced = [] {
		const char* value = std::getenv("KYTY_OCCLUSION_QUERIES");
		if (value == nullptr) {
			return Forced::Config;
		}
		if (std::strcmp(value, "0") == 0) {
			return Forced::Off;
		}
		return std::strcmp(value, "1") == 0 ? Forced::On : Forced::Config;
	}();
	return forced;
}

uint64_t NowNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
	        .count());
}

// Publish costs, aggregated into one [OCC] line every five seconds. Each line reports the delta
// since the previous one, and drains the peaks, which then cover the interval.
enum class Sum : size_t {
	Publishes, // Publish calls with dumps to write.
	Waits,     // Those that waited on the GPU for them.
	Dumps,
	Queries, // Query results those publishes read.
	PublishNs,
	WaitNs,
	Count
};

enum class Peak : size_t {
	PublishNs,
	WaitNs,
	Count
};

// Leaked on purpose: GPU threads keep recording while exit runs static destructors, and the logger
// thread lives until the process ends.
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
	const auto rate  = [dt](uint64_t count) { return static_cast<double>(count) / dt; };
	const auto avg   = [](uint64_t ns, uint64_t count) {
		return count == 0 ? 0.0 : Ms(ns) / static_cast<double>(count);
	};
	const auto share = [dt](uint64_t ns) { return 100.0 * Ms(ns) / 1000.0 / dt; };

	const auto publishes  = delta(Sum::Publishes);
	const auto waits      = delta(Sum::Waits);
	const auto dumps      = delta(Sum::Dumps);
	const auto queries    = delta(Sum::Queries);
	const auto publish_ns = delta(Sum::PublishNs);
	const auto wait_ns    = delta(Sum::WaitNs);

	const auto line =
	    fmt::format("[OCC] dt={:.2f}s publishes={} ({:.1f}/s) waited={} dumps={} queries={} "
	                "({:.1f}/s) | publish_ms total={:.2f} avg={:.2f} max={:.2f} share={:.1f}% | "
	                "wait_ms total={:.2f} avg={:.2f} max={:.2f} share={:.1f}%",
	                dt, publishes, rate(publishes), waits, dumps, queries, rate(queries),
	                Ms(publish_ns), avg(publish_ns, publishes), Ms(peak(Peak::PublishNs)),
	                share(publish_ns), Ms(wait_ns), avg(wait_ns, waits), Ms(peak(Peak::WaitNs)),
	                share(wait_ns));
	LOGF("%s\n", line.c_str());
}

Stats& GetStats() {
	// The logger starts with the first publish that has dumps to write, so a run without queries
	// prints no [OCC] lines and pays nothing for them.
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

void NotePublish(uint64_t ns, uint64_t dumps, uint64_t queries) {
	auto& stats = GetStats();
	Add(stats, Sum::Publishes);
	Add(stats, Sum::Dumps, dumps);
	Add(stats, Sum::Queries, queries);
	Add(stats, Sum::PublishNs, ns);
	Raise(stats, Peak::PublishNs, ns);
}

void NoteWait(uint64_t ns) {
	auto& stats = GetStats();
	Add(stats, Sum::Waits);
	Add(stats, Sum::WaitNs, ns);
	Raise(stats, Peak::WaitNs, ns);
}

} // namespace

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler) {
	const auto forced = ForcedFromEnv();
	m_forced_off      = forced == Forced::Off;
	// The config starts the queries only when the device supports them; "1" starts them without it,
	// and "0" never creates the pool, which leaves every draw without a query.
	bool start = graphics.occlusion_queries_enabled;
	if (forced == Forced::Off) {
		start = false;
	} else if (forced == Forced::On) {
		start = graphics.occlusion_queries_available;
	}
	if (start) {
		CreatePool();
	}
	static std::once_flag mode_once;
	std::call_once(mode_once, [&] {
		const char* mode = forced == Forced::Off  ? "forced off by KYTY_OCCLUSION_QUERIES=0"
		                   : forced == Forced::On ? "forced on by KYTY_OCCLUSION_QUERIES=1"
		                                          : "from the config";
		Log::WriteToConsoleAndLog(fmt::format(
		    "Graphics: occlusion queries {}, available: {}, config: {}, pool: {}\n", mode,
		    graphics.occlusion_queries_available ? "true" : "false",
		    graphics.occlusion_queries_enabled ? "true" : "false", m_pool ? "true" : "false"));
	});
}

bool OcclusionQueries::Enable() {
	if (m_pool) {
		return true;
	}
	// KYTY_OCCLUSION_QUERIES=0 refuses the runtime enable too, so the dump stays always-visible.
	if (m_forced_off || !m_graphics.occlusion_queries_available) {
		return false;
	}
	CreatePool();
	return true;
}

void OcclusionQueries::CreatePool() {
	if (m_graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
	m_device = m_graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t OcclusionQueries::BeginQuery(vk::CommandBuffer command) {
	if (m_begun - m_read == QUERY_COUNT) {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	// Begins dump to the results, ends 8 bytes into them.
	if ((address & 8u) == 0) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}
	m_dumps.push_back({address, m_scheduler.CurrentTick(), m_begun, m_uncounted});
}

void OcclusionQueries::Publish() {
	if (m_dumps.empty()) {
		return;
	}
	// The counters reach a guest that polls them without waiting for a later fence, so this call
	// can wait on the GPU; the [OCC] line reports how much of the frame the wait costs.
	const auto start = NowNs();
	const auto dumps = static_cast<uint64_t>(m_dumps.size());
	const auto read  = m_read;
	PublishDumps();
	NotePublish(NowNs() - start, dumps, m_read - read);
}

void OcclusionQueries::PublishDumps() {
	if (const auto last = m_dumps.back().queries; last != m_read) {
		const auto wait_start = NowNs();
		m_scheduler.Wait(m_dumps.back().tick);
		NoteWait(NowNs() - wait_start);
		// The unread queries wrap around the pool at most once.
		for (uint64_t read = m_read; read < last;) {
			const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
			const auto count =
			    static_cast<uint32_t>(std::min<uint64_t>(last - read, QUERY_COUNT - first));
			RequireVulkanSuccess(
			    m_device.getQueryPoolResults(m_pool, first, count, count * sizeof(uint64_t),
				                             m_results.data() + first, sizeof(uint64_t),
				                             vk::QueryResultFlagBits::e64),
			    "vkGetQueryPoolResults");
			m_device.resetQueryPool(m_pool, first, count);
			read += count;
		}
	}
	for (const auto& dump: m_dumps) {
		for (; m_read < dump.queries; m_read++) {
			m_samples += m_results[m_read % QUERY_COUNT];
		}
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(dump.address),
		                   m_samples + dump.uncounted, (dump.address & 8u) == 0);
	}
	m_dumps.clear();
}

} // namespace Libs::Graphics
