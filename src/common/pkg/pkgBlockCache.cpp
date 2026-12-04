#include "common/pkg/pkgBlockCache.h"

#include "common/config.h"
#include "common/logging/log.h"
#include "common/trace.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fmt/format.h>
#include <thread>
#include <utility>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#else
#include <unistd.h>
#endif

namespace Common::Pkg {

namespace {

constexpr unsigned kMaxDecodeConcurrency = 4;
constexpr unsigned kMaxDecodeThreads     = 32;

constexpr size_t kMinBudgetMb     = 64;
constexpr size_t kMaxBudgetMb     = 8192;
constexpr size_t kMinDefaultBytes = 256u * 1024u * 1024u;
constexpr size_t kMaxDefaultBytes = 2u * 1024u * 1024u * 1024u;

constexpr auto   kStatsInterval = std::chrono::seconds {5};
constexpr double kMib           = 1024.0 * 1024.0;

// Returns the requested budget in MiB clamped to [kMinBudgetMb, kMaxBudgetMb],
// or 0 when the variable is unset/unparsable so the caller keeps the default.
size_t ReadBudgetMb(const char* value) {
	if (value == nullptr || value[0] == '\0' || value[0] == '-') {
		return 0;
	}
	char*                    end = nullptr;
	const unsigned long long mb  = std::strtoull(value, &end, 10);
	if (end == value) {
		return 0;
	}
	return static_cast<size_t>(std::clamp<unsigned long long>(mb, kMinBudgetMb, kMaxBudgetMb));
}

// Returns the requested thread count clamped to [1, kMaxDecodeThreads], or 0
// when the variable is unset/unparsable so the caller keeps the default.
unsigned ReadDecodeThreads(const char* value) {
	if (value == nullptr || value[0] == '\0' || value[0] == '-') {
		return 0;
	}
	char*                    end     = nullptr;
	const unsigned long long threads = std::strtoull(value, &end, 10);
	if (end == value) {
		return 0;
	}
	return static_cast<unsigned>(std::clamp<unsigned long long>(threads, 1, kMaxDecodeThreads));
}

// Total physical memory, or 0 when the platform cannot report it.
size_t PhysicalMemoryBytes() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	return GlobalMemoryStatusEx(&status) != 0 ? static_cast<size_t>(status.ullTotalPhys) : 0;
#else
	const long pages     = sysconf(_SC_PHYS_PAGES);
	const long page_size = sysconf(_SC_PAGESIZE);
	if (pages <= 0 || page_size <= 0) {
		return 0;
	}
	return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
#endif
}

} // namespace

size_t PkgBlockCache::DefaultBudgetBytes() noexcept {
	const size_t physical = PhysicalMemoryBytes();
	if (physical == 0) {
		return kMaxDefaultBytes;
	}
	return std::min(kMaxDefaultBytes, std::max(kMinDefaultBytes, physical / 16u));
}

size_t PkgBlockCache::BudgetFromEnv() noexcept {
	const size_t mb = ReadBudgetMb(std::getenv("KYTY_PKG_BLOCK_CACHE_MB"));
	return mb == 0 ? DefaultBudgetBytes() : mb * 1024u * 1024u;
}

PkgBlockCache::PkgBlockCache(size_t budgetBytes, unsigned maxConcurrentDecodes)
    : m_budgetBytes(budgetBytes),
      m_limiter(maxConcurrentDecodes == 0 ? DefaultDecodeConcurrency() : maxConcurrentDecodes) {
	LOGF("[PKGCACHE] budget=%zuMiB\n", m_budgetBytes / (1024u * 1024u));
	m_statsThread = std::thread([this] { StatsLoop(); });
}

PkgBlockCache::~PkgBlockCache() {
	{
		std::lock_guard lock(m_statsMutex);
		m_statsStop = true;
	}
	m_statsCv.notify_all();
	if (m_statsThread.joinable()) {
		m_statsThread.join();
	}
}

std::shared_ptr<PkgBlockCache> PkgBlockCache::Shared() {
	// Function-local static: initialised once, thread-safe, and outlives readers
	// (readers also hold a shared_ptr, so it cannot be destroyed under them).
	static std::shared_ptr<PkgBlockCache> cache = std::make_shared<PkgBlockCache>();
	return cache;
}

unsigned PkgBlockCache::DefaultDecodeConcurrency() noexcept {
	const unsigned envThreads = ReadDecodeThreads(std::getenv("KYTY_PKG_DECODE_THREADS"));
	if (envThreads != 0) {
		LOGF("[PKGCACHE] decode_threads=%u (KYTY_PKG_DECODE_THREADS)\n", envThreads);
		return envThreads;
	}
	const unsigned hw = std::thread::hardware_concurrency();
	if (hw == 0) {
		return 1;
	}
	return std::min(hw, kMaxDecodeConcurrency);
}

void PkgBlockCache::DecodeLimiter::Acquire(bool speculative) {
	std::unique_lock lock(m_mutex);
	// Speculation leaves the last slot free so a demand decode never queues
	// behind read-ahead work. With a single slot there is nothing to reserve.
	const unsigned usable = speculative && m_limit > 1 ? m_limit - 1 : m_limit;
	m_cv.wait(lock, [this, usable] { return m_active < usable; });
	++m_active;
}

void PkgBlockCache::DecodeLimiter::Release() {
	{
		std::lock_guard lock(m_mutex);
		--m_active;
	}
	// Wake every waiter: with a reserved slot, the first woken thread may not be
	// the one the freed slot is meant for.
	m_cv.notify_all();
}

void PkgBlockCache::TouchLocked(Entry& entry, const PkgBlockKey& key) {
	m_lru.erase(entry.lru);
	m_lru.push_front(key);
	entry.lru = m_lru.begin();
}

void PkgBlockCache::InsertLocked(const PkgBlockKey& key, Block data) {
	auto [it, inserted] = m_cache.try_emplace(key);
	if (!inserted) {
		// A key is decoded by exactly one caller at a time; this only happens if
		// Clear() raced with completion. Keep the resident block.
		TouchLocked(it->second, key);
		return;
	}
	it->second.data = std::move(data);
	m_lru.push_front(key);
	it->second.lru = m_lru.begin();
	m_cacheBytes += it->second.data->size();

	// Eviction drops the LRU tail. The key is also the list node (no search),
	// so each eviction stays O(1) even with the larger default budget.
	while (m_cacheBytes > m_budgetBytes && !m_lru.empty()) {
		const PkgBlockKey victimKey = m_lru.back();
		m_lru.pop_back();
		const auto victim = m_cache.find(victimKey);
		if (victim == m_cache.end()) {
			continue;
		}
		const size_t victimBytes = victim->second.data->size();
		m_cacheBytes -= victimBytes;
		m_stats.bytes_evicted += victimBytes;
		m_cache.erase(victim);
		++m_stats.evictions;
	}
}

PkgBlockCache::Lookup PkgBlockCache::GetOrDecode(const PkgBlockKey& key, const Decoder& decode,
                                                bool speculative) {
	Common::Trace::Scope trace("pkg", "pkg.cache");
	trace.U("pkg", key.package_id).U("block", key.block_index);
	// Phase 1: cache hit or join an in-flight decode. The cache lock is never
	// held while decoding or while waiting on the decode semaphore.
	{
		std::unique_lock lock(m_mutex);
		const auto       cached = m_cache.find(key);
		if (cached != m_cache.end()) {
			TouchLocked(cached->second, key);
			++m_stats.hits;
			trace.B("hit", true);
			return Lookup {cached->second.data, true, false, false};
		}

		++m_stats.misses;
		const auto inFlight = m_inFlight.find(key);
		if (inFlight != m_inFlight.end()) {
			auto state = inFlight->second;
			++m_stats.coalesced_waits;
			trace.B("coalesced", true);
			// No busy-wait: the first decoder signals done under this mutex.
			state->cv.wait(lock, [&state] { return state->done; });
			auto       error = state->error;
			auto       data  = state->data;
			lock.unlock();
			if (error) {
				std::rethrow_exception(error);
			}
			return Lookup {std::move(data), false, true, false};
		}

		// Claim this key. The shared_ptr keeps the state alive for waiters even
		// after the in-flight map entry is erased below.
		auto state = std::make_shared<InFlight>();
		m_inFlight.emplace(key, state);

		// Phase 2: decode with the cache lock released.
		lock.unlock();
		Block              data;
		std::exception_ptr error;
		try {
			Slot slot(m_limiter, speculative);
			data = decode();
		} catch (...) {
			error = std::current_exception();
		}

		// Phase 3: publish under the cache lock, then wake waiters.
		{
			std::lock_guard publishLock(m_mutex);
			if (!error) {
				if (!data) {
					data = std::make_shared<const std::vector<uint8_t>>();
				}
				++m_stats.decodes;
				m_stats.bytes_decoded += data->size();
				if (data->size() <= m_budgetBytes) {
					try {
						InsertLocked(key, data);
					} catch (...) {
						// Allocation failure while caching must not strand waiters:
						// serve this block and let the cache stay smaller.
					}
				}
			}
			state->data  = data;
			state->error = error;
			state->done  = true;
			m_inFlight.erase(key);
		}
		state->cv.notify_all();

		if (error) {
			std::rethrow_exception(error);
		}
		trace.B("decoded", true).U("bytes", data ? data->size() : 0);
		return Lookup {std::move(data), false, false, true};
	}
}

void PkgBlockCache::Clear() {
	std::lock_guard lock(m_mutex);
	m_cache.clear();
	m_lru.clear();
	m_cacheBytes = 0;
}

void PkgBlockCache::StatsLoop() {
	using Clock = std::chrono::steady_clock;
	uint64_t lastDecodes = 0;
	auto     lastLog     = Clock::now();

	std::unique_lock lock(m_statsMutex);
	while (!m_statsCv.wait_for(lock, kStatsInterval, [this] { return m_statsStop; })) {
		// Snapshot takes m_mutex only to copy the counters; formatting and the
		// log write happen with no cache lock held.
		lock.unlock();
		const auto   now = Clock::now();
		const double dt  = std::chrono::duration<double>(now - lastLog).count();
		lastLog          = now;
		const auto   stats = Snapshot();
		const double decodesPerSecond =
		    dt > 0.0 ? static_cast<double>(stats.decodes - lastDecodes) / dt : 0.0;
		lastDecodes = stats.decodes;
		const double lookups = static_cast<double>(stats.hits + stats.misses);
		const double hitRate =
		    lookups > 0.0 ? 100.0 * static_cast<double>(stats.hits) / lookups : 0.0;
		const double usedPercent =
		    m_budgetBytes == 0 ? 0.0
		                       : 100.0 * static_cast<double>(stats.cache_bytes) /
		                             static_cast<double>(m_budgetBytes);
		LOGF("%s\n",
		     fmt::format("[PKGCACHE] dt={:.1f}s budget={:.0f}MiB used={:.1f}MiB ({:.1f}%) "
		                 "entries={} in_flight={} | hits={} misses={} hit={:.1f}% decodes={} "
		                 "({:.1f}/s) waits={} evictions={} evicted={:.1f}MiB",
		                 dt, static_cast<double>(m_budgetBytes) / kMib,
		                 static_cast<double>(stats.cache_bytes) / kMib, usedPercent, stats.entries,
		                 stats.in_flight, stats.hits, stats.misses, hitRate, stats.decodes,
		                 decodesPerSecond, stats.coalesced_waits, stats.evictions,
		                 static_cast<double>(stats.bytes_evicted) / kMib)
		         .c_str());
		lock.lock();
	}
}

PkgBlockCache::Stats PkgBlockCache::Snapshot() const {
	std::lock_guard lock(m_mutex);
	Stats           copy = m_stats;
	copy.cache_bytes     = m_cacheBytes;
	copy.entries         = m_cache.size();
	copy.in_flight       = m_inFlight.size();
	return copy;
}

size_t PkgBlockCache::UsedBytes() const {
	std::lock_guard lock(m_mutex);
	return m_cacheBytes;
}

} // namespace Common::Pkg
