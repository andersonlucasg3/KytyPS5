#ifndef KYTY_COMMON_PKG_PKG_BLOCK_CACHE_H_
#define KYTY_COMMON_PKG_PKG_BLOCK_CACHE_H_

// Shared, thread-safe cache of decoded inner-image blocks for PS5 packages.
//
// One cache instance can serve several PkgImageReader instances (base plus
// update package, or any number of re-opened packages) under a single byte
// budget. Cache keys carry a per-package identity so the same block index from
// two different packages can never alias.
//
// Ownership: entries are immutable after insertion and handed out as
// shared_ptr<const vector<uint8_t>>. Eviction only drops the cache's own
// reference; a reader still copying out of a block keeps the allocation alive.
//
// Concurrency: at most `maxConcurrentDecodes` decoder callbacks run at once
// (the caller supplies the decode callback, so this bounds host-side decode
// work without spawning threads). Concurrent requests for one key are
// coalesced: the first caller decodes, the rest wait on a condition variable
// and reuse the result.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Common::Pkg {

// Identity of one decoded block: package instance id plus inner block index.
struct PkgBlockKey {
	uint64_t package_id  = 0;
	uint64_t block_index = 0;

	friend bool operator==(const PkgBlockKey& lhs, const PkgBlockKey& rhs) noexcept = default;
};

} // namespace Common::Pkg

namespace std {

template <>
struct hash<Common::Pkg::PkgBlockKey> {
	size_t operator()(const Common::Pkg::PkgBlockKey& key) const noexcept {
		size_t seed = std::hash<uint64_t> {}(key.package_id);
		seed ^= std::hash<uint64_t> {}(key.block_index) + 0x9e3779b97f4a7c15ull + (seed << 6u) +
		        (seed >> 2u);
		return seed;
	}
};

} // namespace std

namespace Common::Pkg {

class PkgBlockCache {
public:
	using Block   = std::shared_ptr<const std::vector<uint8_t>>;
	using Decoder = std::function<Block()>;

	// Default budget: min(2 GiB, max(256 MiB, physical RAM / 16)), so a machine
	// with little memory keeps a proportionally small cache. Keeping most of the
	// title's working set resident cut re-decodes in a 95 s trace from 13,122
	// blocks to 912.
	static size_t DefaultBudgetBytes() noexcept;

	// Budget selected by KYTY_PKG_BLOCK_CACHE_MB (MiB, clamped to [64, 8192]);
	// DefaultBudgetBytes() when the variable is unset or unparsable.
	static size_t BudgetFromEnv() noexcept;

	struct Stats {
		uint64_t hits             = 0;
		uint64_t misses           = 0;
		uint64_t decodes          = 0;
		uint64_t coalesced_waits  = 0;
		uint64_t evictions        = 0;
		uint64_t bytes_evicted    = 0;
		uint64_t bytes_decoded    = 0;
		// Instantaneous gauges, filled by Snapshot().
		size_t   cache_bytes      = 0;
		size_t   entries          = 0;
		size_t   in_flight        = 0;
	};

	// Result flags let a reader keep per-package statistics without inspecting
	// cache internals: `hit` means the block was already resident, `coalesced`
	// means this call waited for another decoder, `decoded` means it performed
	// the decode itself.
	struct Lookup {
		Block data;
		bool  hit       = false;
		bool  coalesced = false;
		bool  decoded   = false;
	};

	// `maxConcurrentDecodes == 0` selects DefaultDecodeConcurrency().
	explicit PkgBlockCache(size_t budgetBytes = BudgetFromEnv(),
	                       unsigned maxConcurrentDecodes = 0);
	~PkgBlockCache();

	PkgBlockCache(const PkgBlockCache&)            = delete;
	PkgBlockCache& operator=(const PkgBlockCache&) = delete;

	// Process-wide cache used by PkgImageReader::Open unless an explicit cache
	// is supplied. One budget is shared by every default-attached reader.
	static std::shared_ptr<PkgBlockCache> Shared();

	// KYTY_PKG_DECODE_THREADS clamped to [1, 32] when set, otherwise
	// min(hardware_concurrency, 4); never zero.
	static unsigned DefaultDecodeConcurrency() noexcept;

	// Returns the decoded block for `key`, invoking `decode` at most once for
	// concurrent callers. Exceptions from `decode` are replayed to every waiter.
	// `speculative` marks read-ahead work: it waits while only the last decode
	// slot is free, so speculation never takes the slot a demand decode needs.
	Lookup GetOrDecode(const PkgBlockKey& key, const Decoder& decode,
	                   bool speculative = false);

	// Drops every cached block (in-flight decodes are unaffected). Mainly for
	// tests and explicit memory pressure handling.
	void Clear();

	[[nodiscard]] Stats  Snapshot() const;
	[[nodiscard]] size_t BudgetBytes() const noexcept { return m_budgetBytes; }
	[[nodiscard]] size_t UsedBytes() const;

private:
	struct Entry {
		Block                              data;
		std::list<PkgBlockKey>::iterator   lru;
	};

	struct InFlight {
		std::condition_variable cv;
		bool                    done  = false;
		std::exception_ptr      error;
		Block                   data;
	};

	// Counting semaphore implemented with a mutex + condition variable.
	class DecodeLimiter {
	public:
		explicit DecodeLimiter(unsigned limit) noexcept : m_limit(limit) {}

		// A speculative caller proceeds only while a demand decode could still
		// start, reserving the last slot for demand.
		void Acquire(bool speculative);
		void Release();

	private:
		std::mutex              m_mutex;
		std::condition_variable m_cv;
		unsigned                m_limit;
		unsigned                m_active = 0;
	};

	class Slot {
	public:
		Slot(DecodeLimiter& limiter, bool speculative) : m_limiter(limiter) {
			m_limiter.Acquire(speculative);
		}
		~Slot() { m_limiter.Release(); }

		Slot(const Slot&)            = delete;
		Slot& operator=(const Slot&) = delete;

	private:
		DecodeLimiter& m_limiter;
	};

	void TouchLocked(Entry& entry, const PkgBlockKey& key);
	void InsertLocked(const PkgBlockKey& key, Block data);
	// Periodic [PKGCACHE] line. Copies the counters under m_mutex, then formats
	// and logs outside it, so a decode never waits on I/O.
	void StatsLoop();

	mutable std::mutex                                    m_mutex;
	std::unordered_map<PkgBlockKey, Entry>                m_cache;
	// Recency order (front is newest) paired with the per-entry iterator:
	// touching an entry and evicting the oldest are both O(1), so the larger
	// default budget does not make eviction more expensive.
	std::list<PkgBlockKey>                                m_lru;
	std::unordered_map<PkgBlockKey, std::shared_ptr<InFlight>> m_inFlight;
	size_t                                                m_cacheBytes = 0;
	size_t                                                m_budgetBytes;
	Stats                                                 m_stats;
	DecodeLimiter                                         m_limiter;

	std::thread             m_statsThread;
	std::mutex              m_statsMutex;
	std::condition_variable m_statsCv;
	bool                    m_statsStop = false;
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PKG_BLOCK_CACHE_H_ */
