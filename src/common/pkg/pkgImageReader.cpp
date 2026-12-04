#include "common/pkg/pkgImageReader.h"

#include "common/parallelFor.h"
#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/pkgDetect.h"
#include "common/trace.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>
#include <utility>

namespace Common::Pkg {

namespace {

// Per-reader package identity for cache keys. Instance-scoped rather than
// content-derived, so two readers of the same package index the same blocks
// only when they deliberately share one PkgImageReader; base and update
// readers always have different ids.
std::atomic<uint64_t> g_nextPackageId {1};

uint64_t NextPackageId() {
	return g_nextPackageId.fetch_add(1, std::memory_order_relaxed);
}

bool StatsEnabled() {
	const char* value = std::getenv("KYTY_PKG_STATS");
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}

// Cap for one read's decode fan-out. The block cache limiter (min(hw, 4)) is
// still the real bound on simultaneous decodes; this just stops a read from
// queuing more workers than that limiter can serve.
constexpr size_t kMaxParallelDecodeThreads = 4;

// Decided by KYTY_PKG_PARALLEL_DECODE, on by default. A 1 MiB read spans four or
// five blocks; decoding them concurrently keeps streaming throughput up without
// decoding anything speculative. The cache limiter still caps how many run at
// once. KYTY_PKG_PARALLEL_DECODE=0 restores the sequential loop.
bool ParallelDecodeEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PKG_PARALLEL_DECODE");
		return value == nullptr || std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

// Asynchronous read-ahead: the guest thread keeps serving block n while the pool
// decodes the blocks after it. One block per read is consumed and up to
// kReadAheadBlocks are queued, which at 256 KiB per block keeps the pool ahead
// without letting a streaming read speculate far into the file. Speculation is
// off by default: the guest seeks far more often than it continues a stream and
// 50.7% of the blocks decoded ahead in a 95 s trace were never asked for.
constexpr int    kReadAheadBlocks    = 8;
constexpr size_t kPrefetchQueueLimit = 8;
// Four workers keep four payload reads in flight, matching the block cache's
// min(hardware, 4) decode limiter.
constexpr size_t kPrefetchWorkers = 4;

// Blocks read ahead by the legacy synchronous path, kept for A/B through
// KYTY_PKG_ASYNC_READAHEAD=0.
constexpr int kLegacyReadAheadBlocks = 2;

enum class ReadAhead {
	Off,
	Async,
	Legacy,
};

// Off unless KYTY_PKG_ASYNC_READAHEAD=1 (async pool) or =0 (legacy synchronous
// path). Read once: the read path asks on every call and the setting cannot
// change at runtime.
ReadAhead ReadAheadMode() {
	static const ReadAhead mode = [] {
		const char* value = std::getenv("KYTY_PKG_ASYNC_READAHEAD");
		if (value != nullptr && std::strcmp(value, "1") == 0) {
			return ReadAhead::Async;
		}
		if (value != nullptr && std::strcmp(value, "0") == 0) {
			return ReadAhead::Legacy;
		}
		return ReadAhead::Off;
	}();
	return mode;
}

} // namespace

PkgImageReader::PkgImageReader(std::unique_ptr<Ps5Package> package, PkgNodeTree tree,
                               Ps5Package::Tree loaded,
                               std::shared_ptr<PkgBlockCache> blockCache, uint64_t packageId)
    : m_package(std::move(package)), m_tree(std::move(tree)), m_image(loaded.image),
      m_blockCache(std::move(blockCache)), m_packageId(packageId) {
	if (!m_blockCache) {
		m_blockCache = PkgBlockCache::Shared();
	}
	m_evictionsAtOpen = m_blockCache->Snapshot().evictions;
}

PkgImageReader::~PkgImageReader() {
	// The prefetch workers capture `this`: they must be joined before any member
	// they use is destroyed, and before the stats are printed.
	StopPrefetcher();
	if (StatsEnabled()) {
		PrintStats();
	}
}

void PkgImageReader::PrintStats() const {
	const auto cache = m_blockCache ? m_blockCache->Snapshot() : PkgBlockCache::Stats {};
	const uint64_t evictions = cache.evictions >= m_evictionsAtOpen
	                               ? cache.evictions - m_evictionsAtOpen
	                               : cache.evictions;
	std::fprintf(stdout,
	             "KYTY_PKG_STATS pkg_id=%llu hits=%llu misses=%llu decodes=%llu "
	             "coalesced_waits=%llu evictions=%llu bytes_decoded=%llu "
	             "readahead_blocks=%llu parallel_reads=%llu parallel_blocks=%llu "
	             "parallel_decode_ms=%llu "
	             "cache_hits=%llu cache_misses=%llu "
	             "cache_decodes=%llu cache_bytes=%zu cache_budget=%zu\n",
	             static_cast<unsigned long long>(m_packageId),
	             static_cast<unsigned long long>(m_stats.hits.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.misses.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.decodes.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.coalesced.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(evictions),
	             static_cast<unsigned long long>(
	                 m_stats.bytesDecoded.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(m_stats.readAhead.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(
	                 m_stats.parallelReads.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(
	                 m_stats.parallelBlocks.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(
	                 m_stats.parallelNanos.load(std::memory_order_relaxed) /
	                 1'000'000),
	             static_cast<unsigned long long>(cache.hits),
	             static_cast<unsigned long long>(cache.misses),
	             static_cast<unsigned long long>(cache.decodes),
	             m_blockCache ? m_blockCache->UsedBytes() : size_t {0},
	             m_blockCache ? m_blockCache->BudgetBytes() : size_t {0});
	std::fflush(stdout);
}

std::shared_ptr<const std::vector<uint8_t>> PkgImageReader::GetBlock(size_t index, bool readAhead) {
	Common::Trace::Scope trace("pkg", "pkg.get_block");
	trace.U("index", index).B("read_ahead", readAhead);
	// The decoder runs only when the shared cache misses; a fresh BlockReader is
	// created per decode so concurrent decodes of different blocks never share
	// scratch state. The cache bounds how many of these run at once. A decode from
	// the async pool runs while the guest may be waiting for its own block, so it
	// is speculative and may not take the last decode slot; the legacy path
	// decodes on the guest thread itself and stays demand.
	const bool        speculative = readAhead && ReadAheadMode() == ReadAhead::Async;
	const PkgBlockKey key {m_packageId, static_cast<uint64_t>(index)};
	auto lookup = m_blockCache->GetOrDecode(key, [this, index]() -> PkgBlockCache::Block {
		auto data = std::make_shared<std::vector<uint8_t>>(m_image->GetBlock(index).uncompressed);
		if (!data->empty()) {
			auto reader = m_image->CreateReader();
			reader.DecodeBlock(index, *data);
		}
		return data;
	}, speculative);

	if (lookup.hit) {
		m_stats.hits.fetch_add(1, std::memory_order_relaxed);
	} else {
		m_stats.misses.fetch_add(1, std::memory_order_relaxed);
	}
	if (lookup.coalesced) {
		m_stats.coalesced.fetch_add(1, std::memory_order_relaxed);
	}
	if (lookup.decoded) {
		m_stats.decodes.fetch_add(1, std::memory_order_relaxed);
		if (lookup.data) {
			m_stats.bytesDecoded.fetch_add(lookup.data->size(), std::memory_order_relaxed);
		}
	}
	if (readAhead) {
		m_stats.readAhead.fetch_add(1, std::memory_order_relaxed);
	}
	trace.B("hit", lookup.hit)
	    .B("coalesced", lookup.coalesced)
	    .B("decoded", lookup.decoded)
	    .U("bytes", lookup.data ? lookup.data->size() : 0);
	return std::move(lookup.data);
}

void PkgImageReader::Prefetch(size_t index) {
	StartPrefetcher();
	std::lock_guard lock(m_prefetchMutex);
	if (m_prefetchQueue.size() >= kPrefetchQueueLimit) {
		return;
	}
	m_prefetchQueue.push_back(index);
	m_prefetchCv.notify_one();
}

void PkgImageReader::PrefetchSync(size_t index) {
	(void)GetBlock(index, true);
}

void PkgImageReader::StartPrefetcher() {
	std::lock_guard lock(m_prefetchMutex);
	if (!m_prefetchWorkers.empty()) {
		return;
	}
	for (size_t i = 0; i < kPrefetchWorkers; ++i) {
		m_prefetchWorkers.emplace_back([this](std::stop_token stop) { PrefetchLoop(stop); });
	}
}

void PkgImageReader::PrefetchLoop(std::stop_token stop) {
	Common::Trace::SetThreadName("Thread_PkgPrefetch");
	for (;;) {
		size_t index = 0;
		{
			std::unique_lock lock(m_prefetchMutex);
			m_prefetchCv.wait(lock, [this, &stop] {
				return m_prefetchStop || stop.stop_requested() || !m_prefetchQueue.empty();
			});
			if (m_prefetchStop || stop.stop_requested()) {
				return;
			}
			index = m_prefetchQueue.front();
			m_prefetchQueue.pop_front();
		}
		// A prefetch is speculative: a decode failure must not kill the worker or
		// mask the error. The read that actually needs the block goes through the
		// cache again and reports its own failure.
		try {
			(void)GetBlock(index, /*readAhead=*/true);
		} catch (...) {
		}
	}
}

void PkgImageReader::StopPrefetcher() {
	{
		std::lock_guard lock(m_prefetchMutex);
		m_prefetchStop = true;
	}
	m_prefetchCv.notify_all();
	for (auto& worker: m_prefetchWorkers) {
		worker.request_stop();
		worker.join();
	}
	m_prefetchWorkers.clear();
}

std::shared_ptr<PkgImageReader> PkgImageReader::Open(std::unique_ptr<Ps5Package> package,
                                                     std::string* error,
                                                     std::shared_ptr<PkgBlockCache> blockCache) {
	if (!package) {
		if (error) {
			*error = "No PS5 package to mount.";
		}
		return nullptr;
	}
	Ps5Package::Tree loaded;
	try {
		loaded = package->LoadTree();
	} catch (const PkgException& e) {
		if (error) {
			*error = e.what();
		}
		return nullptr;
	}
	// Build tree: CNT sce_sys first, then inner files win on clash.
	std::vector<PkgFileEntry> entries;
	entries.reserve(package->Cnt().files.size() + loaded.files.size());
	for (const auto& meta: package->Cnt().files) {
		PkgFileEntry entry;
		entry.components.push_back("sce_sys");
		// Split CNT name on '/' (names are relative, no leading slash).
		size_t start = 0;
		for (size_t i = 0; i <= meta.name.size(); ++i) {
			if (i == meta.name.size() || meta.name[i] == '/') {
				if (i > start) {
					entry.components.push_back(meta.name.substr(start, i - start));
				}
				start = i + 1;
			}
		}
		entry.kind = NodeKind::CntFile;
		entry.size = meta.bytes.size();
		entry.bytes = meta.bytes;
		entries.push_back(std::move(entry));
	}
	for (const auto& file: loaded.files) {
		PkgFileEntry entry;
		entry.components = file.components;
		entry.kind = NodeKind::PfsFile;
		entry.size = static_cast<uint64_t>(file.size);
		entry.logical = static_cast<uint64_t>(file.logical);
		entries.push_back(std::move(entry));
	}
	PkgNodeTree tree;
	try {
		tree = PkgNodeTree::Build(entries);
	} catch (const PkgException& e) {
		if (error) {
			*error = e.what();
		}
		return nullptr;
	}
	auto cache = blockCache ? std::move(blockCache) : PkgBlockCache::Shared();
	return std::shared_ptr<PkgImageReader>(new PkgImageReader(std::move(package), std::move(tree),
	                                                          loaded, std::move(cache),
	                                                          NextPackageId()));
}

const std::string& PkgImageReader::ContentId() const {
	return m_package->ContentId();
}

std::shared_ptr<ArchiveReader> PkgImageReader::OpenArchivePath(
    const std::filesystem::path& path) {
	if (ProbePkgKind(path) != PkgKind::Ps5) {
		// PS4 packages and non-packages are not mountable directly.
		// Return nullptr so callers report a clear diagnostic.
		return nullptr;
	}
	std::shared_ptr<PackageSource> source;
	try {
		source = PackageSource::Open(path, nullptr);
	} catch (const PkgException&) {
		return nullptr;
	}
	std::unique_ptr<Ps5Package> package;
	try {
		package = Ps5Package::Open(std::move(source));
	} catch (const PkgException&) {
		return nullptr;
	}
	std::string error;
	auto reader = PkgImageReader::Open(std::move(package), &error);
	// A package whose metadata tail needs Kraken cannot be listed yet;
	// Open returns nullptr and the caller reports unsupported compression.
	return reader;
}

std::optional<ArchiveReader::Entry> PkgImageReader::Find(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (node == PkgNodeTree::InvalidNode) {
		return {};
	}
	return Entry {node, m_tree.Size(node), m_tree.IsFile(node)};
}

std::vector<File::DirEntry> PkgImageReader::List(std::string_view member) {
	const uint64_t node = m_tree.LookUp(member);
	if (!m_tree.IsDirectory(node)) {
		return {};
	}
	std::vector<File::DirEntry> result;
	for (const auto& entry: m_tree.List(node)) {
		result.push_back({entry.name, entry.kind != NodeKind::Directory});
	}
	return result;
}

uint64_t PkgImageReader::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	Common::Trace::Scope trace("pkg", "pkg.read");
	trace.U("id", id).U("offset", offset).U("size", size);
	ClearError();
	if (data == nullptr || size == 0 || !m_tree.IsFile(id)) {
		return 0;
	}
	const uint64_t fileSize = m_tree.Size(id);
	if (offset >= fileSize) {
		return 0;
	}
	const uint64_t count = std::min<uint64_t>(size, fileSize - offset);
	auto* out = static_cast<uint8_t*>(data);
	if (m_tree.Kind(id) == NodeKind::CntFile) {
		const auto& bytes = m_tree.Bytes(id);
		uint64_t available =
		    offset < bytes.size() ? bytes.size() - static_cast<size_t>(offset) : 0;
		uint64_t copied = std::min(count, available);
		if (copied != 0) {
			std::memcpy(out, bytes.data() + static_cast<size_t>(offset),
			            static_cast<size_t>(copied));
		}
		if (copied < count) {
			SetError("PKG CNT file size mismatch.");
		}
		return count;
	}
	// PFS file: serve decoded blocks from the shared cache and read ahead when
	// the caller is streaming forward through the file.
	const int64_t begin = static_cast<int64_t>(m_tree.Logical(id) + offset);
	const int64_t fileEnd = static_cast<int64_t>(m_tree.Logical(id) + fileSize);
	const int64_t end = begin + static_cast<int64_t>(count);
	uint64_t done = 0;
	int64_t position = begin;
	try {
		// Collect the block segments covering this read first: the metadata walk
		// stays sequential and only the decodes of the blocks are spread out.
		struct Segment {
			size_t   index     = 0;
			uint64_t within    = 0;
			uint64_t length    = 0;
			uint64_t outOffset = 0;
		};
		std::vector<Segment> segments;
		uint64_t             outOffset = 0;
		while (position < end) {
			const size_t  index  = m_image->FindBlock(position);
			const auto&   block  = m_image->GetBlock(index);
			const int64_t within = position - block.logical;
			const uint64_t length = std::min<uint64_t>(
			    static_cast<uint64_t>(block.uncompressed - within),
			    static_cast<uint64_t>(end - position));
			segments.push_back({index, static_cast<uint64_t>(within), length, outOffset});
			outOffset += length;
			position += static_cast<int64_t>(length);
		}

		const unsigned hw    = std::max(1u, std::thread::hardware_concurrency());
		const size_t   lanes = std::min<size_t>({segments.size(), kMaxParallelDecodeThreads, hw});
		trace.U("blocks", segments.size());
		if (segments.size() > 1 && lanes > 1 && ParallelDecodeEnabled()) {
			trace.B("parallel", true).U("lanes", lanes);
			// Decode every block of the range concurrently, then copy in file
			// order. ParallelFor caps the fan-out; the block cache limiter still
			// caps how many decodes actually run at once.
			std::vector<std::shared_ptr<const std::vector<uint8_t>>> decoded(segments.size());
			std::vector<std::exception_ptr>                          errors(segments.size());
			std::atomic<size_t>                                      next {0};
			const auto started = std::chrono::steady_clock::now();
			Common::ParallelFor(lanes, [&](size_t) {
				for (auto i = next.fetch_add(1, std::memory_order_relaxed);
				     i < segments.size(); i = next.fetch_add(1, std::memory_order_relaxed)) {
					try {
						decoded[i] = GetBlock(segments[i].index);
					} catch (...) {
						errors[i] = std::current_exception();
					}
				}
			});
			const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
			    std::chrono::steady_clock::now() - started).count();
			m_stats.parallelReads.fetch_add(1, std::memory_order_relaxed);
			m_stats.parallelBlocks.fetch_add(segments.size(), std::memory_order_relaxed);
			m_stats.parallelNanos.fetch_add(static_cast<uint64_t>(nanos),
			                                std::memory_order_relaxed);
			for (size_t i = 0; i < segments.size(); ++i) {
				// A failed block stops the copy where the sequential path would
				// have stopped: `done` keeps the bytes already written.
				if (errors[i]) {
					std::rethrow_exception(errors[i]);
				}
				const Segment& segment = segments[i];
				std::memcpy(out + segment.outOffset, decoded[i]->data() + segment.within,
				            static_cast<size_t>(segment.length));
				done += segment.length;
			}
		} else {
			trace.B("parallel", false);
			for (const Segment& segment: segments) {
				auto decoded = GetBlock(segment.index);
				std::memcpy(out + segment.outOffset, decoded->data() + segment.within,
				            static_cast<size_t>(segment.length));
				done += segment.length;
			}
		}

		bool sequential = false;
		{
			std::lock_guard lock(m_readAheadMutex);
			auto it = m_cursors.find(id);
			sequential = it != m_cursors.end() &&
			             it->second == static_cast<uint64_t>(begin);
			m_cursors[id] = static_cast<uint64_t>(end);
		}
		// Reading past the current block is what hides the next decode, but
		// speculation is off by default: the guest seeks far more often than it
		// streams, and 50.7% of the blocks the old default decoded ahead were
		// never asked for. The asynchronous pool and the legacy inline path are
		// opt-in through KYTY_PKG_ASYNC_READAHEAD=1 and =0.
		const ReadAhead mode = ReadAheadMode();
		if (mode != ReadAhead::Off && sequential && position < fileEnd) {
			const bool asyncAhead = mode == ReadAhead::Async;
			const int  blocks     = asyncAhead ? kReadAheadBlocks : kLegacyReadAheadBlocks;
			int        scheduled  = 0;
			int64_t    ahead      = position;
			while (scheduled < blocks && ahead < fileEnd) {
				const size_t index = m_image->FindBlock(ahead);
				const auto&  block = m_image->GetBlock(index);
				if (asyncAhead) {
					Prefetch(index);
				} else {
					PrefetchSync(index);
				}
				ahead = block.logical + block.uncompressed;
				++scheduled;
			}
		}
	} catch (const PkgException& e) {
		trace.U("bytes", done);
		SetError(e.what());
		return done;
	} catch (const std::exception& e) {
		trace.U("bytes", done);
		SetError(e.what());
		return done;
	}
	if (done != count) {
		SetError("PKG inner image returned fewer bytes than asked for.");
	}
	trace.U("bytes", done);
	return done;
}

} // namespace Common::Pkg
