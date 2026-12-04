#include "common/trace.h"

#include "kytyGitVersion.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#include <process.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Common::Trace {

namespace {

using Clock = std::chrono::steady_clock;

// 64K events bound the memory a stalled writer can make the producer drop; at the default 1 ms
// minimum an average session fills it only in bursts.
constexpr size_t QueueSize     = 1u << 16u;
constexpr size_t QueueMask     = QueueSize - 1u;
constexpr size_t BatchSize     = 1024;
constexpr auto   FlushInterval = std::chrono::milliseconds {500};

enum class EventKind : uint8_t { Span, Instant, Thread };

struct Event {
	uint64_t    ts_ns    = 0;
	uint64_t    dur_ns   = 0;
	uint64_t    frame    = 0;
	const char* category = nullptr;
	const char* name     = nullptr;
	uint32_t    tid      = 0;
	EventKind   kind     = EventKind::Span;
	Args        args;
};

struct Slot {
	Event event;
};

struct State {
	bool                     enabled = false;
	std::atomic<bool>        stopping {false};
	std::atomic<bool>        closed {false};
	FILE*                    file     = nullptr;
	uint64_t                 start_ns = 0;
	uint64_t                 min_ns   = 1'000'000;
	std::vector<std::string> categories;
	std::atomic<uint64_t>    dropped {0};
	uint64_t                 written = 0;

	std::mutex              mutex;
	std::condition_variable cv;
	std::unique_ptr<Slot[]> slots;
	size_t                  head  = 0;
	size_t                  tail  = 0;
	size_t                  count = 0;

	std::thread writer;
};

std::atomic<State*>   g_state {nullptr};
std::once_flag        g_once;
std::atomic<uint64_t> g_frame {0};

[[nodiscard]] uint64_t NowNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
	        .count());
}

[[nodiscard]] uint32_t CurrentThreadId() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint32_t>(::GetCurrentThreadId());
#elif defined(__APPLE__)
	return static_cast<uint32_t>(::pthread_mach_thread_np(::pthread_self()));
#elif defined(__linux__)
	return static_cast<uint32_t>(::syscall(SYS_gettid));
#else
	return 0;
#endif
}

[[nodiscard]] uint32_t CurrentProcessId() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint32_t>(::_getpid());
#else
	return static_cast<uint32_t>(::getpid());
#endif
}

FILE* OpenFile(const std::filesystem::path& path) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return ::_wfopen(path.c_str(), L"wb");
#else
	return std::fopen(path.c_str(), "wb");
#endif
}

void WriteJsonString(FILE* file, const char* text) {
	std::fputc('"', file);
	for (const auto* p = text; *p != '\0'; ++p) {
		const auto c = static_cast<unsigned char>(*p);
		switch (c) {
			case '"': std::fputs("\\\"", file); break;
			case '\\': std::fputs("\\\\", file); break;
			case '\n': std::fputs("\\n", file); break;
			case '\r': std::fputs("\\r", file); break;
			case '\t': std::fputs("\\t", file); break;
			default:
				if (c < 0x20) {
					std::fprintf(file, "\\u%04x", c);
				} else {
					std::fputc(c, file);
				}
				break;
		}
	}
	std::fputc('"', file);
}

void WriteArgs(FILE* file, const Args& args) {
	std::fputc('{', file);
	for (uint32_t i = 0; i < args.Count(); ++i) {
		const auto& pair = args.Data()[i];
		if (i != 0) {
			std::fputc(',', file);
		}
		WriteJsonString(file, pair.key);
		std::fputc(':', file);
		switch (pair.kind) {
			case Args::Kind::Int:
				std::fprintf(file, "%lld", static_cast<long long>(pair.value));
				break;
			case Args::Kind::Uint:
				std::fprintf(file, "%llu", static_cast<unsigned long long>(pair.value));
				break;
			case Args::Kind::Str:
				WriteJsonString(file, reinterpret_cast<const char*>(pair.value));
				break;
		}
	}
	std::fputc('}', file);
}

[[nodiscard]] uint64_t RelativeUs(const State& state, uint64_t ts_ns) {
	return ts_ns <= state.start_ns ? 0 : (ts_ns - state.start_ns) / 1000;
}

void WriteEvent(FILE* file, const State& state, const Event& event) {
	if (event.kind == EventKind::Thread) {
		std::fprintf(file, "{\"type\":\"thread\",\"ts\":%llu,\"tid\":%u,\"name\":",
		             static_cast<unsigned long long>(RelativeUs(state, event.ts_ns)), event.tid);
		WriteJsonString(file, event.name);
		std::fputs("}\n", file);
		return;
	}
	std::fprintf(file, "{\"ts\":%llu,\"dur\":%llu,\"tid\":%u,\"cat\":",
	             static_cast<unsigned long long>(RelativeUs(state, event.ts_ns)),
	             static_cast<unsigned long long>(event.dur_ns / 1000), event.tid);
	WriteJsonString(file, event.category);
	std::fputs(",\"name\":", file);
	WriteJsonString(file, event.name);
	std::fprintf(file, ",\"frame\":%llu", static_cast<unsigned long long>(event.frame));
	if (event.args.Count() != 0) {
		std::fputs(",\"args\":", file);
		WriteArgs(file, event.args);
	}
	std::fputs("}\n", file);
}

void WriteSession(const State& state) {
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	std::fprintf(state.file,
	             "{\"type\":\"session\",\"ts\":%lld,\"build\":\"%s\",\"pid\":%u,"
	             "\"min_us\":%llu}\n",
	             static_cast<long long>(unix_ms), KYTY_BUILD_LABEL, CurrentProcessId(),
	             static_cast<unsigned long long>(state.min_ns / 1000));
}

void WriterMain(State* state) {
	std::vector<Event> batch;
	batch.reserve(BatchSize);
	WriteSession(*state);
	auto last_flush = Clock::now();

	for (;;) {
		batch.clear();
		{
			std::unique_lock lock(state->mutex);
			state->cv.wait_for(lock, FlushInterval, [state] {
				return state->stopping.load(std::memory_order_relaxed) || state->count != 0;
			});
			while (state->count != 0 && batch.size() < BatchSize) {
				batch.push_back(std::move(state->slots[state->head].event));
				state->head = (state->head + 1u) & QueueMask;
				--state->count;
			}
		}
		for (const auto& event: batch) {
			WriteEvent(state->file, *state, event);
		}
		state->written += batch.size();
		const auto now = Clock::now();
		if (now - last_flush >= FlushInterval) {
			std::fflush(state->file);
			last_flush = now;
		}
		if (batch.empty() && state->stopping.load(std::memory_order_relaxed)) {
			break;
		}
	}

	// `Push` refuses new events once stopping is set, so draining to an empty queue is final.
	for (;;) {
		batch.clear();
		{
			std::lock_guard lock(state->mutex);
			while (state->count != 0 && batch.size() < BatchSize) {
				batch.push_back(std::move(state->slots[state->head].event));
				state->head = (state->head + 1u) & QueueMask;
				--state->count;
			}
		}
		if (batch.empty()) {
			break;
		}
		for (const auto& event: batch) {
			WriteEvent(state->file, *state, event);
		}
		state->written += batch.size();
	}

	std::fprintf(state->file, "{\"type\":\"end\",\"events\":%llu,\"dropped\":%llu}\n",
	             static_cast<unsigned long long>(state->written),
	             static_cast<unsigned long long>(state->dropped.load(std::memory_order_relaxed)));
	std::fflush(state->file);
	std::fclose(state->file);
	state->file   = nullptr;
	state->closed = true;
}

[[nodiscard]] bool CategoryAllowed(const State& state, const char* category) {
	if (state.categories.empty() || category == nullptr) {
		return true;
	}
	for (const auto& allowed: state.categories) {
		if (allowed == category) {
			return true;
		}
	}
	return false;
}

void Push(State& state, const Event& event) {
	if (!state.enabled || state.stopping.load(std::memory_order_relaxed) ||
	    state.closed.load(std::memory_order_relaxed)) {
		return;
	}
	// Thread names are context, not events: they must survive a category filter.
	if (event.kind != EventKind::Thread && !CategoryAllowed(state, event.category)) {
		return;
	}
	std::unique_lock lock(state.mutex, std::try_to_lock);
	if (!lock.owns_lock() || state.stopping.load(std::memory_order_relaxed)) {
		state.dropped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	if (state.count == QueueSize) {
		state.dropped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	const bool was_empty          = state.count == 0;
	state.slots[state.tail].event = event;
	state.tail                    = (state.tail + 1u) & QueueMask;
	++state.count;
	lock.unlock();
	if (was_empty) {
		state.cv.notify_one();
	}
}

void Record(State& state, const char* category, const char* name, uint64_t ts_ns, uint64_t dur_ns,
            EventKind kind, const Args& args) {
	Event event;
	event.ts_ns    = ts_ns;
	event.dur_ns   = dur_ns;
	event.category = category;
	event.name     = name;
	event.kind     = kind;
	event.tid      = CurrentThreadId();
	event.frame    = g_frame.load(std::memory_order_relaxed);
	event.args     = args;
	Push(state, event);
}

void InitializeState(State& state) {
	const char* path = std::getenv("KYTY_TRACE_FILE");
	if (path == nullptr || path[0] == '\0') {
		return;
	}
	state.min_ns = 1'000'000;
	if (const char* min_us = std::getenv("KYTY_TRACE_MIN_US"); min_us != nullptr) {
		char*      end   = nullptr;
		const auto value = std::strtoull(min_us, &end, 10);
		if (end != min_us && *end == '\0') {
			state.min_ns = value * 1000;
		}
	}
	if (const char* cats = std::getenv("KYTY_TRACE_CAT"); cats != nullptr && cats[0] != '\0') {
		std::string list  = cats;
		size_t      start = 0;
		while (start <= list.size()) {
			const auto comma = list.find(',', start);
			const auto end   = comma == std::string::npos ? list.size() : comma;
			if (end > start) {
				state.categories.emplace_back(list.substr(start, end - start));
			}
			if (comma == std::string::npos) {
				break;
			}
			start = comma + 1;
		}
	}

	const std::filesystem::path file_path(path);
	std::error_code             error;
	if (file_path.has_parent_path()) {
		std::filesystem::create_directories(file_path.parent_path(), error);
	}
	state.file = OpenFile(file_path);
	if (state.file == nullptr) {
		std::fprintf(stderr, "[TRACE] cannot open %s\n", file_path.string().c_str());
		return;
	}
	std::setvbuf(state.file, nullptr, _IOFBF, 1u << 20u);
	state.slots    = std::make_unique<Slot[]>(QueueSize);
	state.start_ns = NowNs();
	state.enabled  = true;
	state.writer   = std::thread(WriterMain, &state);
	std::fprintf(stderr, "[TRACE] writing %s (min_us=%llu)\n", file_path.string().c_str(),
	             static_cast<unsigned long long>(state.min_ns / 1000));
}

[[nodiscard]] State& GetState() {
	auto* state = g_state.load(std::memory_order_acquire);
	if (state != nullptr) {
		return *state;
	}
	std::call_once(g_once, [] {
		auto* created = new State;
		InitializeState(*created);
		g_state.store(created, std::memory_order_release);
	});
	return *g_state.load(std::memory_order_acquire);
}

} // namespace

Args::Args(const Args& other): m_count(other.m_count) {
	for (uint32_t i = 0; i < m_count; ++i) {
		m_pairs[i] = other.m_pairs[i];
	}
}

Args& Args::operator=(const Args& other) {
	m_count = other.m_count;
	for (uint32_t i = 0; i < m_count; ++i) {
		m_pairs[i] = other.m_pairs[i];
	}
	return *this;
}

Args& Args::Add(const char* key, uint64_t value, Kind kind) {
	if (m_count < MaxArgs) {
		m_pairs[m_count++] = {key, value, kind};
	}
	return *this;
}

Scope::Scope(const char* category, const char* name, const Args& args)
    : m_category(category), m_name(name), m_args(args) {
	State& state = GetState();
	m_active     = state.enabled && CategoryAllowed(state, category);
	m_start_ns   = m_active ? NowNs() : 0;
}

Scope::~Scope() {
	if (!m_active) {
		return;
	}
	const uint64_t now   = NowNs();
	const uint64_t dur   = now - m_start_ns;
	State&         state = GetState();
	if (dur < state.min_ns) {
		return;
	}
	Record(state, m_category, m_name, m_start_ns, dur, EventKind::Span, m_args);
}

void Instant(const char* category, const char* name, const Args& args) {
	State& state = GetState();
	if (!state.enabled) {
		return;
	}
	Record(state, category, name, NowNs(), 0, EventKind::Instant, args);
}

void SpanNs(const char* category, const char* name, uint64_t start_ns, uint64_t dur_ns,
            const Args& args) {
	State& state = GetState();
	if (!state.enabled || dur_ns < state.min_ns) {
		return;
	}
	Record(state, category, name, start_ns, dur_ns, EventKind::Span, args);
}

void SetThreadName(const char* name) {
	if (name == nullptr || !Enabled()) {
		return;
	}
	State& state = GetState();
	Event  event;
	event.ts_ns = NowNs();
	event.name  = name;
	event.kind  = EventKind::Thread;
	event.tid   = CurrentThreadId();
	Push(state, event);
}

void SetFrame(uint64_t frame) {
	g_frame.store(frame, std::memory_order_relaxed);
}

bool Enabled() {
	return GetState().enabled;
}

void Initialize() {
	(void)GetState();
}

void Shutdown() {
	auto* state = g_state.load(std::memory_order_acquire);
	if (state == nullptr || !state->enabled) {
		return;
	}
	bool expected = false;
	if (!state->stopping.compare_exchange_strong(expected, true)) {
		return;
	}
	{
		std::lock_guard lock(state->mutex);
	}
	state->cv.notify_all();
	if (state->writer.joinable()) {
		state->writer.join();
	}
	std::fprintf(stderr, "[TRACE] %llu events, %llu dropped\n",
	             static_cast<unsigned long long>(state->written),
	             static_cast<unsigned long long>(state->dropped.load(std::memory_order_relaxed)));
}

} // namespace Common::Trace
