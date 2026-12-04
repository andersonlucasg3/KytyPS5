#include "kernel/kwaitTrace.h"

#include "common/logging/log.h"
#include "common/threads.h"
#include "common/timer.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <string>
#include <thread>

namespace Libs::LibKernel::KwaitTrace {

namespace {

// A wait that returns is reported from 100 ms up. A wait still blocked is reported from 2 s up and
// then every 10 s, which makes a wait that never returns visible.
constexpr uint64_t ReportThresholdNs  = 100'000'000;
constexpr uint64_t OngoingThresholdNs = 2'000'000'000;
constexpr uint64_t RepeatIntervalNs   = 10'000'000'000;
// 20 lines per second process-wide.
constexpr uint64_t LineIntervalNs = 50'000'000;

constexpr size_t MaxActiveWaits = 64;

struct ActiveWait {
	bool        active = false;
	const char* site   = nullptr;
	const void* ptr    = nullptr;
	Detail      detail;
	uint64_t    start_ns       = 0;
	uint64_t    last_report_ns = 0;
	int         thread         = 0;
};

struct State {
	std::mutex            mutex;
	ActiveWait            waits[MaxActiveWaits];
	std::atomic<uint64_t> last_line_ns {0};
	std::atomic<uint64_t> suppressed {0};
	bool                  watchdog_started = false;
};

State& GetState() {
	// Leaked on purpose: the detached watchdog and exiting threads keep using it.
	static State* state = new State;
	return *state;
}

bool EnabledFromEnv() {
	const char* value = std::getenv("KYTY_TRACE_KWAITS");
	return value != nullptr && std::strcmp(value, "0") != 0;
}

bool Enabled() {
	static const bool enabled = EnabledFromEnv();
	return enabled;
}

// Claims the right to print one line; false when the rate limit dropped it.
bool BeginLine(uint64_t now_ns) {
	auto&    state = GetState();
	uint64_t last  = state.last_line_ns.load(std::memory_order_relaxed);
	for (;;) {
		if (last != 0 && now_ns - last < LineIntervalNs) {
			return false;
		}
		if (state.last_line_ns.compare_exchange_weak(last, now_ns, std::memory_order_relaxed)) {
			return true;
		}
	}
}

std::string Fields(const char* site, const void* ptr, const Detail& detail) {
	auto line = fmt::format("site={} ptr=0x{:016x}", site,
	                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
	if (detail.has_bits) {
		line += fmt::format(" bits=0x{:x}", detail.bits);
	}
	if (detail.has_mode) {
		line += fmt::format(" mode=0x{:x}", detail.mode);
	}
	if (detail.name != nullptr) {
		line += fmt::format(" name=\"{}\"", detail.name);
	}
	line += detail.infinite ? " timeout=inf" : fmt::format(" timeout={}us", detail.timeout_us);
	return line;
}

void WriteLine(const std::string& line) {
	LOGF("[KWAIT] %s\n", line.c_str());
}

// Returns the completion lines the rate limit dropped since the last written line.
std::string SuppressedSuffix() {
	const auto suppressed = GetState().suppressed.exchange(0, std::memory_order_relaxed);
	return suppressed == 0 ? std::string {} : fmt::format(" suppressed={}", suppressed);
}

void ReportOngoing(size_t index, const ActiveWait& wait, uint64_t now_ns) {
	const uint64_t blocked_ns = now_ns - wait.start_ns;
	if (blocked_ns < OngoingThresholdNs) {
		return;
	}
	if (wait.last_report_ns != 0 && now_ns - wait.last_report_ns < RepeatIntervalNs) {
		return;
	}
	if (!BeginLine(now_ns)) {
		return;
	}

	auto& state = GetState();
	{
		std::lock_guard lock(state.mutex);
		auto&           live = state.waits[index];
		if (live.active && live.start_ns == wait.start_ns) {
			live.last_report_ns = now_ns;
		}
	}

	WriteLine(fmt::format("{} blocked_ms={} result=blocked thread={}{}",
	                      Fields(wait.site, wait.ptr, wait.detail), blocked_ns / 1'000'000,
	                      wait.thread, SuppressedSuffix()));
}

void Watchdog() {
	for (;;) {
		std::this_thread::sleep_for(std::chrono::milliseconds(100));

		auto&      state = GetState();
		size_t     indices[MaxActiveWaits] {};
		ActiveWait snapshot[MaxActiveWaits] {};
		size_t     count = 0;
		{
			std::lock_guard lock(state.mutex);
			for (size_t i = 0; i < MaxActiveWaits; i++) {
				if (state.waits[i].active) {
					indices[count]  = i;
					snapshot[count] = state.waits[i];
					count++;
				}
			}
		}

		const uint64_t now_ns = Common::SteadyNs();
		for (size_t i = 0; i < count; i++) {
			ReportOngoing(indices[i], snapshot[i], now_ns);
		}
	}
}

void StartWatchdog() {
	auto& state = GetState();
	bool  start = false;
	{
		std::lock_guard lock(state.mutex);
		if (!state.watchdog_started) {
			state.watchdog_started = true;
			start                  = true;
		}
	}
	if (start) {
		std::thread(Watchdog).detach();
	}
}

} // namespace

Scope::Scope(const char* site, const void* ptr, const Detail& detail)
    : m_site(site), m_ptr(ptr), m_detail(detail) {
	m_active = Enabled();
	if (!m_active) {
		return;
	}
	m_start_ns = Common::SteadyNs();

	StartWatchdog();

	auto&           state = GetState();
	std::lock_guard lock(state.mutex);
	for (size_t i = 0; i < MaxActiveWaits; i++) {
		auto& wait = state.waits[i];
		if (wait.active) {
			continue;
		}
		wait.active   = true;
		wait.site     = site;
		wait.ptr      = ptr;
		wait.detail   = detail;
		wait.start_ns = m_start_ns;
		wait.thread   = Common::Thread::GetThreadIdUnique();
		m_slot        = static_cast<int>(i);
		return;
	}
	// The table is full; this wait is still timed and reported when it returns.
}

Scope::~Scope() {
	if (!m_active) {
		return;
	}

	auto& state = GetState();
	if (m_slot >= 0) {
		std::lock_guard lock(state.mutex);
		state.waits[m_slot] = ActiveWait {};
	}

	const uint64_t now_ns     = Common::SteadyNs();
	const uint64_t blocked_ns = now_ns - m_start_ns;
	if (blocked_ns < ReportThresholdNs) {
		return;
	}
	if (!BeginLine(now_ns)) {
		state.suppressed.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	auto line =
	    fmt::format("{} blocked_ms={}", Fields(m_site, m_ptr, m_detail), blocked_ns / 1'000'000);
	line += m_has_result ? fmt::format(" result=0x{:08x}", static_cast<uint32_t>(m_result))
	                     : " result=unknown";
	if (m_has_out) {
		line += fmt::format(" out={}", m_out);
	}
	line += fmt::format(" thread={}", Common::Thread::GetThreadIdUnique());
	line += SuppressedSuffix();
	WriteLine(line);
}

int Scope::Result(int result) {
	m_result     = result;
	m_has_result = true;
	return result;
}

void Scope::Out(int out) {
	m_out     = out;
	m_has_out = true;
}

} // namespace Libs::LibKernel::KwaitTrace
