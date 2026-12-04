#ifndef KYTY_COMMON_TRACE_H_
#define KYTY_COMMON_TRACE_H_

#include "common/common.h"

#include <cstdint>

namespace Common::Trace {

// Opt-in event trace for offline analysis. KYTY_TRACE_FILE selects the JSONL output; without it
// every call below is an atomic load (Enabled()) and the instrumented code keeps its untouched
// behaviour. KYTY_TRACE_MIN_US (default 1000) drops shorter scopes; KYTY_TRACE_CAT is an optional
// comma-separated category allow-list.
//
// A record is a steady-clock read plus a non-blocking push into a bounded queue; the writer thread
// formats the JSONL, flushes every 500 ms and at shutdown. A full or contended queue drops the
// event and bumps a counter, so tracing never stalls the render thread.
//
// Timestamps are monotonic microseconds since tracing started. Thread ids are host thread ids;
// SetThreadName records the readable name once per thread. Keys and string values must outlive the
// event: use literals or other static storage.

constexpr uint32_t MaxArgs = 12;

class Args final {
public:
	enum class Kind : uint8_t { Int, Uint, Str };

	struct Pair {
		const char* key;
		uint64_t    value;
		Kind        kind;
	};

	Args() = default;
	Args(const Args& other);
	Args& operator=(const Args& other);

	Args& I(const char* key, int64_t value) {
		return Add(key, static_cast<uint64_t>(value), Kind::Int);
	}
	Args& U(const char* key, uint64_t value) { return Add(key, value, Kind::Uint); }
	Args& S(const char* key, const char* value) {
		return Add(key, reinterpret_cast<uint64_t>(value), Kind::Str);
	}
	Args& B(const char* key, bool value) { return U(key, value ? 1u : 0u); }

	[[nodiscard]] const Pair* Data() const { return m_pairs; }
	[[nodiscard]] uint32_t    Count() const { return m_count; }

private:
	Args& Add(const char* key, uint64_t value, Kind kind);

	Pair     m_pairs[MaxArgs];
	uint32_t m_count = 0;
};

// RAII span. The duration is measured with steady_clock and only queued when it reaches
// KYTY_TRACE_MIN_US. Args can be filled as they become known through the builder methods, which is
// how a call site reports values derived after the entry timestamp.
// The constructor's `args` copy is not guarded: a default-constructed Args copies nothing, while a
// caller that fills an Args before the scope already paid for the values it passes in.
class Scope final {
public:
	explicit Scope(const char* category, const char* name, const Args& args = {});
	~Scope();

	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

	// Telemetry only: nothing is stored while the scope is inactive (tracing off or the category is
	// filtered), so hot call sites keep their chain without paying for the argument writes.
	Scope& I(const char* key, int64_t value) {
		if (m_active) {
			m_args.I(key, value);
		}
		return *this;
	}
	Scope& U(const char* key, uint64_t value) {
		if (m_active) {
			m_args.U(key, value);
		}
		return *this;
	}
	Scope& S(const char* key, const char* value) {
		if (m_active) {
			m_args.S(key, value);
		}
		return *this;
	}
	Scope& B(const char* key, bool value) {
		if (m_active) {
			m_args.B(key, value);
		}
		return *this;
	}

	[[nodiscard]] Args& MutableArgs() { return m_args; }
	// False when tracing is off or this category is filtered out; call sites use it to skip
	// argument values that cost more than a register read.
	[[nodiscard]] bool Active() const { return m_active; }

private:
	const char* m_category;
	const char* m_name;
	Args        m_args;
	uint64_t    m_start_ns;
	bool        m_active;
};

// Point event (audio queue changes and the like); always recorded when tracing is enabled.
void Instant(const char* category, const char* name, const Args& args = {});

// Records an already measured span, for code that times itself (DrawStats). start_ns is a
// steady_clock timestamp in nanoseconds, as returned by DrawStats::NowNs.
void SpanNs(const char* category, const char* name, uint64_t start_ns, uint64_t dur_ns,
            const Args& args = {});

// Registers the calling thread's readable name; ignored when tracing is disabled.
void SetThreadName(const char* name);

// Current frame number copied into every event; the present path keeps it up to date.
void SetFrame(uint64_t frame);

[[nodiscard]] bool Enabled();

void Initialize();
void Shutdown();

struct Lifecycle {
	static constexpr const char* name               = "Trace";
	static constexpr auto        initialize         = Trace::Initialize;
	static constexpr auto        shutdown           = Trace::Shutdown;
	static constexpr auto        emergency_shutdown = Trace::Shutdown;
};

} // namespace Common::Trace

#endif /* KYTY_COMMON_TRACE_H_ */
