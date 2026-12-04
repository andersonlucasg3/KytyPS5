#ifndef EMULATOR_INCLUDE_EMULATOR_KERNEL_KWAITTRACE_H_
#define EMULATOR_INCLUDE_EMULATOR_KERNEL_KWAITTRACE_H_

#include <cstdint>

namespace Libs::LibKernel::KwaitTrace {

// Opt-in measurement of the blocking kernel waits that can stall the guest. KYTY_TRACE_KWAITS=1
// turns it on; while it is off, each site only fills a few words of Detail and checks one cached
// bool, with no clock read and no lock. A wait reports a line when it returns after 100 ms or more,
// with its result; a wait still blocked after 2 s also reports while blocked (again every 10 s), so
// a wait that never returns shows up instead of staying silent. Lines are capped at 20 per second
// process-wide and each line reports how many the cap dropped.
//
// Construct the Scope before the site takes its lock: member destructors run in reverse order, so
// the line is written after that lock is released.
//
// Line format: [KWAIT] site=eventflag ptr=0x.. bits=.. mode=.. name=".." timeout=..
// blocked_ms=N result=.. [out=N] thread=N [suppressed=N]. Fields that do not apply are omitted;
// `timeout` is `inf` or the requested timeout in microseconds; `result` is the kernel result in
// hex, `blocked` while the wait is still blocked, or `unknown` if the site never set it.

struct Detail {
	uint64_t    bits       = 0;
	uint32_t    mode       = 0;
	uint64_t    timeout_us = 0;
	const char* name       = nullptr; // Owned by the site and outlives the Scope.
	bool        has_bits   = false;
	bool        has_mode   = false;
	bool        infinite   = false;
};

class Scope final {
public:
	Scope(const char* site, const void* ptr, const Detail& detail = {});
	~Scope();

	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

	// Records the kernel result and returns it, so a site can `return kwait.Result(ret);`.
	int Result(int result);
	// Records how many events an equeue wait delivered.
	void Out(int out);

private:
	const char* m_site;
	const void* m_ptr;
	Detail      m_detail;
	uint64_t    m_start_ns   = 0;
	int         m_result     = 0;
	int         m_out        = 0;
	int         m_slot       = -1;
	bool        m_active     = false;
	bool        m_has_result = false;
	bool        m_has_out    = false;
};

} // namespace Libs::LibKernel::KwaitTrace

#endif /* EMULATOR_INCLUDE_EMULATOR_KERNEL_KWAITTRACE_H_ */
