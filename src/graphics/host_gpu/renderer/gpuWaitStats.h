#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUWAITSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUWAITSTATS_H_

#include <cstdint>

namespace Libs::Graphics::GpuWaitStats {

// GPU synchronization costs, aggregated into one [WAITS] line every five seconds. A record is a
// relaxed atomic add (plus a steady-clock read where a duration is measured), so the always-on
// instrumentation stays cheap while showing how often work serializes.

enum class Point {
	CommandFinish,          // CommandScheduler::Finish
	CommandWait,            // CommandScheduler::Wait
	WaitPriorityOperations, // CommandScheduler::WaitPriorityOperations
};

void NoteSubmit();
void NoteUnmapCall(uint64_t ranges, uint64_t bytes);
// One call per Finish branch of RenderContext::UnmapMemoryRanges; the flags say which predicate
// (buffer registration, texture registration, pending priority work) matched.
void NoteUnmapFinish(uint64_t ranges, uint64_t bytes, bool buffer, bool texture, bool priority,
                     uint64_t finish_ns, uint64_t waitop_ns);
void NoteSemaphoreWaitCall();
void NoteSemaphoreBlocked(uint64_t ns);
void NotePoint(Point point, uint64_t ns);

[[nodiscard]] uint64_t NowNs();

class ScopedTimer final {
public:
	explicit ScopedTimer(Point point): m_point(point), m_start(NowNs()) {}
	~ScopedTimer() { NotePoint(m_point, NowNs() - m_start); }
	ScopedTimer(const ScopedTimer&)            = delete;
	ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
	Point    m_point;
	uint64_t m_start;
};

} // namespace Libs::Graphics::GpuWaitStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUWAITSTATS_H_
