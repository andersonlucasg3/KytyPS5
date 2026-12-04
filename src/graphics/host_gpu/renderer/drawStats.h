#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_

#include <cstdint>

namespace Libs::Graphics::DrawStats {

// CPU phases of the draw path, aggregated into one [DRAW] line every five seconds. A record is a
// relaxed atomic add (plus a steady-clock read where a duration is measured), so the always-on
// instrumentation stays cheap while showing where a draw's CPU time goes.

enum class Phase {
	Prepare,  // RenderExecutor::PrepareDrawRenderState: programs and render targets.
	Programs, // PipelineCache::GetGraphicsPrograms, a subset of Prepare.
	Bindings, // PrepareBindings/PrepareGraphicsBindings: descriptors, images and samplers.
	Buffers,  // Vertex, index and indirect argument buffers acquired for the draw.
	Pipeline, // GetGraphicsPipeline: key building, map lookup and creation.
	Create,   // CreatePipelineInternal, a subset of Pipeline.
	Targets,  // AcquireRenderTargets: the render pass and image layouts.
	Record,   // vkCmd recording: binds, dynamic state, push constants, draw and barriers.
	Flush,    // CommandScheduler::Flush: submit and the next command buffer.
	Count
};

// One DrawIndex/DrawAuto call; draws are the calls that reach ExecutePreparedDraw.
void NoteCall();
// `total_ns` spans the call from DrawIndex/DrawAuto entry to the recorded draw.
void NoteDraw(uint64_t total_ns, uint64_t frame);
void NotePhase(Phase phase, uint64_t ns);

[[nodiscard]] uint64_t NowNs();

class ScopedTimer final {
public:
	explicit ScopedTimer(Phase phase): m_phase(phase), m_start(NowNs()) {}
	~ScopedTimer() { NotePhase(m_phase, NowNs() - m_start); }
	ScopedTimer(const ScopedTimer&)            = delete;
	ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
	Phase    m_phase;
	uint64_t m_start;
};

} // namespace Libs::Graphics::DrawStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTATS_H_
