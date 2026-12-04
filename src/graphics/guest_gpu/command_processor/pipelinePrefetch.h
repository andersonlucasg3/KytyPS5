#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H

#include <cstdint>

namespace Libs::Graphics {

// KYTY_PREFETCH_PIPELINES: reads the environment once. Off unless set to a nonzero value.
bool PipelinePrefetchEnabled();

// KYTY_PREFETCH_COMPILE: compiles the pipelines of future dispatches on worker threads. Reads
// the environment once and has no effect unless KYTY_PREFETCH_PIPELINES is on.
bool PipelinePrefetchCompileEnabled();

// KYTY_PREFETCH_CACHE_ONLY: derives the keys of future draws and dispatches only from programs
// the pipeline cache already holds, never compiling a shader. Reads the environment once and has
// no effect unless KYTY_PREFETCH_PIPELINES is on.
bool PipelinePrefetchCacheOnlyEnabled();

// Draw and dispatch opcodes that can trigger a lookahead scan.
bool IsPipelinePrefetchOpcode(uint32_t opcode);

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H
