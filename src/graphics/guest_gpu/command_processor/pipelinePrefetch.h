#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H

#include <cstdint>

namespace Libs::Graphics {

// KYTY_PREFETCH_PIPELINES: reads the environment once. Off unless set to a nonzero value.
bool PipelinePrefetchEnabled();

// Draw and dispatch opcodes that can trigger a lookahead scan.
bool IsPipelinePrefetchOpcode(uint32_t opcode);

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PIPELINE_PREFETCH_H
