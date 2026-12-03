#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTRACE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTRACE_H_

#include <cstdint>

namespace Libs::Graphics {

struct ShaderStageRuntime;

// Ring of the last recorded GPU commands, dumped when the master semaphore wait fails. Recording
// an entry is a counter increment and a slot write: no allocation, formatting, or I/O.
namespace GpuTrace {

enum class Kind : uint32_t {
	DrawIndexed = 0,
	DrawAuto,
	DrawIndexedIndirect,
	DrawIndirect,
	DispatchDirect,
	DispatchIndirect,
	Submit,
};

enum class Stage : uint32_t { None = 0, Vs, Ls, Hs, Tes, Ps, Cs, Mesh };

// Written atomic images kept per entry; a program with more is marked truncated.
constexpr uint32_t MaxImages = 8;

// A written atomic image of the command's program. A null storage binding for an unsupported
// format faults the device, so the flag names what Vulkan cannot execute.
struct Image {
	uint32_t index       = 0;
	uint32_t format      = 0;
	uint64_t address     = 0;
	bool     unsupported = false;
	bool     atomic64    = false;
};

struct Entry {
	uint64_t frame      = 0; // GPU frame number at record time.
	uint64_t tick       = 0; // Scheduler tick the command is submitted with.
	uint64_t known_tick = 0; // GPU tick known when the command was recorded.
	Kind     kind       = Kind::DrawIndexed;
	// The stage the shader fields and images below belong to.
	Stage    stage       = Stage::None;
	uint64_t shader_hash = 0;
	uint64_t module_id   = 0;
	uint64_t shader_addr = 0; // Guest address of the shader binary.
	uint64_t pipeline    = 0;
	uint64_t args_addr   = 0; // Indirect argument records; 0 when the command is direct.
	// index_count or vertex_count, instance_count, dispatch groups. An indirect dispatch records
	// the argument values read for the diagnostics; 0 when they could not be read.
	uint32_t count[3]    = {0, 0, 0};
	uint32_t image_count = 0;
	// The program's image count differs from its bound resource snapshot.
	bool  snapshot_mismatch = false;
	bool  images_truncated  = false;
	// A diagnostic skip (KYTY_SKIP_SHADER_HASH) suppressed the command before submission.
	bool  skipped           = false;
	Image images[MaxImages];
};

// Fills the stage identity and its written atomic images.
void SetStage(Entry& entry, const ShaderStageRuntime& runtime, Stage stage, uint64_t shader_addr);

void Record(const Entry& entry);

// One [GPUTRACE] line per entry, newest first. result is vk::to_string of the failed wait.
void Dump(const char* result, uint64_t wait_tick, uint64_t known_tick, uint64_t last_tick);

} // namespace GpuTrace

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTRACE_H_
