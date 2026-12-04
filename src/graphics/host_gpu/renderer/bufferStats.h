#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERSTATS_H_

#include <cstdint>

namespace Libs::Graphics::BufferStats {

// BufferCache::DownloadBufferMemory costs, aggregated into one [BUF] line every five seconds. A
// record is a relaxed atomic add (plus a steady-clock read where a duration is measured), and the
// top-buffer sample takes a mutex at most once per ten milliseconds, so the instrumentation stays
// cheap while showing what the GPU-to-CPU readbacks cost. KYTY_BUF_STATS=0 disables it, like the
// [DRAW] line.

// One DownloadBufferMemory call. `copies` is the number of packed ranges and `bytes` their total
// size in the download buffer; zero copies means no dirty range was found and nothing was
// transferred.
void NoteCall(uint64_t buffer_address, uint64_t copies, uint64_t bytes);
// A download that BufferCache's KYTY_BUF_PREFETCH queued at the suspend point, in guest bytes.
void NotePrefetch(uint64_t bytes);
// The synchronous mode's wait on the current tick, before the host copy is published.
void NoteSyncWait(uint64_t ns);
void NoteAsync();

[[nodiscard]] uint64_t NowNs();

} // namespace Libs::Graphics::BufferStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERSTATS_H_
