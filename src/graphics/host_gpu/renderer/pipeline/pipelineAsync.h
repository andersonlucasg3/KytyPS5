#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEASYNC_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEASYNC_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

// The translation of a graphics stage the cache does not hold is made on worker threads, and the
// draw that needs it is skipped until a later frame finds it ready.
// Only the frontend translation and the resource-plan extraction leave the render thread: the
// worker reads nothing but its own copy of the stage inputs. Compiling the module, materializing
// resources and touching the caches stay on the render thread, which applies the finished
// translations in PumpAsync. (Adapted from the --async-shader-compile design of upstream PR #2119.)
namespace Libs::Graphics {

// On by default: a shader miss must not stall the render thread. KYTY_ASYNC_SHADER_COMPILE=0
// turns it off. Read once.
[[nodiscard]] bool AsyncShaderCompileEnabled();
// 2..4, from the host's processor count.
[[nodiscard]] uint32_t AsyncShaderWorkerCount();

// A small pool for the translations. Worker 0 takes the oldest queued job and the others take the
// one a draw asked for last, so the shader the scene on screen is waiting for goes first.
class ShaderWorkers {
public:
	// A queued job; a draw that still wants it calls Touch.
	struct Job {
		Common::UniqueFunction<void> run;
		uint64_t                     sequence = 0;
		std::atomic<uint64_t>        asked {0};

		void Touch() noexcept;
	};
	using JobPtr = std::shared_ptr<Job>;

	explicit ShaderWorkers(uint32_t threads);
	~ShaderWorkers() { Stop(); }
	KYTY_CLASS_NO_COPY(ShaderWorkers);

	// Null once stopped.
	JobPtr Post(Common::UniqueFunction<void>&& job);
	// The jobs that have not started.
	[[nodiscard]] size_t Queued();
	// Drops the jobs that have not started and waits for the ones that have.
	void Stop();

private:
	// Under m_mutex: whether a job may be taken now, and the one worker `index` takes.
	[[nodiscard]] bool   CanPick() const;
	[[nodiscard]] JobPtr Pick(uint32_t index);

	std::mutex                  m_mutex;
	std::condition_variable_any m_ready;
	std::vector<JobPtr>         m_jobs;
	uint64_t                    m_next_sequence = 0;
	bool                        m_stopped       = false;
	// Declared last, so the threads exist only once everything they use does.
	std::vector<std::jthread> m_threads;
};

// The state KYTY_ASYNC_SHADER_COMPILE adds to PipelineCache. Only pipelineCache.cpp and
// pipelineAsync.cpp include this. The render-thread-only members are marked; the worker only
// writes to `done`, under `done_mutex`.
struct PipelineCache::AsyncShaderCompile {
	explicit AsyncShaderCompile(uint32_t threads): workers(threads) {}

	// A graphics stage copied off the render thread. The compile options point into these
	// members, so a StageInputs is never copied or moved.
	struct StageInputs {
		ProgramKey                                                key;
		std::variant<ShaderVertexInputInfo, ShaderPixelInputInfo> info;
		std::vector<uint32_t>                                     code;
		std::vector<uint32_t>                                     back_code;
		std::array<uint32_t, 40>                                  user_data {};
		// Filled on the render thread, before the job runs.
		ShaderRecompiler::Spirv::Profile     profile;
		ShaderRecompiler::CompileOptions     options;

		StageInputs()                              = default;
		StageInputs(const StageInputs&)            = delete;
		StageInputs& operator=(const StageInputs&) = delete;
	};

	// What a worker finished: the translation and the plan extracted from it.
	struct Translation {
		std::shared_ptr<StageInputs>                       inputs;
		std::unique_ptr<ShaderRecompiler::TranslateResult> translated;
		ShaderRecompiler::IR::ResourcePlan                 plan;
		// When the translation finished, for the timeout.
		uint64_t since = 0;
	};

	// Called by the workers.
	void Finish(Translation&& translation) {
		std::scoped_lock lock(done_mutex);
		done.push_back(std::move(translation));
	}
	// Render thread: installs what the workers finished and drops the stale translations.
	void Pump();
	// Render thread: takes the finished translation of `key`, with its resource plan.
	std::unique_ptr<ShaderRecompiler::TranslateResult> Take(const ProgramKey& key,
	                                                       ShaderRecompiler::IR::ResourcePlan& plan);
	[[nodiscard]] bool InFlight(const ProgramKey& key) const;
	void               Touch(const ProgramKey& key);
	// Writes the status line every two seconds while translations are in flight.
	void Report();

	ShaderWorkers workers;
	std::mutex    done_mutex;
	// Finished by the workers, applied by Pump. Only lock done_mutex to touch it.
	std::vector<Translation> done;
	// Render thread only: the translations being made and the finished ones no draw took yet.
	std::unordered_map<ProgramKey, ShaderWorkers::JobPtr, ProgramKeyHash> in_flight;
	std::unordered_map<ProgramKey, Translation, ProgramKeyHash>           ready;
	uint64_t last_report_ms   = 0;
	uint64_t reported_skipped = 0;
	uint64_t posted           = 0;
	uint64_t completed        = 0;
	uint64_t consumed         = 0;
	uint64_t discarded        = 0;
	bool     was_busy         = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEASYNC_H_
