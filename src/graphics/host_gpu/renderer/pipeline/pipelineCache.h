#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
struct ShaderParams;
class CommandBuffer;

namespace HW {
class Context;
class Shader;
class UserConfig;
} // namespace HW

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	vk::ShaderModule                             module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        function_code;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// The owning renderer serializes access, including saves while the GPU is running.
class PipelineCache {
public:
	// Without a shader store path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Finishes the queued writes and stops the store thread, then writes the driver cache if it
	// changed.
	void Save();

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
	};

	// Queue progress for the lookahead's scan diagnostics.
	struct PrefetchCounters {
		uint64_t attempts      = 0;
		uint64_t enqueued      = 0;
		uint64_t deduped       = 0;
		uint64_t dropped       = 0;
		// Pipelines a worker finished; failed counts the driver refusals among them.
		uint64_t compiled_gfx  = 0;
		uint64_t compiled_cs   = 0;
		uint64_t failed        = 0;
		// Lookahead lookups that found no cached program and skipped the event.
		uint64_t shader_misses = 0;
		// Render-thread misses queued by KYTY_ASYNC_PIPELINE.
		uint64_t immediate_enqueued = 0;
		uint64_t immediate_deduped  = 0;
		uint64_t immediate_dropped  = 0;
		uint64_t queue              = 0;
		uint64_t queue_peak         = 0;
		uint64_t workers            = 0;
		uint64_t workers_peak       = 0;
	};
	[[nodiscard]] PrefetchCounters GetPrefetchCounters();

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state);
	// The same, from a state snapshot a lookahead simulates.
	void GetGraphicsPrograms(const HW::Context& context, const HW::UserConfig& user_config,
	                         const HW::Shader& shaders, DrawRenderState& state);
	// Null skips the dispatch.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);

	// Compute pipelines stay on the inline path: skipping a dispatch drops guest-visible work,
	// and the measured stall is a draw's pipeline creation.
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);
	// The pipeline of a draw. With KYTY_ASYNC_PIPELINE the creation runs on a prefetch worker:
	// a miss queues the job and returns null, and the draw is skipped until a later frame finds
	// the published pipeline. Null is only possible with that variable on.
	Pipeline* GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);

	// Pipeline lookahead: derives the key of a future draw or dispatch from a simulated state,
	// compiling its programs but never creating a pipeline. Null when the real draw would skip
	// the pipeline or the state is not one the lookahead models; skip_reason names the reason.
	std::optional<GraphicsPipelineKey> LookaheadGraphicsPipeline(
	    const HW::Context& context, const HW::UserConfig& user_config, const HW::Shader& shaders,
	    uint32_t count, uint32_t instance_count, bool indirect,
	    const ShaderIndirectOffsets& indirect_offsets, const char** skip_reason);
	std::optional<uint64_t> LookaheadComputePipelineId(const HW::ComputeShaderInfo& regs,
	                                                   bool async_compute, uint32_t group_x,
	                                                   uint32_t group_y, uint32_t group_z,
	                                                   bool use_thread_dimensions,
	                                                   const char** skip_reason);
private:
	friend struct PipelineCacheTestAccess;

	// What RequestShaderTranslation did; defined and used by pipelineAsync.cpp.
	enum class ShaderTranslationRequest : uint8_t {
		Unavailable, // not queued: translate on the render thread
		Pending,     // a worker is translating it: the draw is skipped
		Posted,      // first request: the translation is queued, the draw is skipped
	};

	// The state KYTY_ASYNC_SHADER_COMPILE adds, defined in pipelineAsync.h.
	struct AsyncShaderCompile;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<ShaderModule>                    modules;
		bool                                         skip_dispatch = false;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         ShaderRecompiler::IR::PushData::Window  push_data);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	// [PIPE] instrumentation: what the render path asks the cache for and what it creates. The
	// hot path only adds to relaxed atomics; the per-key creation maps are guarded by
	// PipeStats::mutex and written once per creation, so no cache decision depends on them.
	enum class PipeCounter : size_t {
		GraphicsCalls,
		GraphicsHits,
		GraphicsInserts,
		GraphicsCreates,
		GraphicsDuplicates,
		ComputeCalls,
		ComputeHits,
		ComputeInserts,
		ComputeCreates,
		ComputeDuplicates,
		Count
	};

	struct PipeCreation {
		uint32_t                count = 0;
		// The path of the first creation; a later one from the other path is a duplicate.
		bool                    first_prefetch = false;
		std::array<uint64_t, 4> stage_ids {};
	};

	struct PipeStats {
		static constexpr size_t CounterCount = static_cast<size_t>(PipeCounter::Count);

		std::atomic<uint64_t> counters[CounterCount] {};
		// Creations per graphics key hash and per compute module id. Only creations lock it.
		std::mutex                                 mutex;
		std::unordered_map<uint64_t, PipeCreation> graphics_creations;
		std::unordered_map<uint64_t, uint32_t>     compute_creations;
		uint32_t                                   duplicate_logs = 0;
		// The [PIPE] line's deltas; only its thread reads and writes them.
		uint64_t                              reported[CounterCount] {};
		std::chrono::steady_clock::time_point reported_at = std::chrono::steady_clock::now();
		uint64_t                              prefetch_enqueued     = 0;
		uint64_t                              prefetch_deduped      = 0;
		uint64_t                              prefetch_compiled_gfx = 0;
		uint64_t                              prefetch_compiled_cs  = 0;
		uint64_t                              prefetch_failed       = 0;
		uint64_t                              immediate_enqueued   = 0;
		uint64_t                              immediate_deduped    = 0;
		uint64_t                              immediate_dropped    = 0;
	};

	// Compiles the pipelines of future draws and dispatches away from the render thread. A job
	// copies the modules, whose objects stay alive until this cache is destroyed.
	class PrefetchQueue {
	public:
		explicit PrefetchQueue(PipelineCache& cache): m_cache(cache) {}
		~PrefetchQueue() { Stop(); }
		KYTY_CLASS_NO_COPY(PrefetchQueue);
		// Queues the compute pipeline of `module`, once per module id.
		void EnqueueCompute(const ShaderModule& module);
		// Queues the graphics pipeline of `key` with copies of its stages, once per key.
		void EnqueueGraphics(const GraphicsPipelineKey& key, const DrawRenderState& state);
		// The queue's answer to a draw that missed the cache.
		enum class RequestStatus {
			Queued,     // first request; a worker will publish the pipeline
			Pending,    // already requested, or moved ahead of the lookahead queue
			Unavailable // not requested: the queue is full, stopping or has no driver cache
		};
		// Queues the pipeline a draw is waiting for, ahead of speculative jobs.
		[[nodiscard]] RequestStatus EnqueueGraphicsImmediate(const GraphicsPipelineKey& key,
		                                                     const DrawRenderState&      state);
		// Waits until the job queued for `hash` finishes, at most `timeout`.
		void WaitGraphics(std::size_t hash, std::chrono::milliseconds timeout);
		// Snapshot of the counters the lookahead's diagnostics read.
		[[nodiscard]] PrefetchCounters GetCounters();
		// Drops the queued jobs, wakes the workers and joins them.
		void Stop();

	private:
		// A worker that finds no job for this long exits; the next job starts another.
		static constexpr auto   IdleTimeout    = std::chrono::seconds {2};
		// Spacing of the throughput line while jobs are being queued or compiled.
		static constexpr auto   StatusInterval = std::chrono::seconds {5};
		static constexpr size_t MaxJobs        = 128;
		static constexpr size_t MaxWorkers     = 8;

		struct ComputeJob {
			ShaderModule module;
		};

		struct GraphicsJob {
			GraphicsPipelineKey         key;
			std::array<ShaderModule, 4> stages;
			std::array<bool, 4>         present {};
			// GraphicsPipelineKeyHash; identifies the job in the dedup set and the ready list.
			std::size_t hash = 0;
		};

		using Job = std::variant<ComputeJob, GraphicsJob>;

		struct Worker {
			std::thread thread;
			// The worker's own pipeline cache, created on its thread; null unless
			// KYTY_PREFETCH_CACHE_PER_WORKER is set, and null when creation failed so the
			// worker falls back to the shared driver cache.
			vk::PipelineCache cache = nullptr;
			// Set under m_mutex before the thread exits, so a later enqueue reaps it.
			bool finished = false;
		};

		// Wakes the draw that waits for a queued job, whether it published or failed.
		struct Waiter {
			std::promise<void>       promise;
			std::shared_future<void> future;
		};

		[[nodiscard]] static size_t WorkerLimit();
		// Requires m_mutex.
		void StartWorkerLocked();
		// Requires m_mutex. False when the queue is full.
		bool QueueLocked(Job&& job, bool immediate,
		                 std::vector<std::unique_ptr<Worker>>& retired);
		// Requires m_mutex. Number of jobs waiting in both queues.
		[[nodiscard]] size_t QueuedLocked() const {
			return m_immediate_jobs.size() + m_jobs.size();
		}
		// Requires m_mutex. Moves the speculative job of `hash` to the immediate queue.
		void PromoteImmediateLocked(std::size_t hash);
		// Wakes and forgets the waiter of `hash`, if the draw is still waiting.
		void CompleteGraphics(std::size_t hash);
		// Shared by the lookahead and the render path; `immediate` selects the queue.
		[[nodiscard]] RequestStatus EnqueueGraphicsJob(const GraphicsPipelineKey& key,
		                                               const DrawRenderState&      state,
		                                               bool                        immediate);
		void WorkerLoop(Worker& worker);
		void Compile(const ComputeJob& job, vk::PipelineCache cache);
		void Compile(const GraphicsJob& job, vk::PipelineCache cache);
		// Writes the throughput line, at most once per StatusInterval.
		void LogStatus();

		PipelineCache&                        m_cache;
		std::mutex                            m_mutex;
		std::condition_variable               m_ready;
		// A worker takes an immediate job before any speculative one.
		std::deque<Job>                       m_immediate_jobs;
		std::deque<Job>                       m_jobs;
		// Every request queued once; a pipeline that fails to compile is not retried.
		std::unordered_set<uint64_t>          m_requested_compute;
		std::unordered_set<std::size_t>       m_requested_graphics;
		// Draws waiting for an immediate job; guarded by m_mutex.
		std::unordered_map<std::size_t, std::shared_ptr<Waiter>> m_waiters;
		std::vector<std::unique_ptr<Worker>>  m_workers;
		std::atomic<uint64_t>                 m_attempts {0};
		std::atomic<uint64_t>                 m_enqueued {0};
		std::atomic<uint64_t>                 m_deduped {0};
		std::atomic<uint64_t>                 m_dropped {0};
		std::atomic<uint64_t>                 m_immediate_enqueued {0};
		std::atomic<uint64_t>                 m_immediate_deduped {0};
		std::atomic<uint64_t>                 m_immediate_dropped {0};
		// High-water marks; guarded by m_mutex.
		uint64_t                              m_queue_peak   = 0;
		uint64_t                              m_workers_peak = 0;
		std::atomic<uint64_t>                 m_compiled_gfx {0};
		std::atomic<uint64_t>                 m_compiled_cs {0};
		std::atomic<uint64_t>                 m_failed {0};
		std::chrono::steady_clock::time_point m_next_status_log;
		bool                                  m_stopping    = false;
		bool                                  m_full_logged = false;
	};

	GraphicContext&                        m_graphics;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	// The program cache, the module counters and the lookup key are render-thread state. The
	// async translation workers get copies of a stage's key and inputs and write only their
	// results; PumpAsync and the draw that takes a result touch this cache on the render thread.
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	// Lookahead lookups that found no cached program and were skipped instead of compiled.
	std::atomic<uint64_t> m_lookahead_shader_misses {0};
	ProgramKey                             m_lookup_key;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	// Written by prefetch workers too; the exit save must see their creations.
	std::atomic<bool>             m_driver_cache_dirty {false};
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// Guards both pipeline maps; the prefetch queue publishes under it. Never held while a
	// pipeline is compiled.
	std::mutex m_pipeline_mutex;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;
	// Translates graphics stages on workers; null unless KYTY_ASYNC_SHADER_COMPILE is set.
	std::unique_ptr<AsyncShaderCompile> m_async_shader;
	// Declared last, so its workers stop before the pipelines and modules they use go away.
	PrefetchQueue m_prefetch;

	PipeStats m_stats;
	// Declared last, so the [PIPE] logger stops before the counters it reads go away.
	std::jthread m_stats_thread;

	void AddPipeCounter(PipeCounter counter, uint64_t value = 1) noexcept {
		m_stats.counters[static_cast<size_t>(counter)].fetch_add(value,
		                                                        std::memory_order_relaxed);
	}
	// Counts one created pipeline for the key hash and logs the ones that are not the first.
	void RecordGraphicsCreation(const GraphicsPipelineKey& key, bool prefetch);
	void RecordComputeCreation(uint64_t module_id, bool prefetch);
	// Writes the [PIPE] line for the interval since the previous one.
	void LogPipeStats();
	void PipeStatsLoop(std::stop_token stop);

	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data);
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data);

	// pipelineAsync.cpp
	void PumpAsync();
	// Queues the translation of a graphics stage. Unavailable means the caller must translate on
	// this thread, as it did before the environment variable existed.
	template <typename InputInfo>
	[[nodiscard]] ShaderTranslationRequest RequestShaderTranslation(
	    const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
	    const ShaderRecompiler::CompileOptions& options);
	// Takes the finished translation of `key`, with the resource plan extracted from it.
	[[nodiscard]] std::unique_ptr<ShaderRecompiler::TranslateResult>
	TakeShaderTranslation(const ProgramKey& key, ShaderRecompiler::IR::ResourcePlan& plan);
	void InitializeDriverCache();
	// Destroys the pipeline and the layouts it owns.
	void DestroyPipeline(Pipeline& pipeline);
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	// The workers' half of CheckpointDriverCache: no interval, the exit save writes it.
	void MarkDriverCacheDirty() noexcept {
		m_driver_cache_dirty.store(true, std::memory_order_relaxed);
	}
	void WriteDriverCache() const;

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	bool LoadRecord(std::span<const uint8_t>& records);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);
};

// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// The pipeline key a draw produces from its state. Shared by the render path and the lookahead.
GraphicsPipelineKey BuildGraphicsPipelineKey(const GraphicContext&  graphics,
                                             const HW::Context&     context,
                                             const HW::UserConfig&  user_config,
                                             const DrawRenderState& state,
                                             const DrawTargets&     targets);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache,
                            bool                                       allow_failure = false);
bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            bool allow_failure = false);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
