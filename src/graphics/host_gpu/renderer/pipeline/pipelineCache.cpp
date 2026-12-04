#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/pipelinePrefetch.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/drawStats.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineAsync.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/skippedDraws.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <ranges>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {10};

// KYTY_PIPELINE_CACHE_SAVE_SECONDS overrides the save interval, clamped to 30..3600 seconds.
std::chrono::seconds ConfiguredDriverCacheSaveInterval() {
	static const auto resolved = [] {
		auto interval = std::chrono::duration_cast<std::chrono::seconds>(DriverCacheSaveInterval);
		const char* value = std::getenv("KYTY_PIPELINE_CACHE_SAVE_SECONDS");
		if (value != nullptr && value[0] != '\0') {
			char*      end     = nullptr;
			const auto seconds = std::strtoll(value, &end, 10);
			if (end != value && *end == '\0') {
				interval = std::chrono::seconds {std::clamp<long long>(seconds, 30, 3600)};
			}
		}
		return interval;
	}();
	return resolved;
}

// Logs about prefetched pipelines stop after this many of each outcome.
constexpr uint32_t MaxPrefetchLogs = 32;

// Spacing of the [PIPE] line, and how many duplicate creations it spells out.
constexpr auto     PipeStatusInterval = std::chrono::seconds {5};
constexpr uint32_t MaxDuplicateLogs   = 32;

// Compact stage, rendering and static state for the duplicate log and the [PIPE] top list.
std::string StageSummary(const std::array<uint64_t, 4>& stage_ids) {
	constexpr std::array<const char*, 4> names {"vs", "hs", "tes", "ps"};
	std::string                          text;
	for (size_t i = 0; i < names.size(); i++) {
		if (stage_ids[i] == 0) {
			continue;
		}
		text += fmt::format("{}{}=0x{:016x}", text.empty() ? "" : ",", names[i], stage_ids[i]);
	}
	return text.empty() ? "none" : text;
}

std::string RenderingSummary(const PipelineRenderingState& rendering) {
	std::string colors;
	for (uint32_t i = 0; i < std::min<uint32_t>(rendering.color_count, RENDER_COLOR_ATTACHMENTS_MAX);
	     i++) {
		colors += fmt::format("{}{}", i == 0 ? "" : ",", vk::to_string(rendering.color_formats[i]));
	}
	return fmt::format("colors={}[{}] depth={} stencil={}", rendering.color_count, colors,
	                   vk::to_string(rendering.depth_format),
	                   vk::to_string(rendering.stencil_format));
}

std::string StaticParamsSummary(const PipelineStaticParameters& params) {
	uint32_t blend = 0;
	uint32_t mask  = 0;
	for (uint32_t i = 0; i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
		blend |= params.blend_enable[i] ? 1u << i : 0u;
		mask |= params.color_mask[i] << (i * 4);
	}
	return fmt::format(
	    "topo={} patch={} samples={} restart={} shading={} a2c={} blend=0x{:02x} mask=0x{:08x}",
	    vk::to_string(params.topology), params.patch_control_points, params.samples,
	    params.primitive_restart_enable, params.sample_shading_enable,
	    params.alpha_to_coverage_enable, blend, mask);
}

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

// KYTY_ASYNC_PIPELINE: a draw that misses the cache queues its pipeline for the prefetch workers
// and skips the frame, so the render thread never creates a pipeline inline. On by default: an
// inline driver compile stalls the frame for as long as the vendor compiler runs.
// KYTY_ASYNC_PIPELINE=0 restores the inline path for an A/B.
bool AsyncPipelineEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_ASYNC_PIPELINE");
		if (value != nullptr && std::strcmp(value, "0") == 0) {
			PipelineCacheLog("PSO async: disabled (KYTY_ASYNC_PIPELINE=0); creating pipelines inline");
			return false;
		}
		PipelineCacheLog("PSO async: pipeline creation moved off the render thread (default)");
		return true;
	}();
	return enabled;
}

// KYTY_ASYNC_PIPELINE_WAIT_MS: how long such a draw waits for its pipeline before skipping the
// frame, clamped to 0..10000 ms. Zero skips immediately.
std::chrono::milliseconds AsyncPipelineWait() {
	static const auto resolved = [] {
		long long   milliseconds = 0;
		const char* value        = std::getenv("KYTY_ASYNC_PIPELINE_WAIT_MS");
		if (value != nullptr && value[0] != '\0') {
			char* end = nullptr;
			const auto parsed = std::strtoll(value, &end, 10);
			if (end != value && *end == '\0') {
				milliseconds = std::clamp<long long>(parsed, 0, 10000);
			}
		}
		return std::chrono::milliseconds {milliseconds};
	}();
	return resolved;
}

// KYTY_PREFETCH_CACHE_PER_WORKER: every prefetch worker creates its own vk::PipelineCache instead
// of sharing the driver cache. A VkPipelineCache needs external synchronization, so a shared one
// may serialize the workers inside the driver. Experimental and off by default.
bool PerWorkerPipelineCacheEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PREFETCH_CACHE_PER_WORKER");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// The calling worker owns the returned cache; null means it keeps using the shared driver cache.
vk::PipelineCache CreateWorkerPipelineCache(vk::Device device) {
	// No initial data: the per-worker caches are not persisted, so they start empty.
	vk::PipelineCacheCreateInfo create {};
	vk::PipelineCache           cache  = nullptr;
	const auto                  result = device.createPipelineCache(&create, nullptr, &cache);
	if (result != vk::Result::eSuccess) {
		// One line for the run: every worker would fail the same way.
		static std::atomic<bool> logged {false};
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			PipelineCacheLog(
			    "PSO workers: per-worker pipeline cache creation failed ({}); using the shared "
			    "driver cache",
			    vk::to_string(result));
		}
		return nullptr;
	}
	return cache;
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

} // namespace

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .ray_query              = graphics.ray_query_enabled};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window push_data) {
	EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
	                                                    specialization));
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    candidate.specialization != specialization) {
			continue;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
		}
		return &candidate;
	}
	return nullptr;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto profile = SpirvProfile(m_graphics);
	options.profile    = &profile;
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
	                                               program.specialization, push_data);
	auto info = std::move(result.program).TakeCompiledInfo();

	// The same inputs give the same module id across runs.
	const auto function_code = program.FunctionCode();
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            info.bindings.push_data_start_dword, program.specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	const auto id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	const auto* stage = ShaderRecompiler::StageName(key.stage);
	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	auto& module = program.modules.emplace_back(ShaderModule {
	    .id             = id,
	    .module         = CompileSPV(result.spirv, m_graphics.device),
	    .info           = std::move(info),
	    .specialization = program.specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	});
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, result.spirv);
	}
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_image_heap,
	};
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts   = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	m_lookup_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, m_lookup_key.static_state);
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) {
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool source_changed = false;
	if (entry != m_program_cache.end()) {
		auto& cached = entry->second;
		if (cached.skip_dispatch) return nullptr;
		ShaderModule* module = nullptr;
		if (cached.call_source) {
			source_changed = cached.RefreshCallSource(runtime);
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data);
		} else {
			module = cached.FindModule<false>(runtime, push_data);
		}
		if (module != nullptr) return bind(*module);
	}

	// The lookahead runs with this set: a program the cache does not already hold is a miss, not
	// something to compile on the render thread. Nothing is inserted either, so a speculative
	// scan never leaves a negative entry behind.
	if (LookaheadCacheOnly()) {
		m_lookahead_shader_misses.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}

	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();

	// A graphics stage the cache does not hold is translated by a worker, and this draw is skipped
	// until a later frame takes the result. The translation only needs the stage's static state, so
	// the worker sees a copy of it; compiling the module and materializing this draw's resources
	// stay here. A stage with GPU-selected calls (compute only) re-translates the render thread's
	// linked source, so it always stays on this thread.
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		const bool inline_translation =
		    entry != m_program_cache.end() && entry->second.call_source != nullptr;
		if (m_async_shader != nullptr && !inline_translation) {
			ShaderRecompiler::IR::ResourcePlan plan;
			if (auto translated = TakeShaderTranslation(m_lookup_key, plan); translated != nullptr) {
				if (entry == m_program_cache.end()) {
					entry = m_program_cache.emplace(m_lookup_key, Program {
					    .resource_plan = std::move(plan),
					}).first;
					auto& program = entry->second;
					EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
					    program.resource_plan, runtime, program.resources, program.specialization));
				}
				return bind(CompileModule(entry->second, entry->first, options,
				                          std::move(*translated), push_data));
			}
			switch (RequestShaderTranslation(m_lookup_key, params, input_info, options)) {
				case ShaderTranslationRequest::Posted:
					if (entry == m_program_cache.end()) {
						DumpShader(params.code,
						           fmt::format("original/{}_{:016x}.bin",
						                       ShaderRecompiler::StageName(options.stage),
						                       params.hash));
					}
					return nullptr;
				case ShaderTranslationRequest::Pending: return nullptr;
				case ShaderTranslationRequest::Unavailable: break;
			}
		}
	}

	ShaderRecompiler::ShaderSource source;
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == m_program_cache.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data)) {
			return bind(*module);
		}
	}
	return bind(CompileModule(entry->second, entry->first, options, std::move(translated),
	                          push_data));
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store)
    : m_graphics(graphics), m_image_heap(image_heap),
      m_next_driver_cache_save(std::chrono::steady_clock::now() +
                               ConfiguredDriverCacheSaveInterval()),
      m_prefetch(*this) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
	WarmUp(shader_store);
	if (AsyncShaderCompileEnabled()) {
		const auto threads = AsyncShaderWorkerCount();
		m_async_shader     = std::make_unique<AsyncShaderCompile>(threads);
		LOGF("Async shader compile: %u worker threads\n", threads);
	}
	// Warm-up creations are not counted; the first [PIPE] line covers the interval after it.
	m_stats.reported_at = std::chrono::steady_clock::now();
	m_stats_thread = std::jthread([this](std::stop_token stop) { PipeStatsLoop(stop); });
}

PipelineCache::~PipelineCache() {
	// A translating worker only reads its own copy of the stage inputs, but stop it before the
	// caches it was requested for go away.
	if (m_async_shader != nullptr) {
		m_async_shader->workers.Stop();
	}
	// The [PIPE] logger reads the pipeline maps and the prefetch counters, so it stops first.
	m_stats_thread.request_stop();
	m_stats_thread.join();
	// The workers use the modules and the driver cache, so they stop before those go away.
	m_prefetch.Stop();
	Save();
	auto destroy = [this](auto& pipelines) {
		for (auto& pipeline: pipelines | std::views::values) {
			DestroyPipeline(pipeline);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::DestroyPipeline(Pipeline& pipeline) {
	m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty.store(true, std::memory_order_relaxed);
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty.store(false, std::memory_order_relaxed);
		m_next_driver_cache_save = now + ConfiguredDriverCacheSaveInterval();
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty.exchange(false, std::memory_order_relaxed)) {
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	const auto           start = std::chrono::steady_clock::now();
	size_t               size  = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	const auto megabytes = static_cast<double>(payload.size()) / 1'000'000.0;
	PipelineCacheLog("Vulkan pipeline cache: saving {:.2f} MB", megabytes);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
	    std::chrono::steady_clock::now() - start);
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB in {} ms", megabytes, elapsed.count());
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	GetGraphicsPrograms(command.GetRegisters(), command.GetUserConfig(), command.GetShaders(),
	                    state);
}

void PipelineCache::GetGraphicsPrograms(const HW::Context&    context,
                                        const HW::UserConfig& user_config,
                                        const HW::Shader& shaders, DrawRenderState& state) {
	// Apply the translations the workers finished; the draw below may be waiting for one.
	PumpAsync();
	const auto& sh                  = context.GetShaderRegisters();
	const auto& vertex_regs         = shaders.GetVs();
	const auto& pixel_regs          = shaders.GetPs();
	auto&       vertex_info         = state.vertex_info;
	auto&       pixel_info          = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	// GetProgram returns null for a stage a worker is still translating, and for a stage the
	// cache-only lookahead does not hold. The former skips the draw after trying every stage, so
	// their translations run in parallel; the latter returns right away, as before.
	bool ready = true;
	if (pixel_active) {
		const auto* pixel_module = GetProgram(pixel_params, pixel_info, push_data);
		// The lookahead skips the event when a stage is not cached; the real path never gets null.
		if (pixel_module == nullptr) {
			if (m_async_shader == nullptr || LookaheadCacheOnly()) {
				return;
			}
			ready = false;
		} else {
			for (const auto& output: pixel_module->info.info.outputs) {
				if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
				    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
					state.mrt_mask |= 1u << output.location;
				}
			}
			state.mrt_mask &= color_output_mask;
		}
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (GetProgram(vertex_params[i], vertex_info[i], push_data) == nullptr) {
			if (m_async_shader == nullptr || LookaheadCacheOnly()) {
				return;
			}
			ready = false;
		}
	}
	if (!ready) {
		// PrepareDrawRenderState skips a draw without a vertex module. A stage behind the missing
		// one must not leave the draw with a partial stage list, which would build a pipeline
		// with the wrong stages.
		vertex_info[0].stage = {};
		NoteDrawSkippedForShaders();
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

namespace {

enum class LookaheadTargetStatus { Absent, Present, Unsupported };

// The register-derived part of RenderExecutor::ResolveRenderColorTarget that the pipeline key
// depends on. Image and resolve-cache state stays out of the lookahead.
LookaheadTargetStatus LookaheadColorTarget(const GraphicContext& graphics, const HW::Context& ctx,
                                           uint32_t slot, RenderColorInfo& target) {
	const auto& rt   = ctx.GetRenderTarget(slot);
	auto        mask = render_target_mask_slot(ctx.GetRenderTargetMask(), slot);

	target             = {};
	target.target_slot = slot;
	if (rt.base.addr == 0 || mask == 0) {
		return LookaheadTargetStatus::Absent;
	}
	const auto samples          = render_sample_count(rt.attrib.num_fragments);
	const bool approximate_eqaa = rt.attrib.num_samples == 2 && rt.attrib.num_fragments == 1;
	if (samples == 0 || (rt.attrib.num_samples != rt.attrib.num_fragments && !approximate_eqaa)) {
		return LookaheadTargetStatus::Unsupported;
	}
	const uint32_t levels = rt.attrib2.num_mip_levels + 1u;
	const bool     volume = rt.attrib3.dimension == 2u;
	const bool     is_1d  = rt.attrib3.dimension == 0u;
	if (rt.attrib3.dimension > 2u || (is_1d && rt.attrib2.height != 0) ||
	    (!volume && rt.attrib3.depth != 0) || (is_1d && samples != 1) || (volume && samples != 1)) {
		return LookaheadTargetStatus::Unsupported;
	}
	const uint32_t depth = volume ? rt.attrib3.depth + 1u : 1u;
	const uint32_t last_layer =
	    volume ? std::min(rt.view.last_array_slice_index,
	                      std::max(depth >> rt.view.current_mip_level, 1u) - 1u)
	           : rt.view.last_array_slice_index;
	if (rt.view.base_array_slice_index > last_layer || rt.view.current_mip_level >= levels) {
		return LookaheadTargetStatus::Unsupported;
	}
	const auto target_format = TextureGetRenderTargetFormat(
	    graphics, rt.info.format, rt.info.channel_type, rt.info.channel_order);
	if (target_format.bytes_per_element == 0) {
		return LookaheadTargetStatus::Unsupported;
	}
	target.desc.info.pixel_format = target_format.format;
	target.desc.info.guest_format = target_format.guest_format;
	target.desc.info.samples      = samples;
	target.desc.view_info.format  = target_format.format;
	target.export_mapping         = target_format.export_mapping;
	return LookaheadTargetStatus::Present;
}

// The register-derived part of RenderExecutor::ResolveRenderDepthTarget that the pipeline key
// depends on: activity, host format and samples.
LookaheadTargetStatus LookaheadDepthTarget(const GraphicContext& graphics, const HW::Context& ctx,
                                           RenderDepthInfo& target) {
	target         = {};
	const auto& z  = ctx.GetDepthRenderTarget();
	const auto& rc = ctx.GetRenderControl();
	const auto& dc = ctx.GetDepthControl();

	const bool has_depth   = z.z_info.format != Prospero::DepthFormat::kInvalid;
	const bool has_stencil = z.stencil_info.format != Prospero::StencilFormat::kInvalid;
	const bool depth_active =
	    has_depth &&
	    (dc.z_enable || dc.depth_bounds_enable || rc.depth_clear_enable || rc.copy_depth_to_color ||
	     (rc.depth_compress_disable && z.z_info.htile_acceleration));
	const bool stencil_active =
	    has_stencil && (dc.stencil_enable || rc.stencil_clear_enable || rc.copy_stencil_to_color);
	if (!depth_active && !stencil_active) {
		return LookaheadTargetStatus::Absent;
	}
	if (rc.copy_stencil_to_color || dc.zfunc > static_cast<uint8_t>(vk::CompareOp::eAlways) ||
	    (has_depth && !z.depth_view.depth_write_disable &&
	     z.z_write_base_addr != z.z_read_base_addr) ||
	    (has_stencil && !z.depth_view.stencil_write_disable &&
	     z.stencil_write_base_addr != z.stencil_read_base_addr)) {
		return LookaheadTargetStatus::Unsupported;
	}
	if (rc.copy_depth_to_color &&
	    (z.z_info.num_samples != 0 || rc.copy_sample != 0 ||
	     z.z_info.format != Prospero::DepthFormat::kZ32F || dc.z_enable || dc.z_write_enable ||
	     dc.depth_bounds_enable || dc.stencil_enable || rc.depth_clear_enable ||
	     rc.stencil_clear_enable)) {
		return LookaheadTargetStatus::Unsupported;
	}
	if (!z.z_info.HasValidTextureCompatibility() ||
	    !z.stencil_info.HasValidTextureCompatibility()) {
		return LookaheadTargetStatus::Unsupported;
	}
	if (z.z_info.max_mip_level != 0 || z.shading_rate_encoding > 1 ||
	    (z.shading_rate_encoding != 0 && !z.z_info.htile_acceleration) ||
	    (has_depth && (z.z_read_base_addr == 0 || (z.z_read_base_addr & 0xffffu) != 0)) ||
	    (has_stencil &&
	     (z.stencil_info.format != Prospero::StencilFormat::k8UInt ||
	      z.stencil_read_base_addr == 0 || (z.stencil_read_base_addr & 0xffffu) != 0)) ||
	    (z.z_info.htile_acceleration &&
	     (z.htile_data_base_addr == 0 || (z.htile_data_base_addr & 0x7fffu) != 0)) ||
	    !z.size.valid) {
		return LookaheadTargetStatus::Unsupported;
	}
	const auto samples = render_sample_count(z.z_info.num_samples);
	if (samples == 0) {
		return LookaheadTargetStatus::Unsupported;
	}
	const auto* policy = FindDepthFormatPolicy(z.z_info.format);
	if (policy == nullptr) {
		return LookaheadTargetStatus::Unsupported;
	}
	const auto format = ResolveHostDepthAttachmentFormat(graphics, *policy, has_stencil, samples);
	if (format == vk::Format::eUndefined) {
		return LookaheadTargetStatus::Unsupported;
	}
	target.desc.info.samples     = samples;
	target.desc.view_info.format = format;
	target.desc.view_info.aspect = ImageAspectMask(format);
	return LookaheadTargetStatus::Present;
}

} // namespace

std::optional<GraphicsPipelineKey> PipelineCache::LookaheadGraphicsPipeline(
    const HW::Context& context, const HW::UserConfig& user_config, const HW::Shader& shaders,
    uint32_t count, uint32_t instance_count, bool indirect,
    const ShaderIndirectOffsets& indirect_offsets, const char** skip_reason) {
	const auto skip = [skip_reason](const char* reason) -> std::optional<GraphicsPipelineKey> {
		if (skip_reason != nullptr) {
			*skip_reason = reason;
		}
		return std::nullopt;
	};

	// RenderExecutor::DrawIndex/DrawAuto skip these draws before preparing state.
	if (!indirect && (count == 0 || instance_count == 0)) {
		return skip("zero-sized draw");
	}

	// ConsumeMetadataColorOperation, DepthStencilCopy and ResolveColorTargets consume the draw
	// instead of preparing pipeline state.
	const auto color_mode = context.GetColorControl().mode;
	switch (color_mode) {
		case 0: {
			const auto& z          = context.GetDepthRenderTarget();
			const auto& override   = context.GetDepthRenderOverride();
			const bool  depth_copy = override.force_z_dirty && override.force_z_valid &&
			                         z.z_info.format != Prospero::DepthFormat::kInvalid &&
			                         z.z_read_base_addr != 0 && z.z_write_base_addr != 0 &&
			                         z.z_read_base_addr != z.z_write_base_addr;
			const bool  stencil_copy =
			    override.force_stencil_dirty && override.force_stencil_valid &&
			    z.stencil_info.format != Prospero::StencilFormat::kInvalid &&
			    z.stencil_read_base_addr != 0 && z.stencil_write_base_addr != 0 &&
			    z.stencil_read_base_addr != z.stencil_write_base_addr;
			if (depth_copy || stencil_copy) {
				return skip("depth/stencil copy draw");
			}
			break;
		}
		case 2:
		case 5:
		case 6: return skip("metadata color operation");
		case 3:
			if (context.GetRenderTarget(0).base.addr != 0 &&
			    context.GetRenderTarget(1).base.addr != 0) {
				return skip("color resolve draw");
			}
			break;
		default: break;
	}
	if (shaders.GetVs().es_regs.data_addr == 0) {
		return skip("no vertex shader");
	}
	vk::PrimitiveTopology topology {};
	if (!GetDrawTopology(user_config, topology)) {
		return skip("unsupported primitive type");
	}
	const auto restart_control = user_config.GetPrimitiveResetControl();
	if ((restart_control & ~0x3u) != 0) {
		return skip("unsupported primitive reset control");
	}
	switch (user_config.GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
			// ResolvePrimitiveRestart may enable restart from the index buffer; the lookahead
			// does not read it, so a key derived here could differ from the draw's.
			if ((restart_control & 0x1u) != 0) {
				return skip("primitive restart index buffer");
			}
			break;
		default: break;
	}

	DrawRenderState state {};
	state.topology                 = topology;
	state.indirect_offsets         = indirect_offsets;
	state.indirect_draw            = indirect;
	state.primitive_restart_enable = false;
	GetGraphicsPrograms(context, user_config, shaders, state);
	// GetGraphicsPrograms prepares the tessellation stages for kPatch draws only. A cache-only
	// lookahead can return with a later stage missing, so the stage count comes from the draw's
	// primitive type, not from the modules it happened to produce.
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	if (state.vertex_info[0].stage.module == nullptr) {
		return skip("draw without a vertex program");
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (state.vertex_info[i].stage.module == nullptr) {
			return skip("draw without a tessellation program");
		}
	}
	if (state.ps_active && state.ps_input_info.stage.module == nullptr) {
		return skip("draw without a pixel program");
	}
	if (indirect && (!state.vertex_info[0].indirect_draw ||
	                 user_config.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy)) {
		// ResolveDrawEmit would fall back to reading the records on the CPU, which patches the
		// shader's user SGPRs; the lookahead does not model that path.
		return skip("indirect records need CPU offsets");
	}
	// GetProgram binds the image heap; without the draw's BeginDraw its specialization can be
	// stale, and the real draw would bind different heap state.
	for (const auto& vertex_stage: state.VertexStages()) {
		if (vertex_stage.stage.module->info.info.uses_image_heap) {
			return skip("image heap specialization");
		}
	}
	if (state.ps_active && state.ps_input_info.stage.module->info.info.uses_image_heap) {
		return skip("image heap specialization");
	}
	// An empty screen scissor with no shader buffer writes rasterizes nothing.
	const auto& viewport = context.GetScreenViewport();
	if ((viewport.screen_scissor_right <= viewport.screen_scissor_left ||
	     viewport.screen_scissor_bottom <= viewport.screen_scissor_top) &&
	    std::ranges::none_of(state.VertexStages(), HasShaderBufferWrites,
	                         &ShaderVertexInputInfo::stage)) {
		return skip("empty screen scissor");
	}

	DrawTargets targets {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if ((state.mrt_mask & (1u << slot)) == 0) {
			continue;
		}
		auto&      target = targets.colors[targets.color_count];
		const auto status = LookaheadColorTarget(m_graphics, context, slot, target);
		if (status == LookaheadTargetStatus::Unsupported) {
			return skip("unsupported color target");
		}
		if (status == LookaheadTargetStatus::Present) {
			targets.color_count++;
		}
	}
	auto depth_status = LookaheadDepthTarget(m_graphics, context, targets.depth);
	if (depth_status == LookaheadTargetStatus::Unsupported) {
		return skip("unsupported depth target");
	}
	bool has_depth = depth_status == LookaheadTargetStatus::Present;

	// Attachments whose sample count differs from the pass are dropped.
	if (targets.color_count != 0) {
		const auto pass_samples =
		    has_depth ? targets.depth.desc.info.samples : targets.colors[0].desc.info.samples;
		const bool mismatch = std::ranges::any_of(
		    std::span {targets.colors, targets.color_count},
		    [&](const RenderColorInfo& color) { return color.desc.info.samples != pass_samples; });
		if (mismatch) {
			const auto raster = render_sample_count(context.GetAaConfig().msaa_num_samples);
			uint32_t   kept   = 0;
			for (uint32_t i = 0; i < targets.color_count; i++) {
				if (targets.colors[i].desc.info.samples == raster) {
					targets.colors[kept++] = targets.colors[i];
				}
			}
			targets.color_count = kept;
			if (has_depth && targets.depth.desc.info.samples != raster) {
				targets.depth = {};
				has_depth     = false;
			}
		}
	}
	if (targets.color_count == 0 && !has_depth && !state.ps_active) {
		return skip("no render targets");
	}

	// The key builder asserts these; a lookahead must skip instead of aborting the GPU.
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < targets.color_count; i++) {
		if (attachment_samples == 0) {
			attachment_samples = targets.colors[i].desc.info.samples;
		} else if (attachment_samples != targets.colors[i].desc.info.samples) {
			return skip("mixed color sample counts");
		}
	}
	if (has_depth) {
		if (attachment_samples == 0) {
			attachment_samples = targets.depth.desc.info.samples;
		} else if (attachment_samples != targets.depth.desc.info.samples) {
			return skip("mixed color/depth sample counts");
		}
	}
	if (attachment_samples == 0) {
		attachment_samples     = render_sample_count(context.GetAaConfig().msaa_num_samples);
		const auto sample_flag = vulkan_sample_count(attachment_samples);
		if (attachment_samples == 0 || sample_flag == vk::SampleCountFlagBits {}) {
			return skip("unsupported attachment sample count");
		}
		if (!static_cast<bool>(m_graphics.GetPhysicalDeviceProperties()
		                           .limits.framebufferNoAttachmentsSampleCounts &
		                       sample_flag)) {
			return skip("unsupported attachment sample count");
		}
	}

	const auto key = BuildGraphicsPipelineKey(m_graphics, context, user_config, state, targets);
	// The job copies the stage modules and compiles outside the render mutex.
	if (PipelinePrefetchCompileEnabled()) {
		m_prefetch.EnqueueGraphics(key, state);
	}
	return key;
}

std::optional<uint64_t>
PipelineCache::LookaheadComputePipelineId(const HW::ComputeShaderInfo& regs, bool async_compute,
                                          uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                          bool use_thread_dimensions, const char** skip_reason) {
	const auto skip = [skip_reason](const char* reason) -> std::optional<uint64_t> {
		if (skip_reason != nullptr) {
			*skip_reason = reason;
		}
		return std::nullopt;
	};
	if (group_x == 0 || group_y == 0 || group_z == 0) {
		return skip("zero-sized dispatch");
	}
	if (regs.cs_regs.data_addr == 0) {
		return skip("no compute shader");
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute              = async_compute;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = group_x;
	input_info.workgroup_counts[1]        = group_y;
	input_info.workgroup_counts[2]        = group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {regs.cs_regs.num_thread_x, regs.cs_regs.num_thread_y,
		                                regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; axis++) {
			const auto size                   = std::max(group_sizes[axis], 1u);
			const auto threads                = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	if (GetComputeProgram(regs, input_info) == nullptr) {
		return skip("unsupported compute program");
	}
	// GetProgram binds the image heap; without the dispatch's BeginDraw its specialization can
	// be stale, and the real dispatch would bind different heap state.
	const auto* module = input_info.stage.module;
	if (module->info.info.uses_image_heap) {
		return skip("image heap specialization");
	}
	// The job copies the module and compiles outside the render mutex.
	if (PipelinePrefetchCompileEnabled()) {
		m_prefetch.EnqueueCompute(*module);
	}
	return module->id;
}

GraphicsPipelineKey BuildGraphicsPipelineKey(const GraphicContext& graphics, const HW::Context& ctx,
                                             const HW::UserConfig&  user_config,
                                             const DrawRenderState& state,
                                             const DrawTargets&     targets) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	const bool                         ps_active     = state.ps_active;
	const bool                         tessellation  = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth = depth.desc.view_info.format != vk::Format::eUndefined;
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list                   = Prospero::IsRectList(user_config.GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	return key;
}

PipelineCache::Pipeline* PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);
	AddPipeCounter(PipeCounter::GraphicsCalls);

	const bool                         ps_active = state.ps_active;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	for (uint32_t i = 0; i < targets.color_count; i++) {
		EXIT_IF(!targets.colors[i].image_id);
	}
	EXIT_IF(targets.depth.desc.view_info.format != vk::Format::eUndefined &&
	        !targets.depth.image_id);

	const auto key = BuildGraphicsPipelineKey(m_graphics, command.GetRegisters(),
	                                          command.GetUserConfig(), state, targets);

	// KYTY_ASYNC_PIPELINE: the worker publishes under m_pipeline_mutex, so a key that is only
	// being created is absent from the map instead of holding a placeholder.
	if (AsyncPipelineEnabled() && m_driver_cache != nullptr) {
		const auto lookup = [this, &key]() -> Pipeline* {
			std::scoped_lock lock(m_pipeline_mutex);
			const auto       found = m_graphics_pipelines.find(key);
			return found == m_graphics_pipelines.end() ? nullptr : &found->second;
		};
		if (auto* cached = lookup(); cached != nullptr) {
			AddPipeCounter(PipeCounter::GraphicsHits);
			return cached;
		}
		const auto status = m_prefetch.EnqueueGraphicsImmediate(key, state);
		if (status == PrefetchQueue::RequestStatus::Queued) {
			// One insert per unique miss, like the placeholder of the inline path.
			AddPipeCounter(PipeCounter::GraphicsInserts);
		}
		const auto wait = AsyncPipelineWait();
		if (status != PrefetchQueue::RequestStatus::Unavailable &&
		    wait > std::chrono::milliseconds::zero()) {
			m_prefetch.WaitGraphics(GraphicsPipelineKeyHash {}(key), wait);
		}
		if (auto* cached = lookup(); cached != nullptr) {
			AddPipeCounter(PipeCounter::GraphicsHits);
			return cached;
		}
		return nullptr;
	}
	if (AsyncPipelineEnabled()) {
		static std::atomic_bool warned = false;
		if (!warned.exchange(true, std::memory_order_relaxed)) {
			PipelineCacheLog("PSO async: no Vulkan pipeline cache; creating pipelines on the "
			                 "render thread");
		}
	}

	// Short lock: the prefetch queue publishes under the same mutex, and compilation stays out.
	Pipeline* slot = nullptr;
	{
		std::scoped_lock lock(m_pipeline_mutex);
		auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
		if (!inserted) {
			AddPipeCounter(PipeCounter::GraphicsHits);
			return &iter->second;
		}
		AddPipeCounter(PipeCounter::GraphicsInserts);
		slot = &iter->second;
	}
	auto& pipeline = *slot;

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		const DrawStats::ScopedTimer create_timer(DrawStats::Phase::Create);
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	}
	AddPipeCounter(PipeCounter::GraphicsCreates);
	RecordGraphicsCreation(key, false);
	StorePipeline(key);
	CheckpointDriverCache();

	return &pipeline;
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);
	AddPipeCounter(PipeCounter::ComputeCalls);

	const auto& module = *input_info.stage.module;

	// Short lock: the prefetch queue publishes under the same mutex, and compilation stays out.
	Pipeline* slot = nullptr;
	{
		std::scoped_lock lock(m_pipeline_mutex);
		auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
		if (!inserted) {
			AddPipeCounter(PipeCounter::ComputeHits);
			return iter->second;
		}
		AddPipeCounter(PipeCounter::ComputeInserts);
		slot = &iter->second;
	}
	auto& pipeline = *slot;

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache);
	}
	AddPipeCounter(PipeCounter::ComputeCreates);
	RecordComputeCreation(module.id, false);
	CheckpointDriverCache();

	return pipeline;
}

void PipelineCache::RecordGraphicsCreation(const GraphicsPipelineKey& key, bool prefetch) {
	const auto hash           = GraphicsPipelineKeyHash {}(key);
	uint32_t   count          = 0;
	bool       first_prefetch = false;
	bool       log            = false;
	{
		std::scoped_lock lock(m_stats.mutex);
		auto&            creation = m_stats.graphics_creations[hash];
		if (creation.count == 0) {
			creation.stage_ids      = key.stage_ids;
			creation.first_prefetch = prefetch;
		}
		count          = ++creation.count;
		first_prefetch = creation.first_prefetch;
		if (count > 1) {
			AddPipeCounter(PipeCounter::GraphicsDuplicates);
			if (m_stats.duplicate_logs < MaxDuplicateLogs) {
				m_stats.duplicate_logs++;
				log = true;
			}
		}
	}
	if (log) {
		// A key created by both the render path and a prefetch worker is the case this names.
		PipelineCacheLog("[PIPE] duplicate graphics creation 0x{:016x} count={} this={} first={} "
		                 "stages={} rendering={} static={}",
		                 hash, count, prefetch ? "prefetch" : "render",
		                 first_prefetch ? "prefetch" : "render", StageSummary(key.stage_ids),
		                 RenderingSummary(key.rendering), StaticParamsSummary(key.static_params));
	}
}

void PipelineCache::RecordComputeCreation(uint64_t module_id, bool prefetch) {
	uint32_t count = 0;
	bool     log   = false;
	{
		std::scoped_lock lock(m_stats.mutex);
		count = ++m_stats.compute_creations[module_id];
		if (count > 1) {
			AddPipeCounter(PipeCounter::ComputeDuplicates);
			if (m_stats.duplicate_logs < MaxDuplicateLogs) {
				m_stats.duplicate_logs++;
				log = true;
			}
		}
	}
	if (log) {
		PipelineCacheLog("[PIPE] duplicate compute creation module=0x{:016x} count={} this={}",
		                 module_id, count, prefetch ? "prefetch" : "render");
	}
}

void PipelineCache::LogPipeStats() {
	const auto now = std::chrono::steady_clock::now();
	const auto dt  = std::chrono::duration<double>(now - m_stats.reported_at).count();
	m_stats.reported_at = now;
	if (dt <= 0.0) {
		return;
	}
	const auto take = [this](PipeCounter counter) {
		const auto index        = static_cast<size_t>(counter);
		const auto value        = m_stats.counters[index].load(std::memory_order_relaxed);
		const auto delta        = value - m_stats.reported[index];
		m_stats.reported[index] = value;
		return delta;
	};
	const auto delta = [](uint64_t value, uint64_t& previous) {
		const auto result = value - previous;
		previous          = value;
		return result;
	};
	const auto rate = [dt](uint64_t count) { return static_cast<double>(count) / dt; };

	const auto gfx_calls   = take(PipeCounter::GraphicsCalls);
	const auto gfx_hits    = take(PipeCounter::GraphicsHits);
	const auto gfx_inserts = take(PipeCounter::GraphicsInserts);
	const auto gfx_creates = take(PipeCounter::GraphicsCreates);
	const auto cs_calls    = take(PipeCounter::ComputeCalls);
	const auto cs_hits     = take(PipeCounter::ComputeHits);
	const auto cs_inserts  = take(PipeCounter::ComputeInserts);
	const auto cs_creates  = take(PipeCounter::ComputeCreates);

	size_t graphics_size = 0;
	size_t compute_size  = 0;
	{
		std::scoped_lock lock(m_pipeline_mutex);
		graphics_size = m_graphics_pipelines.size();
		compute_size  = m_compute_pipelines.size();
	}

	const auto prefetch              = GetPrefetchCounters();
	const auto prefetch_enqueued     = delta(prefetch.enqueued, m_stats.prefetch_enqueued);
	const auto prefetch_deduped      = delta(prefetch.deduped, m_stats.prefetch_deduped);
	const auto prefetch_compiled_gfx = delta(prefetch.compiled_gfx, m_stats.prefetch_compiled_gfx);
	const auto prefetch_compiled_cs  = delta(prefetch.compiled_cs, m_stats.prefetch_compiled_cs);
	const auto prefetch_failed       = delta(prefetch.failed, m_stats.prefetch_failed);
	const auto immediate_enqueued    = delta(prefetch.immediate_enqueued, m_stats.immediate_enqueued);
	const auto immediate_deduped     = delta(prefetch.immediate_deduped, m_stats.immediate_deduped);
	const auto immediate_dropped     = delta(prefetch.immediate_dropped, m_stats.immediate_dropped);

	// The most created keys so far, with the stages that tell variants of one draw apart.
	struct TopCreation {
		uint64_t                hash      = 0;
		uint32_t                count     = 0;
		std::array<uint64_t, 4> stage_ids {};
	};
	std::array<TopCreation, 3> top {};
	size_t                     top_size       = 0;
	uint32_t                   duplicate_keys = 0;
	{
		std::scoped_lock lock(m_stats.mutex);
		for (const auto& [hash, creation]: m_stats.graphics_creations) {
			if (creation.count > 1) {
				duplicate_keys++;
			}
			size_t position = 0;
			while (position < top_size && top[position].count >= creation.count) {
				position++;
			}
			if (position >= top.size()) {
				continue;
			}
			const auto last = std::min(top_size, top.size() - 1);
			for (size_t i = last; i > position; i--) {
				top[i] = top[i - 1];
			}
			top[position] = {hash, creation.count, creation.stage_ids};
			top_size      = std::min(top_size + 1, top.size());
		}
	}
	std::string top_text;
	for (size_t i = 0; i < top_size; i++) {
		top_text += fmt::format("{}0x{:016x}x{}[{}]", i == 0 ? "" : " ", top[i].hash, top[i].count,
		                        StageSummary(top[i].stage_ids));
	}
	if (top_text.empty()) {
		top_text = "none";
	}

	const auto duplicate_graphics =
	    m_stats.counters[static_cast<size_t>(PipeCounter::GraphicsDuplicates)].load(
	        std::memory_order_relaxed);
	const auto duplicate_compute =
	    m_stats.counters[static_cast<size_t>(PipeCounter::ComputeDuplicates)].load(
	        std::memory_order_relaxed);

	const auto line = fmt::format(
	    "[PIPE] dt={:.2f}s gfx calls={} ({:.1f}/s) hits={} ({:.1f}/s) inserts={} ({:.1f}/s) "
	    "creates={} ({:.1f}/s) cs calls={} ({:.1f}/s) hits={} ({:.1f}/s) inserts={} "
	    "({:.1f}/s) creates={} ({:.1f}/s) | dup_total gfx={} keys={} cs={} | map gfx={} cs={} | "
	    "prefetch queue={} enq={} dedup={} compiled_gfx={} compiled_cs={} failed={} | async "
	    "enq={} dedup={} drop={} | top3_total {}",
	    dt, gfx_calls, rate(gfx_calls), gfx_hits, rate(gfx_hits), gfx_inserts, rate(gfx_inserts),
	    gfx_creates, rate(gfx_creates), cs_calls, rate(cs_calls), cs_hits, rate(cs_hits),
	    cs_inserts, rate(cs_inserts), cs_creates, rate(cs_creates), duplicate_graphics,
	    duplicate_keys, duplicate_compute, graphics_size, compute_size, prefetch.queue,
	    prefetch_enqueued, prefetch_deduped, prefetch_compiled_gfx, prefetch_compiled_cs,
	    prefetch_failed, immediate_enqueued, immediate_deduped, immediate_dropped, top_text);
	LOGF("%s\n", line.c_str());
}

void PipelineCache::PipeStatsLoop(std::stop_token stop) {
	std::mutex                  mutex;
	std::condition_variable_any ready;
	std::unique_lock            lock(mutex);
	while (!stop.stop_requested()) {
		// The predicate never turns true: the wait returns on the interval or on stop.
		ready.wait_for(lock, stop, PipeStatusInterval, [] { return false; });
		if (stop.stop_requested()) {
			break;
		}
		lock.unlock();
		LogPipeStats();
		lock.lock();
	}
}

size_t PipelineCache::PrefetchQueue::WorkerLimit() {
	static const size_t resolved = [] {
		size_t      limit = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, MaxWorkers);
		const char* value = std::getenv("KYTY_PREFETCH_WORKERS");
		if (value != nullptr && value[0] != '\0') {
			char*      end     = nullptr;
			const auto workers = std::strtoul(value, &end, 10);
			if (end != value && *end == '\0' && workers != 0) {
				limit = std::min<size_t>(workers, MaxWorkers);
			}
		}
		PipelineCacheLog("PSO prefetch: worker limit {} (KYTY_PREFETCH_WORKERS={})", limit,
		                 value != nullptr && value[0] != '\0' ? value : "default");
		if (PerWorkerPipelineCacheEnabled()) {
			PipelineCacheLog("PSO workers: per-worker pipeline cache enabled ({})", limit);
		}
		return limit;
	}();
	return resolved;
}

void PipelineCache::PrefetchQueue::StartWorkerLocked() {
	m_workers.push_back(std::make_unique<Worker>());
	auto* worker   = m_workers.back().get();
	worker->thread = std::thread([this, worker] { WorkerLoop(*worker); });
}

bool PipelineCache::PrefetchQueue::QueueLocked(
    Job&& job, bool immediate, std::vector<std::unique_ptr<Worker>>& retired) {
	if (QueuedLocked() >= MaxJobs) {
		return false;
	}
	if (immediate) {
		m_immediate_jobs.push_back(std::move(job));
	} else {
		m_jobs.push_back(std::move(job));
	}
	m_queue_peak = std::max<uint64_t>(m_queue_peak, QueuedLocked());
	// Workers that already timed out are joined outside the lock.
	for (auto iter = m_workers.begin(); iter != m_workers.end();) {
		if (!(*iter)->finished) {
			++iter;
			continue;
		}
		retired.push_back(std::move(*iter));
		iter = m_workers.erase(iter);
	}
	// More queued jobs than workers: start one per extra job, up to the host limit.
	const auto limit = WorkerLimit();
	while (QueuedLocked() > m_workers.size() && m_workers.size() < limit) {
		StartWorkerLocked();
	}
	m_workers_peak = std::max<uint64_t>(m_workers_peak, m_workers.size());
	return true;
}

void PipelineCache::PrefetchQueue::EnqueueCompute(const ShaderModule& module) {
	m_attempts.fetch_add(1, std::memory_order_relaxed);
	// A build without a driver cache cannot create pipelines.
	if (m_cache.m_driver_cache == nullptr) {
		return;
	}
	{
		std::scoped_lock lock(m_cache.m_pipeline_mutex);
		if (m_cache.m_compute_pipelines.contains(module.id)) {
			m_deduped.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	std::vector<std::unique_ptr<Worker>> retired;
	bool                                 dropped = false;
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopping) {
			return;
		}
		if (!m_requested_compute.insert(module.id).second) {
			m_deduped.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		if (QueueLocked(Job {ComputeJob {.module = module}}, false, retired)) {
			m_enqueued.fetch_add(1, std::memory_order_relaxed);
		} else {
			// A later lookahead may still find room once the workers drain the queue.
			m_requested_compute.erase(module.id);
			m_dropped.fetch_add(1, std::memory_order_relaxed);
			dropped       = !m_full_logged;
			m_full_logged = true;
		}
	}
	for (auto& worker: retired) {
		if (worker->thread.joinable()) {
			worker->thread.join();
		}
	}
	if (dropped) {
		PipelineCacheLog(
		    "PSO prefetch: compile queue is full ({} jobs); dropping compute pipeline 0x{:016x}",
		    MaxJobs, module.id);
	} else {
		m_ready.notify_all();
	}
	LogStatus();
}

void PipelineCache::PrefetchQueue::EnqueueGraphics(const GraphicsPipelineKey& key,
                                                   const DrawRenderState&      state) {
	(void)EnqueueGraphicsJob(key, state, false);
	LogStatus();
}

PipelineCache::PrefetchQueue::RequestStatus
PipelineCache::PrefetchQueue::EnqueueGraphicsImmediate(const GraphicsPipelineKey& key,
                                                       const DrawRenderState&      state) {
	const auto status = EnqueueGraphicsJob(key, state, true);
	LogStatus();
	return status;
}

PipelineCache::PrefetchQueue::RequestStatus
PipelineCache::PrefetchQueue::EnqueueGraphicsJob(const GraphicsPipelineKey& key,
                                                 const DrawRenderState&      state,
                                                 bool                        immediate) {
	if (!immediate) {
		m_attempts.fetch_add(1, std::memory_order_relaxed);
	}
	const auto counted = [immediate](std::atomic<uint64_t>& lookahead,
	                                 std::atomic<uint64_t>& async) {
		(immediate ? async : lookahead).fetch_add(1, std::memory_order_relaxed);
	};
	// A build without a driver cache cannot create pipelines.
	if (m_cache.m_driver_cache == nullptr) {
		return RequestStatus::Unavailable;
	}
	{
		std::scoped_lock lock(m_cache.m_pipeline_mutex);
		if (m_cache.m_graphics_pipelines.contains(key)) {
			counted(m_deduped, m_immediate_deduped);
			return RequestStatus::Pending;
		}
	}
	const auto hash = GraphicsPipelineKeyHash {}(key);
	// Repeated requests of the same draw must not copy the stages again.
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopping) {
			return RequestStatus::Unavailable;
		}
		if (m_requested_graphics.contains(hash)) {
			// A lookahead may have queued this key speculatively; the draw is now waiting for
			// it, so the job moves ahead of the rest of the speculative queue.
			if (immediate) {
				PromoteImmediateLocked(hash);
			}
			counted(m_deduped, m_immediate_deduped);
			return RequestStatus::Pending;
		}
	}
	// The render path and the lookahead only queue draws whose stages are all present.
	GraphicsJob job;
	job.key                  = key;
	job.hash                 = hash;
	const auto vertex_stages = state.VertexStages();
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		job.stages[i]  = *vertex_stages[i].stage.module;
		job.present[i] = true;
	}
	if (state.ps_active) {
		job.stages[3]  = *state.ps_input_info.stage.module;
		job.present[3] = true;
	}
	std::vector<std::unique_ptr<Worker>> retired;
	bool                                 dropped = false;
	bool                                 queued  = false;
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopping) {
			return RequestStatus::Unavailable;
		}
		if (!m_requested_graphics.insert(hash).second) {
			if (immediate) {
				PromoteImmediateLocked(hash);
			}
			counted(m_deduped, m_immediate_deduped);
			return RequestStatus::Pending;
		}
		if (immediate && AsyncPipelineWait() > std::chrono::milliseconds::zero()) {
			auto waiter    = std::make_shared<Waiter>();
			waiter->future = waiter->promise.get_future().share();
			m_waiters.emplace(hash, std::move(waiter));
		}
		if (QueueLocked(Job {std::move(job)}, immediate, retired)) {
			queued = true;
			counted(m_enqueued, m_immediate_enqueued);
		} else {
			m_requested_graphics.erase(hash);
			m_waiters.erase(hash);
			counted(m_dropped, m_immediate_dropped);
			dropped       = !m_full_logged;
			m_full_logged = true;
		}
	}
	for (auto& worker: retired) {
		if (worker->thread.joinable()) {
			worker->thread.join();
		}
	}
	if (dropped) {
		PipelineCacheLog(
		    "PSO prefetch: compile queue is full ({} jobs); dropping {} pipeline 0x{:016x}",
		    MaxJobs, immediate ? "async" : "graphics", hash);
	} else if (queued) {
		m_ready.notify_all();
	}
	return queued ? RequestStatus::Queued : RequestStatus::Unavailable;
}

void PipelineCache::PrefetchQueue::PromoteImmediateLocked(std::size_t hash) {
	for (auto iter = m_jobs.begin(); iter != m_jobs.end(); ++iter) {
		const auto* graphics = std::get_if<GraphicsJob>(&*iter);
		if (graphics == nullptr || graphics->hash != hash) {
			continue;
		}
		m_immediate_jobs.push_front(std::move(*iter));
		m_jobs.erase(iter);
		return;
	}
}

void PipelineCache::PrefetchQueue::CompleteGraphics(std::size_t hash) {
	std::shared_ptr<Waiter> waiter;
	{
		std::scoped_lock lock(m_mutex);
		const auto      found = m_waiters.find(hash);
		if (found == m_waiters.end()) {
			return;
		}
		waiter = std::move(found->second);
		m_waiters.erase(found);
	}
	waiter->promise.set_value();
}

void PipelineCache::PrefetchQueue::WaitGraphics(std::size_t hash,
                                                std::chrono::milliseconds timeout) {
	std::shared_future<void> future;
	{
		std::scoped_lock lock(m_mutex);
		const auto      found = m_waiters.find(hash);
		if (found == m_waiters.end()) {
			return;
		}
		future = found->second->future;
	}
	future.wait_for(timeout);
}

void PipelineCache::PrefetchQueue::WorkerLoop(Worker& worker) {
	if (PerWorkerPipelineCacheEnabled()) {
		worker.cache = CreateWorkerPipelineCache(m_cache.m_graphics.device);
	}
	// Private to this thread; the shared driver cache backs the default path and a failed create.
	const auto cache = worker.cache != nullptr ? worker.cache : m_cache.m_driver_cache;
	for (;;) {
		Job job;
		{
			std::unique_lock lock(m_mutex);
			// The timeout is only observed under the lock, so a job that arrives meanwhile is
			// either taken by this worker or reaped by the enqueue that starts another.
			if (!m_ready.wait_for(lock, IdleTimeout, [this] {
				    return m_stopping || !m_immediate_jobs.empty() || !m_jobs.empty();
			    }) ||
			    m_stopping || (m_immediate_jobs.empty() && m_jobs.empty())) {
				worker.finished = true;
				break;
			}
			if (!m_immediate_jobs.empty()) {
				// A draw is waiting for this one; it goes before every speculative job.
				job = std::move(m_immediate_jobs.front());
				m_immediate_jobs.pop_front();
			} else {
				job = std::move(m_jobs.front());
				m_jobs.pop_front();
			}
		}
		std::visit([this, cache](const auto& queued) { Compile(queued, cache); }, job);
	}
	// After the loop, so no job of this worker can still use it.
	if (worker.cache != nullptr) {
		m_cache.m_graphics.device.destroyPipelineCache(worker.cache, nullptr);
		worker.cache = nullptr;
	}
}

void PipelineCache::PrefetchQueue::Compile(const ComputeJob& job, vk::PipelineCache cache) {
	if (cache == nullptr) {
		return;
	}
	Pipeline pipeline;
	// Speculative compiles report a driver failure instead of aborting the emulator.
	if (!CreatePipelineInternal(m_cache.m_graphics, pipeline, job.module, cache, true)) {
		m_cache.DestroyPipeline(pipeline);
		if (m_failed.fetch_add(1, std::memory_order_relaxed) < MaxPrefetchLogs) {
			PipelineCacheLog("PSO prefetch: compute pipeline 0x{:016x} failed", job.module.id);
		}
		LogStatus();
		return;
	}
	if (m_compiled_cs.fetch_add(1, std::memory_order_relaxed) < MaxPrefetchLogs) {
		PipelineCacheLog("PSO prefetch: compute pipeline 0x{:016x} compiled", job.module.id);
	}
	m_cache.AddPipeCounter(PipeCounter::ComputeCreates);
	m_cache.RecordComputeCreation(job.module.id, true);
	bool published = false;
	{
		std::scoped_lock lock(m_cache.m_pipeline_mutex);
		if (!m_cache.m_compute_pipelines.contains(job.module.id)) {
			m_cache.m_compute_pipelines.emplace(job.module.id, std::move(pipeline));
			published = true;
		}
	}
	if (!published) {
		// The render path created the pipeline while the job compiled.
		m_cache.DestroyPipeline(pipeline);
	}
	LogStatus();
}

void PipelineCache::PrefetchQueue::Compile(const GraphicsJob& job, vk::PipelineCache cache) {
	if (cache == nullptr) {
		return;
	}
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		if (job.present[i]) {
			stages[i] = &job.stages[i];
		}
	}
	Pipeline pipeline;
	// Speculative compiles report a driver failure instead of aborting the emulator.
	if (!CreatePipelineInternal(m_cache.m_graphics, pipeline, job.key, stages, cache, true)) {
		m_cache.DestroyPipeline(pipeline);
		if (m_failed.fetch_add(1, std::memory_order_relaxed) < MaxPrefetchLogs) {
			PipelineCacheLog("PSO prefetch: graphics pipeline 0x{:016x} failed", job.hash);
		}
		// The draw must not wait the full timeout for a pipeline that will not appear.
		CompleteGraphics(job.hash);
		LogStatus();
		return;
	}
	if (m_compiled_gfx.fetch_add(1, std::memory_order_relaxed) < MaxPrefetchLogs) {
		PipelineCacheLog("PSO prefetch: graphics pipeline 0x{:016x} compiled", job.hash);
	}
	// Counted even when the render path wins the race and this pipeline is destroyed.
	m_cache.AddPipeCounter(PipeCounter::GraphicsCreates);
	m_cache.RecordGraphicsCreation(job.key, true);
	bool published = false;
	{
		std::scoped_lock lock(m_cache.m_pipeline_mutex);
		if (!m_cache.m_graphics_pipelines.contains(job.key)) {
			m_cache.m_graphics_pipelines.emplace(job.key, std::move(pipeline));
			published = true;
		}
	}
	if (published) {
		// The driver cache holds the pipeline from now on; the exit save must write it.
		m_cache.MarkDriverCacheDirty();
	} else {
		// The render path created the pipeline while the job compiled.
		m_cache.DestroyPipeline(pipeline);
	}
	CompleteGraphics(job.hash);
	LogStatus();
}

void PipelineCache::PrefetchQueue::LogStatus() {
	uint64_t workers      = 0;
	uint64_t queue        = 0;
	uint64_t queue_peak   = 0;
	uint64_t workers_peak = 0;
	uint64_t requested    = 0;
	{
		std::scoped_lock lock(m_mutex);
		const auto       now = std::chrono::steady_clock::now();
		if (now < m_next_status_log) {
			return;
		}
		m_next_status_log = now + StatusInterval;
		for (const auto& worker: m_workers) {
			workers += worker->finished ? 0u : 1u;
		}
		queue        = QueuedLocked();
		queue_peak   = m_queue_peak;
		workers_peak = m_workers_peak;
		requested    = m_requested_compute.size() + m_requested_graphics.size();
	}
	PipelineCacheLog(
	    "PSO prefetch: workers={} queue={} queue_peak={} workers_peak={} compiled_gfx={} "
	    "compiled_cs={} failed={} requested={}",
	    workers, queue, queue_peak, workers_peak,
	    m_compiled_gfx.load(std::memory_order_relaxed),
	    m_compiled_cs.load(std::memory_order_relaxed), m_failed.load(std::memory_order_relaxed),
	    requested);
}

PipelineCache::PrefetchCounters PipelineCache::PrefetchQueue::GetCounters() {
	PrefetchCounters counters;
	counters.attempts     = m_attempts.load(std::memory_order_relaxed);
	counters.enqueued     = m_enqueued.load(std::memory_order_relaxed);
	counters.deduped      = m_deduped.load(std::memory_order_relaxed);
	counters.dropped      = m_dropped.load(std::memory_order_relaxed);
	counters.compiled_gfx = m_compiled_gfx.load(std::memory_order_relaxed);
	counters.compiled_cs  = m_compiled_cs.load(std::memory_order_relaxed);
	counters.failed       = m_failed.load(std::memory_order_relaxed);
	counters.immediate_enqueued = m_immediate_enqueued.load(std::memory_order_relaxed);
	counters.immediate_deduped  = m_immediate_deduped.load(std::memory_order_relaxed);
	counters.immediate_dropped  = m_immediate_dropped.load(std::memory_order_relaxed);
	{
		std::scoped_lock lock(m_mutex);
		counters.queue        = QueuedLocked();
		counters.queue_peak   = m_queue_peak;
		counters.workers_peak = m_workers_peak;
		for (const auto& worker: m_workers) {
			counters.workers += worker->finished ? 0u : 1u;
		}
	}
	return counters;
}

PipelineCache::PrefetchCounters PipelineCache::GetPrefetchCounters() {
	auto counters          = m_prefetch.GetCounters();
	counters.shader_misses = m_lookahead_shader_misses.load(std::memory_order_relaxed);
	return counters;
}

void PipelineCache::PrefetchQueue::Stop() {
	std::vector<std::unique_ptr<Worker>> workers;
	std::deque<Job>                      immediate_jobs;
	std::deque<Job>                      jobs;
	{
		std::scoped_lock lock(m_mutex);
		m_stopping = true;
		m_immediate_jobs.swap(immediate_jobs);
		m_jobs.swap(jobs);
		workers.swap(m_workers);
	}
	m_ready.notify_all();
	for (auto& worker: workers) {
		if (worker->thread.joinable()) {
			worker->thread.join();
		}
	}
}
} // namespace Libs::Graphics
