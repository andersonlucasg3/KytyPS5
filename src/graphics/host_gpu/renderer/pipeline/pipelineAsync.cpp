#include "graphics/host_gpu/renderer/pipeline/pipelineAsync.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/skippedDraws.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>

namespace Libs::Graphics {

namespace {

// A translation no draw asked for in this long is dropped; a draw that still needs it translates
// it again. Keeps the retained IR of scenes the game has moved past bounded.
constexpr uint64_t ReadyTimeoutMs = 60000;
// Above this many translations in flight, new requests are not queued: the draw is skipped and
// asks again next frame, so a frame that brings hundreds of new shaders cannot grow the queue
// without bound or translate on the render thread.
constexpr size_t MaxTranslationsInFlight = 32;
// Spacing of the status line while translations are pending.
constexpr uint64_t ReportIntervalMs = 2000;

uint64_t NowMs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

} // namespace

bool AsyncShaderCompileEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_ASYNC_SHADER_COMPILE");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return false;
		}
		LOGF("Async shader compile: graphics shader translation moved to worker threads "
		     "(KYTY_ASYNC_SHADER_COMPILE=%s)\n",
		     value);
		return true;
	}();
	return enabled;
}

uint32_t AsyncShaderWorkerCount() {
	static const uint32_t count = [] {
		const auto processors = std::thread::hardware_concurrency();
		return static_cast<uint32_t>(
		    std::clamp(processors == 0 ? 2u : processors, 2u, 4u));
	}();
	return count;
}

void ShaderWorkers::Job::Touch() noexcept {
	asked.store(NowMs(), std::memory_order_relaxed);
}

ShaderWorkers::ShaderWorkers(uint32_t threads) {
	for (uint32_t i = 0; i < threads; i++) {
		m_threads.emplace_back([this, i](std::stop_token stop) {
			std::unique_lock lock(m_mutex);
			// Once stop is requested the wait returns false only when no job may be taken.
			while (m_ready.wait(lock, stop, [this] { return CanPick(); })) {
				const auto job = Pick(i);
				if (!job) {
					continue;
				}
				lock.unlock();
				job->run();
				lock.lock();
			}
		});
	}
}

bool ShaderWorkers::CanPick() const {
	return !m_stopped && !m_jobs.empty();
}

ShaderWorkers::JobPtr ShaderWorkers::Pick(uint32_t index) {
	// Worker 0 takes the oldest job, so a translation asked for once is not left behind; the
	// others take the one a draw asked for last, the scene on screen.
	auto best = m_jobs.end();
	for (auto it = m_jobs.begin(); it != m_jobs.end(); ++it) {
		if (best == m_jobs.end() ||
		    (index == 0 ? (*it)->sequence < (*best)->sequence
		                : (*it)->asked.load(std::memory_order_relaxed) >
		                      (*best)->asked.load(std::memory_order_relaxed))) {
			best = it;
		}
	}
	if (best == m_jobs.end()) {
		return nullptr;
	}
	auto job = std::move(*best);
	*best    = std::move(m_jobs.back());
	m_jobs.pop_back();
	return job;
}

ShaderWorkers::JobPtr ShaderWorkers::Post(Common::UniqueFunction<void>&& run) {
	auto job = std::make_shared<Job>();
	job->run = std::move(run);
	job->Touch();
	{
		std::scoped_lock lock(m_mutex);
		if (m_stopped) {
			return nullptr;
		}
		job->sequence = m_next_sequence++;
		m_jobs.push_back(job);
	}
	m_ready.notify_one();
	return job;
}

size_t ShaderWorkers::Queued() {
	std::scoped_lock lock(m_mutex);
	return m_jobs.size();
}

void ShaderWorkers::Stop() {
	{
		std::scoped_lock lock(m_mutex);
		m_stopped = true;
		m_jobs.clear();
	}
	for (auto& thread: m_threads) {
		thread.request_stop();
	}
	m_ready.notify_all();
	// A running job finishes first.
	m_threads.clear();
}

std::unique_ptr<ShaderRecompiler::TranslateResult> PipelineCache::AsyncShaderCompile::Take(
    const ProgramKey& key, ShaderRecompiler::IR::ResourcePlan& plan) {
	const auto found = ready.find(key);
	if (found == ready.end()) {
		return nullptr;
	}
	plan = std::move(found->second.plan);
	consumed++;
	auto translated = std::move(found->second.translated);
	ready.erase(found);
	return translated;
}

bool PipelineCache::AsyncShaderCompile::InFlight(const ProgramKey& key) const {
	return in_flight.contains(key);
}

void PipelineCache::AsyncShaderCompile::Touch(const ProgramKey& key) {
	const auto found = in_flight.find(key);
	if (found != in_flight.end()) {
		found->second->Touch();
	}
}

void PipelineCache::AsyncShaderCompile::Pump() {
	std::vector<Translation> finished;
	{
		std::scoped_lock lock(done_mutex);
		finished.swap(done);
	}
	for (auto& translation: finished) {
		auto key = translation.inputs->key;
		in_flight.erase(key);
		completed++;
		ready.insert_or_assign(std::move(key), std::move(translation));
	}
	const auto now = NowMs();
	std::erase_if(ready, [this, now](const auto& entry) {
		if (now - entry.second.since <= ReadyTimeoutMs) {
			return false;
		}
		discarded++;
		return true;
	});
	Report();
}

void PipelineCache::AsyncShaderCompile::Report() {
	const auto now = NowMs();
	if (now - last_report_ms < ReportIntervalMs) {
		return;
	}
	last_report_ms = now;
	const auto skipped_total = TotalDrawsSkippedForShaders();
	const auto skipped       = skipped_total - reported_skipped;
	reported_skipped         = skipped_total;
	const bool busy = !in_flight.empty() || !ready.empty() || skipped != 0;
	if (busy) {
		LOGF("Async shader compile: %zu translating, %zu ready, %zu queued, %" PRIu64
		     " posted, %" PRIu64 " compiled, %" PRIu64 " consumed, %" PRIu64 " discarded, %" PRIu64
		     " draws skipped (total %" PRIu64 ")\n",
		     in_flight.size(), ready.size(), workers.Queued(), posted, completed, consumed, discarded,
		     skipped, skipped_total);
	} else if (was_busy) {
		LOGF("Async shader compile: idle\n");
	}
	was_busy = busy;
}

void PipelineCache::PumpAsync() {
	if (m_async_shader != nullptr) {
		m_async_shader->Pump();
	}
}

template <typename InputInfo>
PipelineCache::ShaderTranslationRequest PipelineCache::RequestShaderTranslation(
    const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
    const ShaderRecompiler::CompileOptions& options) {
	auto* async = m_async_shader.get();
	if (async == nullptr) {
		return ShaderTranslationRequest::Unavailable;
	}
	if (async->InFlight(key)) {
		// A draw still on screen wants it: workers take it before older jobs.
		async->Touch(key);
		return ShaderTranslationRequest::Pending;
	}
	if (async->in_flight.size() >= MaxTranslationsInFlight) {
		static std::atomic<uint32_t> logs {0};
		if (logs.fetch_add(1, std::memory_order_relaxed) < 8) {
			LOGF("Async shader compile: %zu translations in flight; draws needing shader "
			     "0x%016" PRIx64 " are skipped until a slot opens\n",
			     async->in_flight.size(), key.hash);
		}
		return ShaderTranslationRequest::Pending;
	}
	auto inputs = std::make_shared<AsyncShaderCompile::StageInputs>();
	inputs->key       = key;
	inputs->info      = input_info;
	inputs->code.assign(params.code.begin(), params.code.end());
	inputs->back_code.assign(params.back_code.begin(), params.back_code.end());
	inputs->user_data = params.user_data;
	inputs->profile   = SpirvProfile(m_graphics);
	inputs->options   = options;
	auto& info = std::get<InputInfo>(inputs->info);
	// Translation reads none of the render thread's modules or resource snapshots.
	info.stage                = {};
	inputs->options.profile   = &inputs->profile;
	inputs->options.user_data = std::span(inputs->user_data).first(params.user_data_count);
	inputs->options.back_code = inputs->back_code;
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		inputs->options.input_info.vertex = &info;
	} else {
		inputs->options.input_info.pixel = &info;
	}
	auto job = async->workers.Post([async, inputs] {
		auto translated = std::make_unique<ShaderRecompiler::TranslateResult>(
		    ShaderRecompiler::TranslateProgram(inputs->code, inputs->options));
		AsyncShaderCompile::Translation translation;
		translation.inputs     = inputs;
		translation.plan       = ShaderRecompiler::IR::ExtractResourcePlan(translated->program);
		translation.translated = std::move(translated);
		translation.since      = NowMs();
		async->Finish(std::move(translation));
	});
	if (!job) {
		return ShaderTranslationRequest::Unavailable;
	}
	async->in_flight.emplace(key, std::move(job));
	if (async->posted == 0) {
		LOGF("Async shader compile: first translation queued (shader 0x%016" PRIx64 ", %s); "
		     "draws that need it are skipped until it is ready\n",
		     key.hash, ShaderRecompiler::StageName(options.stage));
	}
	async->posted++;
	return ShaderTranslationRequest::Posted;
}

template PipelineCache::ShaderTranslationRequest
PipelineCache::RequestShaderTranslation<ShaderVertexInputInfo>(
    const ProgramKey&, const ShaderParams&, const ShaderVertexInputInfo&,
    const ShaderRecompiler::CompileOptions&);
template PipelineCache::ShaderTranslationRequest
PipelineCache::RequestShaderTranslation<ShaderPixelInputInfo>(
    const ProgramKey&, const ShaderParams&, const ShaderPixelInputInfo&,
    const ShaderRecompiler::CompileOptions&);

std::unique_ptr<ShaderRecompiler::TranslateResult> PipelineCache::TakeShaderTranslation(
    const ProgramKey& key, ShaderRecompiler::IR::ResourcePlan& plan) {
	if (m_async_shader == nullptr) {
		return nullptr;
	}
	return m_async_shader->Take(key, plan);
}

} // namespace Libs::Graphics
