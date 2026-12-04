#include "graphics/host_gpu/renderer/resolveCache.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <type_traits>

namespace Libs::Graphics {

namespace {

constexpr auto     ImageInfoStatsInterval = std::chrono::seconds {5};
constexpr uint64_t ImageInfoStatsStride   = 1024;
constexpr uint64_t ImageInfoHashSeed      = 0xcbf29ce484222325ull;

uint64_t MixImageInfoHash(uint64_t hash, uint64_t value) {
	return (hash ^ value) * 0x100000001b3ull;
}

} // namespace

// Registers are compared and copied as bytes: a struct copy need not keep padding, and padding
// can only make unchanged registers miss.
template <typename T>
static bool SameRegisters(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

ResolveStamp ResolveCache::Stamp(const ImageInfo& info, size_t candidates, ImageId found) const {
	// Only the sole image at the range is found again. Textures bind a stencil plane record's
	// depth owner, so a reuse would not access the record.
	if (candidates != 1 || !found || m_context.GetTextureCache().m_slot_images[found].depth_id) {
		return {};
	}
	const auto kind = info.metadata.kind;
	return {m_epoch, m_context.GetBufferCache().DrawWindow(),
	        m_context.GetCommandScheduler().CurrentTick(),
	        kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask};
}

bool ResolveCache::Reuse(ImageId id, const ResolveStamp& stamp) {
	if (stamp.epoch != m_epoch ||
	    (stamp.clear_keys && (stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().CurrentTick()))) {
		return false;
	}
	auto& cache                                = m_context.GetTextureCache();
	cache.m_slot_images[id].tick_accessed_last = cache.m_gc_tick;
	return true;
}

bool ResolveCache::FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                             RenderColorInfo& r) {
	const auto& last = m_colors[slot];
	if (last.exact_format != exact_format || !SameRegisters(last.registers, rt) ||
	    !Reuse(last.target.image_id, last.target.desc.stamp)) {
		return false;
	}
	r = last.target;
	return true;
}

void ResolveCache::SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                            const RenderColorInfo& r) {
	auto& last = m_colors[slot];
	std::memcpy(&last.registers, &rt, sizeof(rt));
	last.exact_format = exact_format;
	last.target       = r;
}

bool ResolveCache::FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
                             ImageId& id) {
	if (!SameRegisters(m_depth.registers, z) || !Reuse(m_depth.image_id, m_depth.desc.stamp)) {
		return false;
	}
	desc = m_depth.desc;
	id   = m_depth.image_id;
	return true;
}

void ResolveCache::SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc,
                            ImageId id) {
	std::memcpy(&m_depth.registers, &z, sizeof(z));
	m_depth.desc     = desc;
	m_depth.image_id = id;
}

bool ResolveCache::ImageInfoCacheEnabledFromEnv() {
	// On unless the variable is "0", like the [IMGHEAP] line.
	const char* value = std::getenv("KYTY_IMAGE_INFO_CACHE");
	return value == nullptr || std::strcmp(value, "0") != 0;
}

size_t ResolveCache::ImageInfoKeyHash::operator()(const ImageInfoKey& key) const noexcept {
	uint64_t hash = ImageInfoHashSeed;
	hash          = MixImageInfoHash(hash, key.address);
	hash          = MixImageInfoHash(hash, key.data_size);
	hash          = MixImageInfoHash(hash, key.guest_format);
	hash          = MixImageInfoHash(hash, key.type);
	hash          = MixImageInfoHash(hash, key.width);
	hash          = MixImageInfoHash(hash, key.height);
	hash          = MixImageInfoHash(hash, key.depth);
	hash          = MixImageInfoHash(hash, key.levels);
	hash          = MixImageInfoHash(hash, key.layers);
	hash          = MixImageInfoHash(hash, key.bytes_per_block);
	hash          = MixImageInfoHash(hash, key.samples);
	hash          = MixImageInfoHash(hash, key.tile_mode);
	hash          = MixImageInfoHash(hash, key.pixel_format);
	hash          = MixImageInfoHash(hash, key.metadata_kind);
	hash          = MixImageInfoHash(hash, key.pitch);
	return static_cast<size_t>(hash);
}

ResolveCache::ImageInfoKey ResolveCache::ImageInfoKeyOf(const ImageInfo& info) noexcept {
	return {.address          = info.data.address,
	        .data_size        = info.data.size,
	        .guest_format     = static_cast<uint32_t>(info.guest_format),
	        .type             = static_cast<uint32_t>(info.type),
	        .width            = info.extent.width,
	        .height           = info.extent.height,
	        .depth            = info.extent.depth,
	        .levels           = info.resources.levels,
	        .layers           = info.resources.layers,
	        .bytes_per_block  = info.bytes_per_block,
	        .samples          = info.samples,
	        .tile_mode        = static_cast<uint32_t>(info.tile_mode),
	        .pixel_format     = static_cast<uint32_t>(info.pixel_format),
	        .metadata_kind    = static_cast<uint32_t>(info.metadata.kind),
	        .pitch            = info.pitch};
}

ResolveCache::ImageInfoComputed ResolveCache::ImageInfoComputedOf(const ImageInfo& info) noexcept {
	return {.mip_layout          = info.mip_layout,
	        .tiling              = info.tiling,
	        .data_size           = info.data.size,
	        .tiled_slice_stride  = info.tiled_slice_stride,
	        .first_tail_level    = info.first_tail_level,
	        .pitch               = info.pitch,
	        .bytes_per_block     = info.bytes_per_block};
}

void ResolveCache::ApplyImageInfoComputed(const ImageInfoComputed& computed, ImageInfo& info) {
	info.mip_layout          = computed.mip_layout;
	info.tiling              = computed.tiling;
	info.data.size           = computed.data_size;
	info.tiled_slice_stride  = computed.tiled_slice_stride;
	info.first_tail_level    = computed.first_tail_level;
	info.pitch               = computed.pitch;
	info.bytes_per_block     = computed.bytes_per_block;
}

bool ResolveCache::TryImageInfo(const ImageInfo& in, ImageInfo& out) {
	if (!m_image_info_enabled) {
		return false;
	}
	const auto key = ImageInfoKeyOf(in);
	const auto it  = m_image_info.find(key);
	if (it == m_image_info.end()) {
		m_image_info_pending       = key;
		m_image_info_pending_valid = true;
		++m_image_info_misses;
		LogImageInfoStats();
		return false;
	}
	out = in;
	ApplyImageInfoComputed(it->second, out);
	m_image_info_pending_valid = false;
	++m_image_info_hits;
	LogImageInfoStats();
	return true;
}

void ResolveCache::StoreImageInfo(const ImageInfo& info) {
	if (!m_image_info_enabled) {
		return;
	}
	auto       key     = ImageInfoKeyOf(info);
	const bool pending = m_image_info_pending_valid;
	m_image_info_pending_valid = false;
	if (pending) {
		// UpdateSize replaced the zero data.size, pitch and bytes_per_block that formed the miss
		// key. The record is the one that missed when every other input still matches.
		const auto& missed = m_image_info_pending;
		const bool  same   =
		    missed.address == key.address && missed.guest_format == key.guest_format &&
		    missed.type == key.type && missed.width == key.width && missed.height == key.height &&
		    missed.depth == key.depth && missed.levels == key.levels && missed.layers == key.layers &&
		    missed.samples == key.samples && missed.tile_mode == key.tile_mode &&
		    missed.pixel_format == key.pixel_format && missed.metadata_kind == key.metadata_kind &&
		    (missed.data_size == 0 || missed.data_size == key.data_size) &&
		    (missed.bytes_per_block == 0 || missed.bytes_per_block == key.bytes_per_block) &&
		    (missed.pitch == 0 || missed.pitch == key.pitch);
		if (same) {
			key = missed;
		}
	}
	if (m_image_info.size() >= ImageInfoCacheLimit) {
		m_image_info.clear();
	}
	m_image_info.insert_or_assign(key, ImageInfoComputedOf(info));
}

void ResolveCache::LogImageInfoStats() {
	// No I/O in the hot path: the clock is read once per stride lookups and only one check per
	// 5-second window formats the line.
	if ((++m_image_info_lookups % ImageInfoStatsStride) != 0) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_image_info_logged < ImageInfoStatsInterval) {
		return;
	}
	m_image_info_logged = now;
	const auto total    = m_image_info_hits + m_image_info_misses;
	const auto hit_rate =
	    total != 0 ? 100.0 * static_cast<double>(m_image_info_hits) / static_cast<double>(total)
	               : 0.0;
	const auto line = fmt::format("[IMAGEINFO] 5s hits={} misses={} hit%={:.1f} entries={}",
	                              m_image_info_hits, m_image_info_misses, hit_rate,
	                              m_image_info.size());
	LOGF("%s\n", line.c_str());
}

} // namespace Libs::Graphics
