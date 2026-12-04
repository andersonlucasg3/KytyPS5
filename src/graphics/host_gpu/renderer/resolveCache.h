#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace Libs::Graphics {

class RenderContext;

// PS5: checks kept FindImage results and keeps each render target's last resolve.
class ResolveCache {
public:
	explicit ResolveCache(RenderContext& context) noexcept: m_context(context) {}

	// The image set, a stencil plane record or the surface metadata changed.
	void Invalidate() noexcept { m_epoch++; }
	// The stamp of a FindImage whose first loop matched `found` among `candidates` images.
	[[nodiscard]] ResolveStamp Stamp(const ImageInfo& info, size_t candidates, ImageId found) const;
	// Whether FindImage, given the same inputs, would find `id` again; if so, accesses it as
	// FindImage does.
	[[nodiscard]] bool Reuse(ImageId id, const ResolveStamp& stamp);

	// The last target resolved from the same arguments, while Reuse holds.
	[[nodiscard]] bool FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                             RenderColorInfo& r);
	void               SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                            const RenderColorInfo& r);
	[[nodiscard]] bool FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
	                             ImageId& id);
	void SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc, ImageId id);

	// PS5: UpdateSize is pure in the ImageInfo inputs, so ResolveTexture can reuse its result
	// instead of redoing the tiling math every resolve. On a hit, `out` receives `in` with every
	// computed field replaced; the input fields are left untouched.
	[[nodiscard]] bool TryImageInfo(const ImageInfo& in, ImageInfo& out);
	// Call with the record UpdateSize just filled, right after TryImageInfo missed for it.
	void StoreImageInfo(const ImageInfo& info);

private:
	struct Color {
		HW::RenderTarget registers {};
		bool             exact_format = false;
		RenderColorInfo  target;
	};
	struct Depth {
		HW::DepthRenderTarget   registers {};
		TextureCache::ImageDesc desc;
		ImageId                 image_id;
	};

	// Every ImageInfo field ImageInfo::UpdateSize reads, directly or through TiledMipRange and
	// CompactMipSize: data.address, the input data.size, guest_format, type, extent, resources,
	// the input bytes_per_block, samples, tile_mode, pixel_format (IsDepth), metadata.kind
	// (HasMetadata) and the input pitch. Fields no computed value depends on (metadata.range,
	// clear_word, compression, stencil_compressed, clear_register_valid, dcc_alpha_msb, stencil,
	// htile_initial_clear, bgra16) stay out so unrelated changes do not miss.
	struct ImageInfoKey {
		uint64_t address          = 0;
		uint64_t data_size        = 0;
		uint32_t guest_format     = 0;
		uint32_t type             = 0;
		uint32_t width            = 0;
		uint32_t height           = 0;
		uint32_t depth            = 0;
		uint32_t levels           = 0;
		uint32_t layers           = 0;
		uint32_t bytes_per_block  = 0;
		uint32_t samples          = 0;
		uint32_t tile_mode        = 0;
		uint32_t pixel_format     = 0;
		uint32_t metadata_kind    = 0;
		uint32_t pitch            = 0;

		bool operator==(const ImageInfoKey&) const = default;
	};
	struct ImageInfoKeyHash {
		size_t operator()(const ImageInfoKey& key) const noexcept;
	};
	struct ImageInfoComputed {
		std::array<TileMipLayout, 16> mip_layout {};
		TileTextureBlockLayout        tiling;
		uint64_t                      data_size          = 0;
		uint64_t                      tiled_slice_stride = 0;
		uint32_t                      first_tail_level   = 0;
		uint32_t                      pitch              = 0;
		uint32_t                      bytes_per_block    = 0;
	};

	static ImageInfoKey      ImageInfoKeyOf(const ImageInfo& info) noexcept;
	static ImageInfoComputed ImageInfoComputedOf(const ImageInfo& info) noexcept;
	static void              ApplyImageInfoComputed(const ImageInfoComputed& computed, ImageInfo& info);
	static bool              ImageInfoCacheEnabledFromEnv();
	void                     LogImageInfoStats();

	static constexpr size_t ImageInfoCacheLimit = 4096;

	RenderContext&                                  m_context;
	uint64_t                                        m_epoch = 1;
	std::array<Color, RENDER_COLOR_ATTACHMENTS_MAX> m_colors;
	Depth                                           m_depth;
	bool                                            m_image_info_enabled =
	    ImageInfoCacheEnabledFromEnv();
	std::unordered_map<ImageInfoKey, ImageInfoComputed, ImageInfoKeyHash> m_image_info;
	// The miss key, kept because StoreImageInfo receives the record after UpdateSize replaced its
	// auto-computed data.size, pitch and bytes_per_block and can no longer rebuild those inputs.
	ImageInfoKey m_image_info_pending;
	bool         m_image_info_pending_valid = false;
	uint64_t     m_image_info_hits          = 0;
	uint64_t     m_image_info_misses        = 0;
	uint64_t     m_image_info_lookups       = 0;
	std::chrono::steady_clock::time_point m_image_info_logged = std::chrono::steady_clock::now();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
