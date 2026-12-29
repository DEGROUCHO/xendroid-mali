/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/texture_cache.h"

#include <dlfcn.h>
#include <unwind.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "xenia/base/clock.h"
#include "xenia/base/cp_wait_stats.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/base/xxhash.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/shared_memory.h"

DEFINE_bool(texture_reload_skip_unchanged, true,
            "Compare the texels of a texture whose memory pages were written "
            "with the loaded ones, and skip the reload if only other data in "
            "the pages has changed.",
            "GPU");
DEFINE_bool(texture_reload_changed_rows, true,
            "Reload only the changed rows of large linear textures without mips "
            "that the game keeps rewriting, such as tables of bones.",
            "GPU");
DEFINE_bool(log_vertex_texture_fetches, false,
            "Log each distinct texture fetch constant used by vertex shaders "
            "(diagnostic).",
            "GPU");
DEFINE_bool(debug_force_vertex_texture_reload, false,
            "Diagnostic: reload every texture a vertex shader samples on each "
            "draw, ignoring the cache's validity tracking.",
            "GPU");
DEFINE_bool(debug_skip_texture_reloads, false,
            "Diagnostic only, renders WRONG images: textures whose guest data "
            "changed after their first load keep their old host data instead "
            "of being reloaded, to measure the GPU and render pass cost of the "
            "reloads.",
            "GPU");
DEFINE_bool(eager_resolved_texture_reload, false,
            "Reload textures overwritten by a resolve (GPU write) right before "
            "the next render pass begins, if they were sampled in the last "
            "couple of submissions, instead of at their first sampling draw "
            "(where the load dispatch ends the render pass - a tile store and "
            "reload on tiled GPUs).",
            "GPU");
DEFINE_uint32(log_texture_invalidation_callers, 0,
              "Diagnostic: log the first N invalidations of loaded textures of "
              "at least 2M texels (and all mip invalidations), with the caller stack (library offsets).",
              "GPU");
DEFINE_uint32(log_texture_reloads, 0,
              "Diagnostic: log the first N reloads of textures that had been "
              "loaded before (format, size, addresses).",
              "GPU");
DEFINE_bool(texture_fetch_constant_memo, true,
            "Skip re-deriving a texture binding when its fetch constant is "
            "rewritten with identical contents (exact; data invalidation is "
            "still checked).",
            "GPU");
UPDATE_from_bool(texture_fetch_constant_memo, 2026, 10, 14, 22, false);

DEFINE_int32(
    draw_resolution_scale_x, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "Values from 1 to 7 may be supported, depending on device capabilities. "
    "Requires sparse binding (Vulkan) or tiled resources (D3D12) for scales "
    "above 1x1. The emulator will automatically clamp to the maximum supported "
    "scale if the requested value exceeds device limits.\n"
    "Various effects and parts of game rendering pipelines may work "
    "incorrectly as pixels become ambiguous from the game's perspective and "
    "because half-pixel offset (which normally doesn't affect coverage when "
    "MSAA isn't used) becomes full-pixel.",
    "GPU");
DEFINE_int32(
    draw_resolution_scale_y, 1,
    "Integer pixel width scale used for scaling the rendering resolution "
    "opaquely to the game.\n"
    "See draw_resolution_scale_x for more information.",
    "GPU");
DEFINE_uint32(
    texture_cache_memory_limit_soft, 96,
    "Maximum host texture memory usage (in megabytes) above which old textures "
    "will be destroyed.",
    "GPU");
UPDATE_from_uint32(texture_cache_memory_limit_soft, 2026, 10, 5, 12, 384);
DEFINE_uint32(
    texture_cache_memory_limit_soft_lifetime, 3,
    "Seconds a texture should be unused to be considered old enough to be "
    "deleted if texture memory usage exceeds texture_cache_memory_limit_soft.",
    "GPU");
UPDATE_from_uint32(texture_cache_memory_limit_soft_lifetime, 2026, 10, 5, 12, 30);
DEFINE_uint32(
    texture_cache_memory_limit_hard, 256,
    "Maximum host texture memory usage (in megabytes) above which textures "
    "will be destroyed as soon as possible.",
    "GPU");
UPDATE_from_uint32(texture_cache_memory_limit_hard, 2026, 10, 5, 12, 768);
DEFINE_uint32(
    texture_cache_memory_limit_render_to_texture, 24,
    "Part of the host texture memory budget (in megabytes) that will be scaled "
    "by the current drawing resolution scale.\n"
    "If texture_cache_memory_limit_soft, for instance, is 384, and this is 24, "
    "it will be assumed that the game will be using roughly 24 MB of "
    "render-to-texture (resolve) targets and 384 - 24 = 360 MB of regular "
    "textures - so with 2x2 resolution scaling, the soft limit will be 360 + "
    "96 MB, and with 3x3, it will be 360 + 216 MB.",
    "GPU");
DEFINE_bool(
    log_texture_cache_churn, false,
    "Diagnostics: every 5 seconds, log the textures created and destroyed per "
    "second and the cache size, and describe every 64th created texture.",
    "GPU");
DEFINE_bool(
    texture_integer_num_format, false,
    "Honour the texture fetch constant's integer num_format bit by scaling "
    "sampled components back to guest integer units (x255 for 8-bit, x65535 "
    "for 16-bit). Costs a per-component rescale inside every texture fetch that "
    "requests it, which is measurable where fragment shading is the "
    "bottleneck. Off samples everything as normalized, which is what the "
    "emulator did before upstream implemented this.",
    "GPU");

DEFINE_bool(tiled_shared_memory, false,
            "Enable tiled/sparse resources for efficient large address space "
            "support. Disable for graphics debugger compatibility.",
            "GPU");
UPDATE_from_bool(tiled_shared_memory, 2026, 10, 5, 12, true);

namespace xe {
namespace gpu {

const TextureCache::LoadShaderInfo
    TextureCache::load_shader_info_[kLoadShaderCount] = {
        {1, 4},   // k8bpb
        {2, 4},   // k16bpb
        {4, 3},   // k32bpb
        {8, 2},   // k64bpb
        {16, 1},  // k128bpb
        {2, 4},   // kR5G5B5A1ToB5G5R5A1
        {2, 4},   // kR5G6B5ToB5G6R5
        {2, 4},   // kR5G5B6ToB5G6R5WithRBGASwizzle
        {2, 4},   // kRGBA4ToBGRA4
        {2, 4},   // kRGBA4ToARGB4
        {4, 3},   // kGBGR8ToGRGB8
        {8, 3},   // kGBGR8ToRGB8
        {4, 3},   // kBGRG8ToRGBG8
        {8, 3},   // kBGRG8ToRGB8
        {8, 3},   // kR10G11B11ToRGBA16
        {8, 3},   // kR10G11B11ToRGBA16SNorm
        {8, 3},   // kR11G11B10ToRGBA16
        {8, 3},   // kR11G11B10ToRGBA16SNorm
        {2, 4},   // kR16UNormToFloat
        {2, 4},   // kR16SNormToFloat
        {4, 3},   // kRG16UNormToFloat
        {4, 3},   // kRG16SNormToFloat
        {8, 2},   // kRGBA16UNormToFloat
        {8, 2},   // kRGBA16SNormToFloat
        {4, 2},   // kDXT1ToRGBA8
        {4, 1},   // kDXT3ToRGBA8
        {4, 1},   // kDXT5ToRGBA8
        {2, 1},   // kDXNToRG8
        {1, 2},   // kDXT3A
        {2, 2},   // kDXT3AAs1111ToBGRA4
        {2, 2},   // kDXT3AAs1111ToARGB4
        {1, 2},   // kDXT5AToR8
        {2, 2},   // kCTX1
        {4, 3},   // kDepthUnorm
        {4, 3},   // kDepthFloat
        {16, 2},  // kDXT1ToASTC4x4
        {16, 2},  // kDXT5ToASTC4x4
        {16, 2},  // kDXNToEACRG11
        {4, 3},   // kR16XenosHalfToFloat32
        {8, 3},   // kRG16XenosHalfToFloat32
        {16, 2},  // kRGBA16XenosHalfToFloat32
};

TextureCache::TextureCache(const RegisterFile& register_file,
                           SharedMemory& shared_memory,
                           uint32_t draw_resolution_scale_x,
                           uint32_t draw_resolution_scale_y)
    : register_file_(register_file),
      shared_memory_(shared_memory),
      draw_resolution_scale_x_(draw_resolution_scale_x),
      draw_resolution_scale_y_(draw_resolution_scale_y),
      draw_resolution_scale_x_divisor_(draw_resolution_scale_x),
      draw_resolution_scale_y_divisor_(draw_resolution_scale_y) {
  assert_true(draw_resolution_scale_x >= 1);
  assert_true(draw_resolution_scale_x <= kMaxDrawResolutionScaleAlongAxis);
  assert_true(draw_resolution_scale_y >= 1);
  assert_true(draw_resolution_scale_y <= kMaxDrawResolutionScaleAlongAxis);

  if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
    constexpr uint32_t kScaledResolvePageDwordCount =
        SharedMemory::kBufferSize / 4096 / 32;
    scaled_resolve_pages_ =
        std::unique_ptr<uint32_t[]>(new uint32_t[kScaledResolvePageDwordCount]);
    std::memset(scaled_resolve_pages_.get(), 0,
                kScaledResolvePageDwordCount * sizeof(uint32_t));
    std::memset(scaled_resolve_pages_l2_, 0, sizeof(scaled_resolve_pages_l2_));
    scaled_resolve_global_watch_handle_ = shared_memory.RegisterGlobalWatch(
        ScaledResolveGlobalWatchCallbackThunk, this);
  }
}

TextureCache::~TextureCache() {
  DestroyAllTextures(true);

  if (scaled_resolve_global_watch_handle_) {
    shared_memory().UnregisterGlobalWatch(scaled_resolve_global_watch_handle_);
  }
}

bool TextureCache::GetConfigDrawResolutionScale(uint32_t& x_out,
                                                uint32_t& y_out) {
  uint32_t config_x =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_x));
  uint32_t config_y =
      uint32_t(std::max(INT32_C(1), cvars::draw_resolution_scale_y));

  uint32_t clamped_x = std::min(kMaxDrawResolutionScaleAlongAxis, config_x);
  uint32_t clamped_y = std::min(kMaxDrawResolutionScaleAlongAxis, config_y);
  x_out = clamped_x;
  y_out = clamped_y;
  return clamped_x == config_x && clamped_y == config_y;
}

bool TextureCache::ClampDrawResolutionScaleToMaxSupported(
    uint32_t& scale_x, uint32_t& scale_y, bool sparse_bind_supported,
    uint32_t virtual_address_bits_per_resource) {
  // Without sparse/tiled resource support, resolution scaling is not possible
  // because the scaled address space exceeds what simple buffers can handle.
  if (!sparse_bind_supported) {
    bool was_clamped = scale_x > 1 || scale_y > 1;
    scale_x = 1;
    scale_y = 1;
    return !was_clamped;
  }

  // With sparse binding, limit based on virtual address space if specified.
  bool was_clamped = false;
  if (virtual_address_bits_per_resource > 0) {
    while (scale_x > 1 || scale_y > 1) {
      uint64_t highest_scaled_address =
          uint64_t(SharedMemory::kBufferSize) * (scale_x * scale_y) - 1;
      if (uint32_t(64) - xe::lzcnt(highest_scaled_address) <=
          virtual_address_bits_per_resource) {
        break;
      }
      // When reducing from a square size, prefer decreasing the horizontal
      // resolution as vertical resolution difference is visible more clearly in
      // perspective.
      was_clamped = true;
      if (scale_x >= scale_y) {
        --scale_x;
      } else {
        --scale_y;
      }
    }
  }

  return !was_clamped;
}

void TextureCache::ClearCache() { DestroyAllTextures(); }

void TextureCache::CompletedSubmissionUpdated(
    uint64_t completed_submission_index) {
  // If memory usage is too high, destroy unused textures.
  uint64_t current_time = xe::Clock::QueryHostUptimeMillis();
  // texture_cache_memory_limit_render_to_texture is assumed to be included in
  // texture_cache_memory_limit_soft and texture_cache_memory_limit_hard, at 1x,
  // so subtracting 1 from the scale.
  uint32_t limit_scaled_resolve_add_mb =
      cvars::texture_cache_memory_limit_render_to_texture *
      (draw_resolution_scale_x() * draw_resolution_scale_y() - 1);
  uint32_t limit_soft_mb =
      cvars::texture_cache_memory_limit_soft + limit_scaled_resolve_add_mb;
  uint32_t limit_hard_mb =
      cvars::texture_cache_memory_limit_hard + limit_scaled_resolve_add_mb;
  uint32_t limit_soft_lifetime =
      cvars::texture_cache_memory_limit_soft_lifetime * 1000;
  bool destroyed_any = false;
  while (texture_used_first_ != nullptr) {
    uint64_t total_host_memory_usage_mb =
        (textures_total_host_memory_usage_ + ((UINT32_C(1) << 20) - 1)) >> 20;
    bool limit_hard_exceeded = total_host_memory_usage_mb > limit_hard_mb;
    if (total_host_memory_usage_mb <= limit_soft_mb && !limit_hard_exceeded) {
      break;
    }
    Texture* texture = texture_used_first_;
    if (texture->surface_provider_refs) {
      // Retained images are immutable until their provider has run. Moving
      // this LRU entry is safe; leave other unused textures eligible next time.
      texture->MarkAsUsed();
      break;
    }
    if (texture->last_usage_submission_index() > completed_submission_index) {
      break;
    }
    if (!limit_hard_exceeded &&
        (texture->last_usage_time() + limit_soft_lifetime) > current_time) {
      break;
    }
    if (!destroyed_any) {
      destroyed_any = true;
      // The texture being destroyed might have been bound in the previous
      // submissions, and nothing has overwritten the binding yet, so completion
      // of the submission where the texture was last actually used on the GPU
      // doesn't imply that it's not bound currently. Reset bindings if
      // any texture has been destroyed.
      ResetTextureBindings();
    }
    // Remove the texture from the map and destroy it via its unique_ptr.
    auto found_texture_it = textures_.find(texture->key());
    assert_true(found_texture_it != textures_.end());
    if (found_texture_it != textures_.end()) {
      assert_true(found_texture_it->second.get() == texture);
      ForgetTextureLookup(texture->key());
      textures_.erase(found_texture_it);
      // `texture` is invalid now.
    }
  }
  if (destroyed_any) {
    COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
  }
  if (cvars::log_texture_cache_churn) {
    if (!stat_churn_log_time_) {
      stat_churn_log_time_ = current_time;
    } else if (current_time - stat_churn_log_time_ >= 5000) {
      double seconds = double(current_time - stat_churn_log_time_) / 1000.0;
      XELOGI(
          "TexChurn: per second created {:.1f} ({:.2f} MB) destroyed {:.1f} "
          "({:.2f} MB); {} textures, {:.1f} MB; unchanged reloads skipped "
          "{:.1f} ({:.2f} MB)",
          double(stat_textures_created_) / seconds,
          double(stat_textures_created_bytes_) / seconds / 1048576.0,
          double(stat_textures_destroyed_) / seconds,
          double(stat_textures_destroyed_bytes_) / seconds / 1048576.0,
          textures_.size(),
          double(textures_total_host_memory_usage_) / 1048576.0,
          double(stat_reloads_unchanged_) / seconds,
          double(stat_reloads_unchanged_bytes_) / seconds / 1048576.0);
      stat_reloads_unchanged_ = 0;
      stat_reloads_unchanged_bytes_ = 0;
      stat_textures_created_ = 0;
      stat_textures_created_bytes_ = 0;
      stat_textures_destroyed_ = 0;
      stat_textures_destroyed_bytes_ = 0;
      stat_churn_log_time_ = current_time;
    }
  }
}

bool TextureCache::RecreateTextureForHostChange(
    const TextureKey& key, uint64_t completed_submission_index) {
  auto it = textures_.find(key);
  if (it == textures_.end()) {
    return false;
  }
  Texture* texture = it->second.get();
  if (!texture || texture->surface_provider_refs ||
      texture->last_usage_submission_index() > completed_submission_index) {
    // Still in flight - try again later rather than destroying a bound image.
    return false;
  }
  // The texture may still be bound from an earlier submission with nothing
  // having overwritten the binding, same reasoning as the LRU eviction path.
  ResetTextureBindings();
  ForgetTextureLookup(key);
  textures_.erase(it);
  return true;
}

void TextureCache::BeginSubmission(uint64_t new_submission_index) {
  assert_true(new_submission_index > current_submission_index_);
  current_submission_index_ = new_submission_index;
  current_submission_time_ = xe::Clock::QueryHostUptimeMillis();
}

void TextureCache::BeginFrame() {
  // In case there was a failure to create something in the previous frame, make
  // sure bindings are reset so a new attempt will surely be made if the texture
  // is requested again.
  ResetTextureBindings();
}

void TextureCache::MarkRangeAsResolved(uint32_t start_unscaled,
                                       uint32_t length_unscaled,
                                       bool resolution_scaled) {
  if (length_unscaled == 0) {
    return;
  }
  start_unscaled &= 0x1FFFFFFF;
  length_unscaled = std::min(length_unscaled, 0x20000000 - start_unscaled);
  NoteResolvedRange(start_unscaled, length_unscaled);

  if (IsDrawResolutionScaled()) {
    uint32_t page_first = start_unscaled >> 12;
    uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
    uint32_t block_first = page_first >> 5;
    uint32_t block_last = page_last >> 5;
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = block_first; i <= block_last; ++i) {
      uint32_t add_bits = UINT32_MAX;
      if (i == block_first) {
        add_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (i == block_last && (page_last & 31) != 31) {
        add_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (resolution_scaled) {
        scaled_resolve_pages_[i] |= add_bits;
        scaled_resolve_pages_l2_[i >> 6] |= UINT64_C(1) << (i & 63);
      } else {
        // Native resolve data is in shared memory.
        // Clear the same way the CPU write watch does.
        scaled_resolve_pages_[i] &= ~add_bits;
        if (!scaled_resolve_pages_[i]) {
          scaled_resolve_pages_l2_[i >> 6] &= ~(UINT64_C(1) << (i & 63));
        }
      }
    }
  }

  // Invalidate textures. Toggling individual textures between scaled and
  // unscaled also relies on invalidation through shared memory.
  shared_memory().RangeWrittenByGpu(start_unscaled, length_unscaled);
}

uint32_t TextureCache::GuestToHostSwizzle(uint32_t guest_swizzle,
                                          uint32_t host_format_swizzle) {
  uint32_t host_swizzle = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t guest_swizzle_component = (guest_swizzle >> (3 * i)) & 0b111;
    uint32_t host_swizzle_component;
    if (guest_swizzle_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      // Get rid of 6 and 7 values (to prevent host GPU errors if the game has
      // something broken) the simple way - by changing them to 4 (0) and 5 (1).
      host_swizzle_component = guest_swizzle_component & 0b101;
    } else {
      host_swizzle_component =
          (host_format_swizzle >> (3 * guest_swizzle_component)) & 0b111;
    }
    host_swizzle |= host_swizzle_component << (3 * i);
  }
  return host_swizzle;
}

void TextureCache::RequestTextures(uint32_t used_texture_mask) {
  const auto& regs = register_file();

  // Clear the aggregate flag, but invalidate only actually used outdated
  // bindings below to avoid resyncing all slots on unrelated texture updates.
  // Load first so the common case doesn't write the cache line on every draw.
  if (texture_became_outdated_.load(std::memory_order_relaxed)) {
    texture_became_outdated_.exchange(false, std::memory_order_acquire);
  }
  InvalidateUsedOutdatedBindings(used_texture_mask);

  // Update the texture keys and the textures.
  uint32_t bindings_changed = 0;
  uint32_t textures_remaining = used_texture_mask & ~texture_bindings_in_sync_;
  uint32_t index = 0;

  Texture* textures_to_load[64];  // max bits = 32, can be unsigned + signed
                                  // means max array size = 64
  uint32_t num_textures_to_load = 0;
  // Textures bound to multiple fetch constants are only loaded once
  // (Xendroid-Plus fc528340).
  auto queue_texture_to_load = [&](Texture* texture) {
    for (uint32_t i = 0; i < num_textures_to_load; ++i) {
      if (textures_to_load[i] == texture) {
        return;
      }
    }
    textures_to_load[num_textures_to_load++] = texture;
  };
  while (xe::bit_scan_forward(textures_remaining, &index)) {
    uint32_t index_bit = UINT32_C(1) << index;
    textures_remaining = xe::clear_lowest_bit(textures_remaining);
    TextureBinding& binding = texture_bindings_[index];
    xenos::xe_gpu_texture_fetch_t fetch = regs.GetTextureFetch(index);
    if (cvars::texture_fetch_constant_memo && binding.fetch_memo_valid &&
        !std::memcmp(&binding.fetch_memo, &fetch, sizeof(fetch))) {
      // Rewritten with the same value: the key and the derived binding state
      // are unchanged, only reload data if the guest memory became outdated
      // (exactly what the full path does for an unchanged key).
      texture_bindings_in_sync_ |= index_bit;
      if (binding.key.is_valid && IsBindingOutdatedForUse(binding)) {
        if (binding.texture != nullptr) {
          queue_texture_to_load(binding.texture);
        }
        if (binding.texture_signed != nullptr) {
          queue_texture_to_load(binding.texture_signed);
        }
      }
      continue;
    }
    TextureKey old_key = binding.key;
    uint32_t old_integer_scale_bits = binding.integer_scale_bits;
    uint8_t old_swizzled_signs = binding.swizzled_signs;
    const bool binding_was_outdated =
        old_key.is_valid && IsBindingOutdatedForUse(binding);
    BindingInfoFromFetchConstant(fetch, binding.key, &binding.swizzled_signs);
    texture_bindings_in_sync_ |= index_bit;
    if (!binding.key.is_valid) {
      // An invalid fetch constant still has a destination swizzle: its
      // constant components read as 0 or 1, the rest as the null texture's 0.
      // Halo 4's video shader takes the frame's opacity from the constant 1
      // of a fetch constant with no texture - 0 left the videos invisible.
      const uint32_t constant_swizzle = GuestToHostSwizzle(
          fetch.swizzle, xenos::XE_GPU_TEXTURE_SWIZZLE_0000);
      if (old_key.is_valid || binding.host_swizzle != constant_swizzle) {
        bindings_changed |= index_bit;
      }
      binding.Reset();
      binding.host_swizzle = constant_swizzle;
      continue;
    }
    uint32_t old_host_swizzle = binding.host_swizzle;
    binding.host_swizzle =
        GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(binding.key));
    binding.integer_scale_bits = GetIntegerScaleBits(
        fetch.format, fetch.num_format, fetch.swizzle, binding.swizzled_signs);

    // Check if need to load the unsigned and the signed versions of the texture
    // (if the format is emulated with different host bit representations for
    // signed and unsigned - otherwise only the unsigned one is loaded).
    bool key_changed = binding.key != old_key;
    bool any_sign_was_not_signed =
        texture_util::IsAnySignNotSigned(old_swizzled_signs);
    bool any_sign_was_signed =
        texture_util::IsAnySignSigned(old_swizzled_signs);
    bool any_sign_is_not_signed =
        texture_util::IsAnySignNotSigned(binding.swizzled_signs);
    bool any_sign_is_signed =
        texture_util::IsAnySignSigned(binding.swizzled_signs);
    if (key_changed || binding.integer_scale_bits != old_integer_scale_bits ||
        binding.host_swizzle != old_host_swizzle ||
        any_sign_is_not_signed != any_sign_was_not_signed ||
        any_sign_is_signed != any_sign_was_signed) {
      bindings_changed |= index_bit;
    }
    bool load_unsigned_data = false, load_signed_data = false;
    if (IsSignedVersionSeparateForFormat(binding.key)) {
      // Can reuse previously loaded unsigned/signed versions if the key is the
      // same and the texture was previously bound as unsigned/signed
      // respectively (checking the previous values of signedness rather than
      // binding.texture != nullptr and binding.texture_signed != nullptr also
      // prevents repeated attempts to load the texture if it has failed to
      // load).
      if (any_sign_is_not_signed) {
        if (key_changed || !any_sign_was_not_signed) {
          binding.texture = FindOrCreateTexture(binding.key);
          load_unsigned_data = true;
        } else if (binding_was_outdated && binding.texture != nullptr) {
          // Fetch constants unchanged but watched guest memory changed - force
          // a data upload against the same Texture*.
          load_unsigned_data = true;
        }
      } else {
        binding.texture = nullptr;
      }
      if (any_sign_is_signed) {
        if (key_changed || !any_sign_was_signed) {
          TextureKey signed_key = binding.key;
          signed_key.signed_separate = 1;
          binding.texture_signed = FindOrCreateTexture(signed_key);
          load_signed_data = true;
        } else if (binding_was_outdated && binding.texture_signed != nullptr) {
          load_signed_data = true;
        }
      } else {
        binding.texture_signed = nullptr;
      }
    } else {
      // Same resource for both unsigned and signed, but descriptor formats may
      // be different.
      if (key_changed) {
        binding.texture = FindOrCreateTexture(binding.key);
        load_unsigned_data = true;
      } else if (binding_was_outdated && binding.texture != nullptr) {
        load_unsigned_data = true;
      }
      binding.texture_signed = nullptr;
    }
    if (load_unsigned_data && binding.texture != nullptr) {
      queue_texture_to_load(binding.texture);
    }
    if (load_signed_data && binding.texture_signed != nullptr) {
      queue_texture_to_load(binding.texture_signed);
    }
    binding.fetch_memo = fetch;
    binding.fetch_memo_valid = true;
  }

  LoadTexturesData(textures_to_load, num_textures_to_load);

  if (bindings_changed) {
    UpdateTextureBindingsImpl(bindings_changed);
  }

  if (trace_writer_ && trace_writer_->is_open()) {
    TraceWriteBoundTextures(used_texture_mask);
  }
}

void TextureCache::TraceWriteBoundTextures(uint32_t texture_mask) {
  if (!trace_writer_ || !trace_writer_->is_open()) {
    return;
  }
  uint32_t index;
  while (xe::bit_scan_forward(texture_mask, &index)) {
    texture_mask = xe::clear_lowest_bit(texture_mask);
    const TextureBinding& binding = texture_bindings_[index];
    if (!binding.key.is_valid) {
      continue;
    }
    for (const Texture* texture : {binding.texture, binding.texture_signed}) {
      if (!texture || texture->key().scaled_resolve) {
        continue;
      }
      // Record what a reload of the texture would read. The loaders take
      // their source from the shared memory buffer: for pages the GPU wrote
      // (resolves, and memexport output - Black Ops moves texture data that
      // way) that copy is in the trace's initial download and the guest RAM
      // behind it is stale; for every other page the buffer is uploaded from
      // guest RAM, which is recorded here. trace_gpu_texture_ram_always
      // records guest RAM for every texture not resolved to recently, to
      // compare the two sources.
      auto recently_resolved = [this](uint32_t start, uint32_t length) {
        for (const auto& range : resolved_ranges_) {
          if (range.second && start < range.first + range.second &&
              range.first < start + length) {
            return true;
          }
        }
        return false;
      };
      auto in_gpu_copy = [&](uint32_t start, uint32_t length) {
        return cvars::trace_gpu_texture_ram_always
                   ? recently_resolved(start, length)
                   : shared_memory().IsRangeGpuWritten(start, length);
      };
      uint32_t base_size = texture->GetGuestBaseSize();
      uint32_t base_address = texture->key().base_page << 12;
      shared_memory().PrepareForCpuAccess(base_address, base_size);
      if (base_size && texture->key().base_page &&
          !in_gpu_copy(base_address, base_size)) {
        trace_writer_->WriteMemoryReadCached(base_address, base_size);
      }
      uint32_t mips_size = texture->GetGuestMipsSize();
      uint32_t mips_address = texture->key().mip_page << 12;
      shared_memory().PrepareForCpuAccess(mips_address, mips_size);
      if (mips_size && texture->key().mip_page &&
          !in_gpu_copy(mips_address, mips_size)) {
        trace_writer_->WriteMemoryReadCached(mips_address, mips_size);
      }
      // Diagnostic, same fields as the Vulkan [TEXLOAD] line, to compare the
      // guest bytes recorded here with the ones a replay loads.
      uint64_t log_key = (uint64_t(texture->key().base_page) << 32) |
                         texture->key().mip_page;
      if (trace_logged_textures_.emplace(log_key, true).second) {
        uint32_t source_address = base_size ? base_address : mips_address;
        uint32_t source_size = base_size ? base_size : mips_size;
        XELOGI("[TEXTRACE] base=0x{:08X} mip=0x{:08X} {}x{} fmt={} size={} "
               "hash={:016X} gpu_written={}",
               base_address, mips_address, texture->key().GetWidth(),
               texture->key().GetHeight(), uint32_t(texture->key().format),
               source_size,
               XXH3_64bits(shared_memory()
                               .guest_memory()
                               .TranslatePhysical<const uint8_t*>(
                                   source_address),
                           source_size),
               shared_memory().IsRangeGpuWritten(source_address, source_size)
                   ? 1
                   : 0);
      }
      if (mips_size &&
          !shared_memory().IsRangeGpuWritten(mips_address, mips_size)) {
        trace_writer_->WriteMemoryReadCached(mips_address, mips_size);
      }
    }
  }
}

void TextureCache::OnRenderPassBegin(uint64_t serial) {
  current_render_pass_serial_ = serial;
}

void TextureCache::MarkTexturesUsedInRenderPass(uint32_t used_texture_mask) {
  uint32_t index;
  while (xe::bit_scan_forward(used_texture_mask, &index)) {
    used_texture_mask = xe::clear_lowest_bit(used_texture_mask);
    const TextureBinding& binding = texture_bindings_[index];
    if (binding.texture) {
      binding.texture->set_bound_render_pass_serial(
          current_render_pass_serial_);
    }
    if (binding.texture_signed) {
      binding.texture_signed->set_bound_render_pass_serial(
          current_render_pass_serial_);
    }
  }
}

bool TextureCache::AnyUsedTextureRequestWorkPending(
    uint32_t used_texture_mask) const {
  if (!used_texture_mask) {
    return false;
  }
  // Any used slot that is out of sync needs work.
  if (used_texture_mask & ~texture_bindings_in_sync_) {
    return true;
  }
  // Any in-sync slot whose backing texture data is outdated also needs work.
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (binding.key.is_valid && IsBindingOutdatedForUse(binding)) {
      return true;
    }
  }
  return false;
}

bool TextureCache::IsBindingOutdatedForUse(
    const TextureBinding& binding) const {
  auto is_texture_outdated = [](const Texture* texture) {
    return texture && (texture->base_outdated_lockless() ||
                       texture->mips_outdated_lockless());
  };
  return is_texture_outdated(binding.texture) ||
         is_texture_outdated(binding.texture_signed);
}

// Clears the in-sync bit for used slots whose backing texture data is stale so
// the main RequestTextures loop reprocesses them (re-binding the same Texture*
// with fresh data uploaded via LoadTexturesData). Only used-and-outdated slots
// are touched; non-used and clean slots keep their cached state.
void TextureCache::ForceReloadBindings(uint32_t mask) {
  auto global_lock = global_critical_region_.Acquire();
  uint32_t index;
  while (xe::bit_scan_forward(mask, &index)) {
    mask = xe::clear_lowest_bit(mask);
    TextureBinding& binding = texture_bindings_[index];
    if (binding.texture) binding.texture->ForceOutdated();
    if (binding.texture_signed) binding.texture_signed->ForceOutdated();
    texture_bindings_in_sync_ &= ~(UINT32_C(1) << index);
  }
}

void TextureCache::LogVertexTextureFetches(uint32_t mask, Memory& memory) {
  static std::mutex log_mutex;
  static std::unordered_set<uint64_t> seen;
  std::lock_guard<std::mutex> lock(log_mutex);
  static uint32_t ext_logs = 0;
  const RegisterFile& regs = register_file();
  uint32_t index;
  while (xe::bit_scan_forward(mask, &index)) {
    mask = xe::clear_lowest_bit(mask);
    xenos::xe_gpu_texture_fetch_t f = regs.GetTextureFetch(index);
    if (!f.tiled && f.format == xenos::TextureFormat::k_16_16_16_16_EXPAND) {
      uint32_t base = f.base_address << 12;
      uint32_t span = (f.pitch << 5) * (f.size_2d.height + 1) * 8;
      const uint8_t* bp = memory.TranslatePhysical<const uint8_t*>(base);
      uint64_t hsh = 1469598103934665603ull;
      for (uint32_t i = 0; i < span; ++i) hsh = (hsh ^ bp[i]) * 1099511628211ull;
      if (vs_race_records_.size() < 256)
        vs_race_records_.push_back({base, span, hsh});
      // Raw dumps of the bone palette for offline decoding: 6 samples, 40
      // draws apart, 256 bytes per log line.
      // Each distinct base is dumped twice (first sight and ~200 draws later).
      static uint32_t dump_draws = 0, dumps = 0;
      static std::unordered_map<uint32_t, uint32_t> dumped;  // base -> draw
      ++dump_draws;
      auto dit = dumped.find(base);
      bool do_dump = false;
      if (dumps < 12) {
        if (dit == dumped.end()) {
          dumped[base] = dump_draws;
          do_dump = true;
        } else if (dit->second && dump_draws - dit->second >= 200) {
          dit->second = 0;
          do_dump = true;
        }
      }
      if (do_dump) {
        ++dumps;
        auto c = [&](uint32_t n) {
          return regs[XE_GPU_REG_SHADER_CONSTANT_000_X + n];
        };
        XELOGI("BONEDUMP begin n={} base=0x{:08X} w={} h={} pitch={} span={} "
               "tf={} dw0={:08X} dw1={:08X} dw2={:08X} dw3={:08X} dw4={:08X} "
               "dw5={:08X} c118={:08X} {:08X} {:08X} {:08X} c119={:08X} "
               "{:08X} {:08X} {:08X} c255={:08X} {:08X}",
               dumps, base, f.size_2d.width + 1, f.size_2d.height + 1,
               f.pitch << 5, span, index, f.dword_0, f.dword_1, f.dword_2,
               f.dword_3, f.dword_4, f.dword_5, c(472), c(473), c(474),
               c(475), c(476), c(477), c(478), c(479), c(1020), c(1021));
        // Vertex bytes read by the skinning shader (vf0, stride 7, dword 6):
        // per-component histograms to see which palette rows/bones are used.
        {
          xenos::xe_gpu_vertex_fetch_t vf = regs.GetVertexFetch(95);  // "vf0"
          const uint32_t* vp = memory.TranslatePhysical<const uint32_t*>(
              vf.address << 2);
          uint32_t verts = vf.size / 7;
          uint32_t hist[4][256] = {};
          for (uint32_t v = 0; v < verts; ++v) {
            uint32_t w = xenos::GpuSwap(vp[v * 7 + 6], vf.endian);
            for (uint32_t k = 0; k < 4; ++k) ++hist[k][(w >> (8 * k)) & 0xFF];
          }
          for (uint32_t k = 0; k < 4; ++k) {
            std::string hs;
            for (uint32_t i = 0; i < 256; ++i) {
              if (hist[k][i]) hs += fmt::format(" {}:{}", i, hist[k][i]);
            }
            XELOGI("BONEVTX {} vb=0x{:08X} endian={} verts={} comp{}{}", dumps,
                   vf.address << 2, uint32_t(vf.endian), verts, k, hs);
          }
        }
        static const char kHex[] = "0123456789ABCDEF";
        std::string line;
        for (uint32_t off = 0; off < span; off += 256) {
          line.clear();
          for (uint32_t i = off; i < std::min(span, off + 256); ++i) {
            line.push_back(kHex[bp[i] >> 4]);
            line.push_back(kHex[bp[i] & 15]);
          }
          XELOGI("BONEDUMP {} {:05X} {}", dumps, off, line);
        }
      }
    }
    // Xenos halves have no inf/NaN: exponent 31 is a normal number up to
    // 131008, but a host SFLOAT image reads it as inf/NaN.
    if (ext_logs < 40 && !f.tiled && f.dimension == xenos::DataDimension::k2DOrStacked &&
        (f.format == xenos::TextureFormat::k_16_16_16_16_EXPAND ||
         f.format == xenos::TextureFormat::k_16_16_16_16_FLOAT)) {
      uint32_t w = f.size_2d.width + 1, h = f.size_2d.height + 1;
      uint32_t pitch_texels = f.pitch << 5;
      const uint8_t* p = memory.TranslatePhysical<const uint8_t*>(
          f.base_address << 12);
      uint32_t ext = 0, total = 0, first_word = 0;
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w * 4; ++x) {
          const uint8_t* e = p + (size_t(y) * pitch_texels * 4 + x) * 2;
          // endian 1 = 8-in-16, i.e. big-endian halves.
          uint16_t half = uint16_t((e[0] << 8) | e[1]);
          ++total;
          if (((half >> 10) & 0x1F) == 0x1F) {
            if (!ext) first_word = half | ((y * w * 4 + x) << 16);
            ++ext;
          }
        }
      }
      if (ext) {
        ++ext_logs;
        XELOGI("VS texture tf{} fmt={} base=0x{:08X} {}x{}: {} of {} halves "
               "have exponent 31 (inf/NaN on host), first=0x{:04X} at {}",
               index, uint32_t(f.format), f.base_address << 12, w, h, ext,
               total, first_word & 0xFFFF, first_word >> 16);
      }
    }
    if (seen.size() >= 64) continue;
    uint64_t key = (uint64_t(f.dword_1) << 32) ^ f.dword_0 ^
                   (uint64_t(f.dword_3) << 17) ^ (uint64_t(index) << 58);
    if (!seen.insert(key).second) continue;
    {
      uint32_t base = f.base_address << 12;
      uint32_t span = (f.pitch << 5) * (f.size_2d.height + 1) * 8;
      bool ever_known = false;
      bool ever = shared_memory().IsRangeEverGpuWritten(base, span, &ever_known);
      XELOGI("VS texture tf{} base=0x{:08X} span={} gpu_written_now={} "
             "ever_gpu_written={} (history={})",
             index, base, span, shared_memory().IsRangeGpuWritten(base, span),
             ever, ever_known);
    }
    XELOGI(
        "VS texture tf{}: fmt={} {}x{} dim={} tiled={} endian={} signs={}{}{}{} "
        "numfmt={} expadj={} swz={:03X} clamp={}/{} mag={} min={} mip={} "
        "aniso={} nearest_policy={} base=0x{:08X} pitch={} packed={} "
        "dwords={:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
        index, uint32_t(f.format), f.size_2d.width + 1, f.size_2d.height + 1,
        uint32_t(f.dimension), f.tiled, uint32_t(f.endianness),
        uint32_t(f.sign_x), uint32_t(f.sign_y), uint32_t(f.sign_z),
        uint32_t(f.sign_w), f.num_format, f.exp_adjust, f.swizzle,
        uint32_t(f.clamp_x), uint32_t(f.clamp_y), uint32_t(f.mag_filter),
        uint32_t(f.min_filter), uint32_t(f.mip_filter),
        uint32_t(f.aniso_filter), f.nearest_clamp_policy,
        f.base_address << 12, f.pitch, f.packed_mips, f.dword_0, f.dword_1,
        f.dword_2, f.dword_3, f.dword_4, f.dword_5);
  }
}

void TextureCache::CheckVsTextureRewrites(Memory& memory) {
  static uint64_t frames = 0, draws = 0, changed = 0, changed_frames = 0;
  ++frames;
  uint64_t changed_now = 0;
  for (const auto& r : vs_race_records_) {
    const uint8_t* bp = memory.TranslatePhysical<const uint8_t*>(r.base);
    uint64_t hsh = 1469598103934665603ull;
    for (uint32_t i = 0; i < r.span; ++i) hsh = (hsh ^ bp[i]) * 1099511628211ull;
    ++draws;
    if (hsh != r.hash) ++changed_now;
  }
  changed += changed_now;
  if (changed_now) ++changed_frames;
  vs_race_records_.clear();
  if ((frames & 63) == 0) {
    XELOGI("VS bone race: frames={} draws={} changed_after_draw={} "
           "frames_with_change={}",
           frames, draws, changed, changed_frames);
  }
}

void TextureCache::InvalidateUsedOutdatedBindings(uint32_t used_texture_mask) {
  uint32_t used_in_sync = used_texture_mask & texture_bindings_in_sync_;
  uint32_t index = 0;
  while (xe::bit_scan_forward(used_in_sync, &index)) {
    uint32_t index_bit = UINT32_C(1) << index;
    used_in_sync = xe::clear_lowest_bit(used_in_sync);
    const TextureBinding& binding = texture_bindings_[index];
    if (IsBindingOutdatedForUse(binding)) {
      texture_bindings_in_sync_ &= ~index_bit;
    }
  }
}

const char* TextureCache::TextureKey::GetLogDimensionName(
    xenos::DataDimension dimension) {
  switch (dimension) {
    case xenos::DataDimension::k1D:
      return "1D";
    case xenos::DataDimension::k2DOrStacked:
      return "2D";
    case xenos::DataDimension::k3D:
      return "3D";
    case xenos::DataDimension::kCube:
      return "cube";
    default:
      assert_unhandled_case(dimension);
      return "unknown";
  }
}

void TextureCache::TextureKey::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}), mips at 0x{:08X}",
      action, tiled ? "tiled" : "linear", scaled_resolve ? "scaled " : "",
      GetWidth(), GetHeight(), GetDepthOrArraySize(), GetLogDimensionName(),
      FormatInfo::GetName(format), mip_max_level + 1, packed_mips ? "" : "un",
      mip_max_level != 0 ? "s" : "", base_page << 12, pitch << 5,
      mip_page << 12);
}

void TextureCache::Texture::LogAction(const char* action) const {
  XELOGGPU(
      "{} {} {}{}x{}x{} {} {} texture with {} {}packed mip level{}, "
      "base at 0x{:08X} (pitch {}, size 0x{:08X}), mips at 0x{:08X} (size "
      "0x{:08X})",
      action, key_.tiled ? "tiled" : "linear",
      key_.scaled_resolve ? "scaled " : "", key_.GetWidth(), key_.GetHeight(),
      key_.GetDepthOrArraySize(), key_.GetLogDimensionName(),
      FormatInfo::GetName(key_.format), key_.mip_max_level + 1,
      key_.packed_mips ? "" : "un", key_.mip_max_level != 0 ? "s" : "",
      key_.base_page << 12, key_.pitch << 5, GetGuestBaseSize(),
      key_.mip_page << 12, GetGuestMipsSize());
}

// The texture must be in the recent usage list. Place it in front now because
// after creation, the texture will likely be used immediately, and it should
// not be destroyed immediately after creation if dropping of old textures is
// performed somehow. The list is maintained by the Texture, not the
// TextureCache itself (unlike the `textures_` container).
TextureCache::Texture::Texture(TextureCache& texture_cache,
                               const TextureKey& key, bool track_usage)
    : texture_cache_(texture_cache),
      key_(key),
      guest_layout_(key.GetGuestLayout()),
      last_usage_submission_index_(texture_cache.current_submission_index_),
      last_usage_time_(texture_cache.current_submission_time_),
      used_previous_(track_usage ? texture_cache.texture_used_last_ : nullptr),
      used_next_(nullptr),
      in_usage_list_(track_usage) {
  if (track_usage) {
    if (texture_cache.texture_used_last_) {
      texture_cache.texture_used_last_->used_next_ = this;
    } else {
      texture_cache.texture_used_first_ = this;
    }
    texture_cache.texture_used_last_ = this;
  }

  // Never try to upload data that doesn't exist.
  base_outdated_ = guest_layout().base.level_data_extent_bytes != 0;
  mips_outdated_ = guest_layout().mips_total_extent_bytes != 0;
}

TextureCache::Texture::~Texture() {
  if (eager_reload_pending_) {
    auto& pending = texture_cache_.eager_reload_pending_;
    pending.erase(std::remove(pending.begin(), pending.end(), this),
                  pending.end());
  }
  {
    // A watch fired by a guest thread unlinks its range and clears the handle
    // under the global lock, so check the handles under it too, or a stale
    // range would be unlinked twice, corrupting the watch free lists (xenia-edge
    // aa94c6a28f: Need for Speed: Most Wanted crashed on textures evicted on
    // the GPU thread while guest threads fired their watches).
    auto global_lock = xe::global_critical_region::Acquire();
    if (mips_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(mips_watch_handle_);
    }
    if (base_watch_handle_) {
      texture_cache().shared_memory().UnwatchMemoryRange(base_watch_handle_);
    }
  }

  // Only remove from usage list if we were added to it (track_usage=true).
  if (in_usage_list_) {
    if (used_previous_) {
      used_previous_->used_next_ = used_next_;
    } else {
      texture_cache_.texture_used_first_ = used_next_;
    }
    if (used_next_) {
      used_next_->used_previous_ = used_previous_;
    } else {
      texture_cache_.texture_used_last_ = used_previous_;
    }
  }

  texture_cache_.UpdateTexturesTotalHostMemoryUsage(0, host_memory_usage_);
  ++texture_cache_.stat_textures_destroyed_;
  texture_cache_.stat_textures_destroyed_bytes_ += host_memory_usage_;
}

bool TextureCache::Texture::IsContentComparable(
    [[maybe_unused]] const global_unique_lock_type& global_lock,
    bool is_mips) const {
  assert_true(global_lock.owns_lock());
  return !key_.scaled_resolve && content_[is_mips].loaded &&
         !texture_cache_.shared_memory().IsAnyOfRangeGpuWritten(
             (is_mips ? key_.mip_page : key_.base_page) << 12,
             is_mips ? GetGuestMipsSize() : GetGuestBaseSize());
}

bool TextureCache::Texture::PrepareContentLoad(bool is_mips, bool comparable) {
  ContentState& content = content_[is_mips];
  content.is_hash_pending = false;
  content.is_unchanged = false;
  content.load_row_first = content.load_row_count = 0;
  uint32_t address = (is_mips ? key_.mip_page : key_.base_page) << 12;
  uint32_t size = is_mips ? GetGuestMipsSize() : GetGuestBaseSize();
  SharedMemory& shared_memory = texture_cache_.shared_memory();
  if (!is_mips && cvars::texture_reload_skip_unchanged &&
      !texture_cache_.IsDrawResolutionScaled()) {
    const uint32_t row_count = GetLoadableRowCount();
    if (row_count) {
      return PrepareContentLoadByRows(row_count);
    }
  }
  if (!comparable || !cvars::texture_reload_skip_unchanged) {
    content.is_hash_valid = false;
    return true;
  }
  // What the GPU has written isn't in the guest memory to compare.
  if (shared_memory.WasRangeWrittenByGpuSince(content.gpu_write_count, address,
                                              size) ||
      (texture_cache_.IsDrawResolutionScaled() &&
       texture_cache_.IsRangeScaledResolved(address, size))) {
    content.is_hash_valid = false;
    return true;
  }
  if (!content.are_runs_built) {
    GetContentRuns(is_mips, content.runs);
    content.are_runs_built = true;
  }
  if (content.runs.empty()) {
    content.is_hash_valid = false;
    return true;
  }
  const uint8_t* data =
      shared_memory.memory().TranslatePhysical<const uint8_t*>(address);
  uint64_t hash = 0;
  for (const std::pair<uint32_t, uint32_t>& run : content.runs) {
    hash = XXH3_64bits_withSeed(data + run.first, run.second, hash);
  }
  if (content.is_hash_valid && content.hash == hash) {
    content.is_unchanged = true;
    ++texture_cache_.stat_reloads_unchanged_;
    texture_cache_.stat_reloads_unchanged_bytes_ += size;
    return false;
  }
  content.is_hash_valid = false;
  // The load reads the copy of the pages made before the hashing. The hash is
  // of that copy only if nothing has been written since, which the range still
  // being valid tells.
  auto global_lock = texture_cache_.global_critical_region_.Acquire();
  if (shared_memory.IsRangeValid(address, xe::align(size, UINT32_C(16)))) {
    content.hash_pending = hash;
    content.is_hash_pending = true;
  }
  return true;
}

bool TextureCache::Texture::PrepareContentLoadByRows(uint32_t row_count) {
  ContentState& content = content_[0];
  SharedMemory& shared_memory = texture_cache_.shared_memory();
  const uint32_t address = key_.base_page << 12;
  const uint32_t row_pitch = guest_layout_.base.row_pitch_bytes;
  const uint32_t row_bytes =
      key_.GetWidth() * FormatInfo::Get(key_.format)->bytes_per_block();
  const uint8_t* data =
      shared_memory.memory().TranslatePhysical<const uint8_t*>(address);
  const bool rows_valid = content.loaded && content.is_hash_valid &&
                          content.row_hashes.size() == row_count;
  // What the GPU has written isn't in the guest memory to compare, 0 for it.
  content.row_hashes_pending.assign(row_count, 1);
  {
    auto global_lock = texture_cache_.global_critical_region_.Acquire();
    for (uint32_t row = 0; row < row_count; ++row) {
      if (shared_memory.IsAnyOfRangeGpuWritten(address + row_pitch * row,
                                               row_bytes)) {
        content.row_hashes_pending[row] = 0;
      }
    }
  }
  uint32_t changed_first = row_count, changed_last = 0, gpu_rows = 0;
  uint32_t changed_exact = 0;
  for (uint32_t row = 0; row < row_count; ++row) {
    uint64_t& row_hash = content.row_hashes_pending[row];
    bool changed;
    if (row_hash) {
      row_hash = XXH3_64bits(data + size_t(row_pitch) * row, row_bytes) | 1;
      changed = !rows_valid || content.row_hashes[row] != row_hash;
    } else {
      ++gpu_rows;
      changed = !rows_valid || content.row_hashes[row] ||
                shared_memory.WasRangeWrittenByGpuSince(
                    content.gpu_write_count, address + row_pitch * row,
                    row_bytes);
    }
    if (changed) {
      changed_first = std::min(changed_first, row);
      changed_last = row;
      ++changed_exact;
    }
  }
  const bool any_changed = changed_first < row_count;
  const uint32_t changed_count =
      any_changed ? changed_last - changed_first + 1 : 0;
  texture_cache_.stat_reload_rows_total_ += row_count;
  texture_cache_.stat_reload_rows_loaded_ += changed_count;
  texture_cache_.stat_reload_rows_gpu_ += gpu_rows;
  texture_cache_.stat_reload_rows_changed_ += changed_exact;
  if (!(++texture_cache_.stat_reloads_by_rows_ & 2047)) {
    XELOGI("TexRows: {} reloads, {} of {} rows loaded, {} changed, {} written by "
           "the GPU",
           texture_cache_.stat_reloads_by_rows_,
           texture_cache_.stat_reload_rows_loaded_,
           texture_cache_.stat_reload_rows_total_,
           texture_cache_.stat_reload_rows_changed_,
           texture_cache_.stat_reload_rows_gpu_);
  }
  if (!any_changed) {
    content.is_unchanged = true;
    ++texture_cache_.stat_reloads_unchanged_;
    texture_cache_.stat_reloads_unchanged_bytes_ += GetGuestBaseSize();
    return false;
  }
  if (rows_valid) {
    content.load_row_first = changed_first;
    content.load_row_count = changed_count;
  }
  content.is_hash_valid = false;
  // As for the whole texture, the hashes are of the copy the load reads only if
  // nothing has been written since.
  auto global_lock = texture_cache_.global_critical_region_.Acquire();
  if (shared_memory.IsRangeValid(address,
                                 xe::align(GetGuestBaseSize(), UINT32_C(16)))) {
    content.hash_pending = 0;
    content.is_hash_pending = true;
  }
  return true;
}

uint32_t TextureCache::Texture::GetLoadableRowCount() const {
  // Below this a whole load costs nothing.
  constexpr uint32_t kMinSizeBytes = UINT32_C(1) << 18;
  const FormatInfo* format_info = FormatInfo::Get(key_.format);
  if (!cvars::texture_reload_changed_rows || key_.tiled ||
      key_.scaled_resolve || key_.mip_max_level || !key_.base_page ||
      !guest_layout_.packed_level ||
      key_.dimension == xenos::DataDimension::k3D || force_load_3d_tiling_ ||
      key_.GetDepthOrArraySize() != 1 || format_info->block_width != 1 ||
      format_info->block_height != 1 || GetGuestBaseSize() < kMinSizeBytes) {
    return 0;
  }
  const uint32_t rows = key_.GetHeight();
  const uint32_t row_bytes = key_.GetWidth() * format_info->bytes_per_block();
  const uint32_t row_pitch = guest_layout_.base.row_pitch_bytes;
  if (rows < 4 || row_pitch < row_bytes ||
      uint64_t(row_pitch) * (rows - 1) + row_bytes > GetGuestBaseSize()) {
    return 0;
  }
  return rows;
}

void TextureCache::Texture::GetContentRuns(bool is_mips,
                                           ContentRuns& runs_out) const {
  runs_out.clear();
  bool is_3d = key_.dimension == xenos::DataDimension::k3D;
  if (key_.tiled && (is_3d || force_load_3d_tiling_)) {
    return;
  }
  // The blocks the load shaders read, at the same addresses.
  const FormatInfo* format_info = FormatInfo::Get(key_.format);
  uint32_t bytes_per_block = format_info->bytes_per_block();
  uint32_t bytes_per_block_log2 = xe::log2_floor(bytes_per_block);
  uint32_t depth_or_array_size = key_.GetDepthOrArraySize();
  uint32_t depth = is_3d ? depth_or_array_size : 1;
  uint32_t array_size = is_3d ? 1 : depth_or_array_size;
  uint32_t level_packed = guest_layout_.packed_level;
  uint32_t level_first = is_mips ? std::min(UINT32_C(1), level_packed) : 0;
  uint32_t level_last =
      is_mips ? std::min(uint32_t(key_.mip_max_level), level_packed) : 0;
  uint32_t size = is_mips ? GetGuestMipsSize() : GetGuestBaseSize();
  auto add_run = [&](uint32_t offset, uint32_t length) {
    if (offset < size) {
      runs_out.emplace_back(offset, std::min(length, size - offset));
    }
  };
  // Tiles not all within a level are gathered block by block. The texels are
  // not compared if that makes too many runs.
  constexpr size_t kMaxRunsToMerge = size_t(1) << 16;
  for (uint32_t level = level_first; level <= level_last; ++level) {
    const texture_util::TextureGuestLayout::Level& level_layout =
        is_mips ? guest_layout_.mips[level] : guest_layout_.base;
    uint32_t width_blocks, height_blocks, level_depth;
    if (level == level_packed) {
      // The whole packed mip tail.
      width_blocks = level_layout.x_extent_blocks;
      height_blocks = level_layout.y_extent_blocks;
      level_depth = level_layout.z_extent;
    } else {
      width_blocks = (std::max(key_.GetWidth() >> level, UINT32_C(1)) +
                      (format_info->block_width - 1)) /
                     format_info->block_width;
      height_blocks = (std::max(key_.GetHeight() >> level, UINT32_C(1)) +
                       (format_info->block_height - 1)) /
                      format_info->block_height;
      level_depth = std::max(depth >> level, UINT32_C(1));
    }
    uint32_t pitch_blocks =
        level_layout.row_pitch_bytes >> bytes_per_block_log2;
    uint32_t slice_offset =
        is_mips ? guest_layout_.mip_offsets_bytes[level] : 0;
    for (uint32_t slice = 0; slice < array_size; ++slice) {
      if (!key_.tiled) {
        for (uint32_t z = 0; z < level_depth; ++z) {
          for (uint32_t y = 0; y < height_blocks; ++y) {
            add_run(slice_offset +
                        (((y + level_layout.z_slice_stride_block_rows * z) *
                          pitch_blocks)
                         << bytes_per_block_log2),
                    width_blocks << bytes_per_block_log2);
          }
          if (runs_out.size() > kMaxRunsToMerge) {
            runs_out = ContentRuns();
            return;
          }
        }
      } else {
        uint32_t pitch_tiles =
            xe::align(pitch_blocks, xenos::kTextureTileWidthHeight) >> 5;
        for (uint32_t tile_y = 0; tile_y < height_blocks; tile_y += 32) {
          for (uint32_t tile_x = 0; tile_x < width_blocks; tile_x += 32) {
            // A whole 32x32 tile of blocks of at least 4 bytes is contiguous.
            if (bytes_per_block_log2 >= 2 && tile_x + 32 <= width_blocks &&
                tile_y + 32 <= height_blocks) {
              add_run(
                  slice_offset + (((tile_x >> 5) + (tile_y >> 5) * pitch_tiles)
                                  << (bytes_per_block_log2 + 10)),
                  UINT32_C(1024) << bytes_per_block_log2);
              continue;
            }
            uint32_t tile_right = std::min(tile_x + 32, width_blocks);
            uint32_t tile_bottom = std::min(tile_y + 32, height_blocks);
            for (uint32_t y = tile_y; y < tile_bottom; ++y) {
              for (uint32_t x = tile_x; x < tile_right; ++x) {
                add_run(slice_offset + uint32_t(texture_util::GetTiledOffset2D(
                                           int32_t(x), int32_t(y), pitch_blocks,
                                           bytes_per_block_log2)),
                        bytes_per_block);
              }
            }
          }
          if (runs_out.size() > kMaxRunsToMerge) {
            runs_out = ContentRuns();
            return;
          }
        }
      }
      slice_offset += level_layout.array_slice_stride_bytes;
    }
  }
  std::sort(runs_out.begin(), runs_out.end());
  size_t run_count = 0;
  for (const std::pair<uint32_t, uint32_t>& run : runs_out) {
    if (run_count) {
      std::pair<uint32_t, uint32_t>& run_last = runs_out[run_count - 1];
      if (run_last.first + run_last.second >= run.first) {
        run_last.second =
            std::max(run_last.second, run.first + run.second - run_last.first);
        continue;
      }
    }
    runs_out[run_count++] = run;
  }
  runs_out.resize(run_count);
  runs_out.shrink_to_fit();
}

bool TextureCache::Texture::MakeUpToDateAndWatch(
    const global_unique_lock_type& global_lock, bool allow_surface) {
  SharedMemory& shared_memory = texture_cache().shared_memory();
  const bool watch_base = base_outdated_;
  const bool watch_mips = mips_outdated_;
  assert_true(global_lock.owns_lock());
  if (watch_base &&
      !shared_memory.IsRangeValid(
          key().base_page << 12, xe::align(GetGuestBaseSize(), UINT32_C(16))) &&
      !(allow_surface && shared_memory.IsRangeValidInSurface(
          key().base_page << 12, xe::align(GetGuestBaseSize(), UINT32_C(16))))) {
    content_[0].is_hash_pending = content_[0].is_unchanged = false;
    content_[1].is_hash_pending = content_[1].is_unchanged = false;
    return false;
  }
  if (watch_mips &&
      !shared_memory.IsRangeValid(
          key().mip_page << 12, xe::align(GetGuestMipsSize(), UINT32_C(16)))) {
    content_[0].is_hash_pending = content_[0].is_unchanged = false;
    content_[1].is_hash_pending = content_[1].is_unchanged = false;
    return false;
  }

  // A pending hash is of the texels the load read. Data that came from anywhere
  // else, such as a resolve, has no hash.
  for (uint32_t i = 0; i < 2; ++i) {
    if (!(i ? watch_mips : watch_base)) {
      continue;
    }
    ContentState& content = content_[i];
    content.loaded = true;
    content.gpu_write_count = shared_memory.gpu_write_count();
    if (content.is_hash_pending) {
      content.hash = content.hash_pending;
      content.row_hashes.swap(content.row_hashes_pending);
      content.is_hash_valid = true;
    } else if (!content.is_unchanged) {
      content.is_hash_valid = false;
    }
    content.is_hash_pending = false;
    content.is_unchanged = false;
  }

  if (watch_base) {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = false;
    if (base_watch_handle_) shared_memory.UnwatchMemoryRange(base_watch_handle_);
    base_watch_handle_ = shared_memory.WatchMemoryRange(
        key().base_page << 12, GetGuestBaseSize(), TextureCache::WatchCallback,
        this, nullptr, 0);
  }
  if (watch_mips) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = false;
    mips_watch_handle_ = shared_memory.WatchMemoryRange(
        key().mip_page << 12, GetGuestMipsSize(), TextureCache::WatchCallback,
        this, nullptr, 1);
  }
  return true;
}

bool TextureCache::Texture::MakePartUpToDateAndWatch(
    const global_unique_lock_type& global_lock, bool mips) {
  assert_true(global_lock.owns_lock());
  SharedMemory& shared_memory = texture_cache().shared_memory();
  if (mips) {
    if (!mips_outdated_) return true;
    if (!GetGuestMipsSize() ||
        !shared_memory.IsRangeValid(
            key().mip_page << 12, xe::align(GetGuestMipsSize(), UINT32_C(16)))) {
      return false;
    }
    mips_outdated_ = false;
    mips_watch_handle_ = shared_memory.WatchMemoryRange(
        key().mip_page << 12, GetGuestMipsSize(), TextureCache::WatchCallback,
        this, nullptr, 1);
    return true;
  }
  if (!base_outdated_) return true;
  if (!GetGuestBaseSize() ||
      !shared_memory.IsRangeValid(
          key().base_page << 12, xe::align(GetGuestBaseSize(), UINT32_C(16)))) {
    return false;
  }
  base_outdated_ = false;
  if (base_watch_handle_) shared_memory.UnwatchMemoryRange(base_watch_handle_);
  base_watch_handle_ = shared_memory.WatchMemoryRange(
      key().base_page << 12, GetGuestBaseSize(), TextureCache::WatchCallback,
      this, nullptr, 0);
  return true;
}

void TextureCache::Texture::MarkAsUsed() {
  // Textures not in usage tracking (track_usage=false) should not be linked.
  if (!in_usage_list_) {
    return;
  }
  assert_true(last_usage_submission_index_ <=
              texture_cache_.current_submission_index_);
  // This is called very frequently, don't relink unless needed for caching.
  if (last_usage_submission_index_ >=
      texture_cache_.current_submission_index_) {
    return;
  }
  last_usage_submission_index_ = texture_cache_.current_submission_index_;
  last_usage_time_ = texture_cache_.current_submission_time_;
  if (used_next_ == nullptr) {
    // Already the most recently used.
    return;
  }
  if (used_previous_ != nullptr) {
    used_previous_->used_next_ = used_next_;
  } else {
    texture_cache_.texture_used_first_ = used_next_;
  }
  used_next_->used_previous_ = used_previous_;
  used_previous_ = texture_cache_.texture_used_last_;
  used_next_ = nullptr;
  texture_cache_.texture_used_last_->used_next_ = this;
  texture_cache_.texture_used_last_ = this;
}

void TextureCache::Texture::WatchCallback(
    [[maybe_unused]] const global_unique_lock_type& global_lock, bool is_mip) {
  if (is_mip) {
    assert_not_zero(GetGuestMipsSize());
    mips_outdated_ = true;
    mips_watch_handle_ = nullptr;
  } else {
    assert_not_zero(GetGuestBaseSize());
    base_outdated_ = true;
    base_watch_handle_ = nullptr;
    ++base_invalidation_epoch_;
  }
}

void TextureCache::Texture::WatchOutdatedBase(
    const global_unique_lock_type& global_lock) {
  assert_true(global_lock.owns_lock());
  if (!base_outdated_ || base_watch_handle_ || !GetGuestBaseSize()) return;
  base_watch_handle_ = texture_cache().shared_memory().WatchMemoryRange(
      key().base_page << 12, GetGuestBaseSize(), TextureCache::WatchCallback,
      this, nullptr, 0);
}

void TextureCache::WatchCallback(const global_unique_lock_type& global_lock,
                                 void* context, void* data, uint64_t argument,
                                 bool invalidated_by_gpu) {
  Texture& texture = *static_cast<Texture*>(context);
  if (cvars::log_texture_invalidation_callers && texture.loaded_once() &&
      (argument != 0 ||
       uint64_t(texture.key().GetWidth()) * texture.key().GetHeight() >=
           (UINT64_C(1) << 21))) {
    static uint32_t logged = 0;
    if (logged < cvars::log_texture_invalidation_callers) {
      ++logged;
      struct Trace { uintptr_t pcs[10]; int count = 0; } trace;
      _Unwind_Backtrace(
          [](_Unwind_Context* c, void* arg) -> _Unwind_Reason_Code {
            auto& t = *static_cast<Trace*>(arg);
            if (t.count >= 10) return _URC_END_OF_STACK;
            t.pcs[t.count++] = _Unwind_GetIP(c);
            return _URC_NO_REASON;
          },
          &trace);
      Dl_info info;
      const uintptr_t base =
          dladdr(reinterpret_cast<void*>(&TextureCache::WatchCallback), &info)
              ? reinterpret_cast<uintptr_t>(info.dli_fbase)
              : 0;
      std::string stack;
      for (int i = 1; i < trace.count; ++i) {
        stack += fmt::format("{:X}/", uint32_t(trace.pcs[i] - base));
      }
      XELOGI("TexInvalidate: {}x{} fmt {} base {:08X} mip {} gpu {} | {}",
             texture.key().GetWidth(), texture.key().GetHeight(),
             uint32_t(texture.key().format), texture.key().base_page << 12,
             uint32_t(argument != 0), uint32_t(invalidated_by_gpu), stack);
    }
  }
  texture.WatchCallback(global_lock, argument != 0);
  texture.set_last_invalidated_by_gpu(invalidated_by_gpu);
  TextureCache& texture_cache = texture.texture_cache();
  if (invalidated_by_gpu && cvars::eager_resolved_texture_reload &&
      texture.loaded_once() && !texture.eager_reload_pending() &&
      texture.last_usage_submission_index() + 2 >=
          texture_cache.current_submission_index_) {
    texture.set_eager_reload_pending(true);
    texture_cache.eager_reload_pending_.push_back(&texture);
  }
  texture.texture_cache().texture_became_outdated_.store(
      true, std::memory_order_release);
}

void TextureCache::DestroyAllTextures(bool from_destructor) {
  shared_memory_.PrepareForCpuAccess(0, SharedMemory::kBufferSize);
  // A GPU-completion callback can request a clear from inside materialization.
  // Keep the sources until the outer provider has completed; shutdown drains
  // all providers before cache destruction.
  for (const auto& entry : textures_)
    if (entry.second->surface_provider_refs) return;
  ResetTextureBindings(from_destructor);
  for (TextureLookupEntry& entry : texture_lookup_cache_) {
    entry.texture = nullptr;
  }
  textures_.clear();
  COUNT_profile_set("gpu/texture_cache/textures", 0);
}

TextureCache::Texture* TextureCache::FindOrCreateTexture(TextureKey key) {
  // Check if the texture is a scaled resolve texture.
  if (IsDrawResolutionScaled() && key.tiled &&
      IsScaledResolveSupportedForFormat(key)) {
    texture_util::TextureGuestLayout scaled_resolve_guest_layout =
        key.GetGuestLayout();
    if ((scaled_resolve_guest_layout.base.level_data_extent_bytes &&
         IsRangeScaledResolved(
             key.base_page << 12,
             scaled_resolve_guest_layout.base.level_data_extent_bytes)) ||
        (scaled_resolve_guest_layout.mips_total_extent_bytes &&
         IsRangeScaledResolved(
             key.mip_page << 12,
             scaled_resolve_guest_layout.mips_total_extent_bytes))) {
      key.scaled_resolve = 1;
      if (key.base_page &&
          scaled_resolve_guest_layout.base.level_data_extent_bytes) {
        // Diagnostic: a scaled texture over partly unresolved pages reads
        // scaled memory the resolves haven't written yet.
        uint32_t page_first = key.base_page;
        uint32_t page_count =
            (scaled_resolve_guest_layout.base.level_data_extent_bytes + 4095) >>
            12;
        uint32_t resolved = 0;
        {
          auto global_lock = global_critical_region_.Acquire();
          for (uint32_t i = 0; i < page_count; ++i) {
            uint32_t page = (page_first + i) & 0x1FFFF;
            resolved += (scaled_resolve_pages_[page >> 5] >> (page & 31)) & 1;
          }
        }
        static uint32_t partial_logged = 0;
        if (resolved != page_count && partial_logged < 200) {
          ++partial_logged;
          XELOGI(
              "[SCALEDPART] base=0x{:08X} {}x{} fmt={} resolved {}/{} pages",
              key.base_page << 12, key.GetWidth(), key.GetHeight(),
              uint32_t(key.format), resolved, page_count);
        }
      }
    }
  }

  // Try to find an existing texture.
  // TODO(Triang3l): Reuse a texture with mip_page unchanged, but base_page
  // previously 0, now not 0, to save memory - common case in streaming.
  TextureLookupEntry& lookup = texture_lookup_cache_[TextureLookupIndex(key)];
  if (lookup.texture && lookup.key == key) {
    return lookup.texture;
  }

  uint32_t host_width = key.GetWidth();
  uint32_t host_height = key.GetHeight();
  if (key.scaled_resolve) {
    host_width *= draw_resolution_scale_x();
    host_height *= draw_resolution_scale_y();
  }
  // With 3x resolution scaling, a 2D texture may become bigger than the
  // Direct3D 11 limit, and with 2x, a 3D one as well.
  // TODO(Triang3l): Skip mips on Vulkan in this case - the minimum requirement
  // there is 4096, which is below the Xenos maximum texture size of 8192.
  uint32_t max_host_width_height = GetMaxHostTextureWidthHeight(key.dimension);
  uint32_t max_host_depth_or_array_size =
      GetMaxHostTextureDepthOrArraySize(key.dimension);
  if (host_width > max_host_width_height ||
      host_height > max_host_width_height ||
      key.GetDepthOrArraySize() > max_host_depth_or_array_size) {
    return nullptr;
  }

  auto found_texture_it = textures_.find(key);
  if (found_texture_it != textures_.end()) {
    lookup.key = key;
    lookup.texture = found_texture_it->second.get();
    return lookup.texture;
  }

  // Create the texture and add it to the map.
  Texture* texture;
  {
    std::unique_ptr<Texture> new_texture = CreateTexture(key);
    if (!new_texture) {
      key.LogAction("Failed to create");
      return nullptr;
    }
    assert_true(new_texture->key() == key);
    texture =
        textures_.emplace(key, std::move(new_texture)).first->second.get();
  }
  lookup.key = key;
  lookup.texture = texture;
  COUNT_profile_set("gpu/texture_cache/textures", textures_.size());
  texture->LogAction("Created");
  ++stat_textures_created_;
  stat_textures_created_bytes_ += texture->GetHostMemoryUsage();
  cp_wait_stats::textures_created.fetch_add(1, std::memory_order_relaxed);
  cp_wait_stats::texture_bytes_created.fetch_add(
      texture->GetHostMemoryUsage(), std::memory_order_relaxed);
  if (cvars::log_texture_cache_churn && (++stat_churn_described_ & 63) == 1) {
    XELOGI(
        "TexChurn: created {} {}x{}x{} dim {} fmt {} mips {} base 0x{:08X} "
        "pitch {} mips 0x{:08X} signed {} {:.2f} MB (#{} of this kind)",
        key.tiled ? "tiled" : "linear", key.GetWidth(), key.GetHeight(),
        key.GetDepthOrArraySize(), key.GetLogDimensionName(),
        FormatInfo::GetName(key.format), key.mip_max_level + 1,
        key.base_page << 12, key.pitch << 5, key.mip_page << 12,
        uint32_t(key.signed_separate),
        double(texture->GetHostMemoryUsage()) / 1048576.0,
        stat_churn_described_);
  }
  return texture;
}

// Packs the integer scale the fetch shader reads from the system constant to
// undo the host sampler's normalization - the guest wants e.g. [0, 255], not
// [0, 1]. 6 bits per output component: bits 0:3 = width - 1, bit 4 = signed,
// bit 5 = unsigned-biased. The scale lands after swizzling, so each output lane
// walks the guest swizzle back to its source component's width; constant (0/1)
// lanes, gamma, and non-fixed formats have nothing to rescale and stay 0.
uint32_t TextureCache::GetIntegerScaleBits(xenos::TextureFormat guest_format,
                                           uint32_t num_format,
                                           uint32_t guest_swizzle,
                                           uint8_t swizzled_signs) {
  // num_format 0 is the normalized/fractional fetch - nothing to rescale.
  const FormatInfo& format_info = *FormatInfo::Get(guest_format);
  uint32_t scale_bits = 0;

  if (!num_format || !format_info.fixed) {
    return 0;
  }

  // Report what the guest asked for even when the scaling is disabled, so a
  // silent log does not get mistaken for "the title never sets num_format".
  {
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
      XELOGW(
          "Texture integer num_format requested for {} (swizzle {:#x}, signs "
          "{:#x}) - scaling {}",
          FormatInfo::GetName(format_info.format), guest_swizzle,
          swizzled_signs,
          cvars::texture_integer_num_format ? "applied" : "SUPPRESSED by cvar");
    }
  }
  if (!cvars::texture_integer_num_format) {
    return 0;
  }

  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t source_component = (guest_swizzle >> (i * 3)) & 0b111;
    if (source_component >= xenos::XE_GPU_TEXTURE_SWIZZLE_0) {
      continue;
    }

    xenos::TextureSign sign =
        xenos::TextureSign((swizzled_signs >> (i * 2)) & 0b11);

    uint8_t width = format_info.component_bits[source_component];
    if (!width || width > 16 || sign == xenos::TextureSign::kGamma) {
      continue;
    }

    uint32_t component_scale = uint32_t(width - 1);
    if (sign == xenos::TextureSign::kSigned) {
      component_scale |= UINT32_C(1) << 4;
      // Unsigned-biased: halve the scaled value and apply an extra offset.
    } else if (sign == xenos::TextureSign::kUnsignedBiased) {
      component_scale |= UINT32_C(1) << 5;
    }

    scale_bits |= component_scale << (i * 6);
  }

  return scale_bits;
}

// Diagnostics for textures reloaded after their first load. Returns true if
// the reload must be skipped (debug_skip_texture_reloads).
bool TextureCache::TextureReloadDiagnostics(const TextureKey& key,
                                            bool loaded_once,
                                            bool base_outdated,
                                            bool mips_outdated) {
  if (!loaded_once) {
    return false;
  }
  static uint32_t logged = 0;
  if (logged < cvars::log_texture_reloads) {
    ++logged;
    XELOGI(
        "TexReload #{}: {} {}x{}x{} fmt {} mips {} base 0x{:08X} mips 0x{:08X} "
        "pitch {} base_outdated {} mips_outdated {} scaled_resolve {}",
        logged, key.tiled ? "tiled" : "linear", key.GetWidth(),
        key.GetHeight(), key.GetDepthOrArraySize(),
        FormatInfo::GetName(key.format), key.mip_max_level + 1,
        key.base_page << 12, key.mip_page << 12, key.pitch << 5,
        uint32_t(base_outdated), uint32_t(mips_outdated),
        uint32_t(key.scaled_resolve));
  }
  // Only the tiled 32bpp textures (the resolved frame copies), so the game
  // keeps working while the reload cost is measured.
  return cvars::debug_skip_texture_reloads && key.tiled &&
         key.format == xenos::TextureFormat::k_8_8_8_8 &&
         key.GetWidth() >= 640 && key.GetHeight() >= 360;
}

void TextureCache::LoadTexturesData(Texture** textures, uint32_t n_textures) {
  assert_true(n_textures <= 64);
  if (n_textures < 2) {
    if (!n_textures) {
      return;
    } else {
      LoadTextureData(*textures[0]);
      return;
    }
  }

  // Lockless pre-check: count how many textures appear outdated.
  // If none appear outdated, skip the lock entirely.
  uint32_t likely_outdated = 0;
  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* current = textures[i];
    if (current->base_outdated_lockless() ||
        current->mips_outdated_lockless()) {
      ++likely_outdated;
    }
  }
  if (likely_outdated == 0) {
    // All textures appear up-to-date, skip lock acquisition
    return;
  }

  uint64_t index_base_outdated = 0;
  uint64_t index_mips_outdated = 0;
  uint64_t index_base_comparable = 0;
  uint64_t index_mips_comparable = 0;
  uint32_t nkept = 0;
  {
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = 0; i < n_textures; ++i) {
      Texture* current = textures[i];

      auto base_outdated = current->base_outdated(global_lock);
      auto mips_outdated = current->mips_outdated(global_lock);

      index_base_outdated |= static_cast<uint64_t>(base_outdated) << i;
      index_mips_outdated |= static_cast<uint64_t>(mips_outdated) << i;
      index_base_comparable |=
          static_cast<uint64_t>(
              base_outdated && current->IsContentComparable(global_lock, false))
          << i;
      index_mips_comparable |=
          static_cast<uint64_t>(mips_outdated &&
                                current->IsContentComparable(global_lock, true))
          << i;
      if (!base_outdated && !mips_outdated) {
        textures[i] = nullptr;

      } else {
        nkept++;
      }
    }
  }

  if (nkept == 0) {
    return;
  }

  for (uint32_t i = 0; i < n_textures; ++i) {
    Texture* p_texture = textures[i];
    if (!p_texture) {
      continue;
    }
    textures[i] = nullptr;
    Texture& texture = *p_texture;

    TextureKey texture_key = texture.key();
    // Implementation may load multiple blocks at once via accesses of up to 128
    // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
    // if the texture is small (especially if it's linear), the last blocks
    // won't be cut off (hosts may return 0, 0, 0, 0 for the whole
    // R32G32B32A32_UINT access for the non-16-aligned tail even if 1...15 bytes
    // are actually provided for it).

    // Request uploading of the texture data to the shared memory.
    // This is also necessary when resolution scaling is used - the texture
    // cache relies on shared memory for invalidation of both unscaled and
    // scaled textures. Plus a texture may be unscaled partially, when only a
    // portion of its pages is invalidated, in this case we'll need the texture
    // from the shared memory to load the unscaled parts.
    // TODO(Triang3l): Load unscaled parts.
    OnTextureDataRequest(texture, (index_base_outdated & (1ULL << i)) != 0,
                         (index_mips_outdated & (1ULL << i)) != 0);
    std::pair<uint32_t, uint32_t> input_ranges[2];
    uint32_t input_count = 0;
    if (index_base_outdated & (1ULL << i)) {
      input_ranges[input_count++] = {texture_key.base_page << 12,
          xe::align(texture.GetGuestBaseSize(), UINT32_C(16))};
    }
    if (index_mips_outdated & (1ULL << i)) {
      input_ranges[input_count++] = {texture_key.mip_page << 12,
          xe::align(texture.GetGuestMipsSize(), UINT32_C(16))};
    }
    if (!shared_memory().RequestRanges(input_ranges, input_count)) continue;
    if (texture_key.scaled_resolve) {
      // Make sure all the scaled resolve memory is resident and accessible from
      // the shader, including any possible padding that hasn't yet been touched
      // by an actual resolve, but is still included in the texture size, so the
      // GPU won't be trying to access unmapped memory.
      if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                              texture.GetGuestBaseSize(), 4)) {
        continue;
      }
      if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                              texture.GetGuestMipsSize(), 4)) {
        continue;
      }
    }

    // Actually load the texture data.
    if (!TextureReloadDiagnostics(texture_key, texture.loaded_once(),
                                    (index_base_outdated & (1ULL << i)) != 0,
                                    (index_mips_outdated & (1ULL << i)) != 0)) {
      // Load only what has changed.
      const bool load_base =
          (index_base_outdated & (1ULL << i)) != 0 &&
          texture.PrepareContentLoad(
              false, (index_base_comparable & (1ULL << i)) != 0);
      const bool load_mips =
          (index_mips_outdated & (1ULL << i)) != 0 &&
          texture.PrepareContentLoad(
              true, (index_mips_comparable & (1ULL << i)) != 0);
      if ((load_base || load_mips) &&
          !LoadTextureDataFromResidentMemoryImpl(texture, load_base,
                                                 load_mips)) {
        continue;
      }
      texture.set_loaded_once();
    }

    // reque for makeuptodatandwatch
    textures[i] = &texture;
  }
  {
    auto crit = global_critical_region_.Acquire();

    for (uint32_t i = 0; i < n_textures; ++i) {
      auto texture = textures[i];
      if (!texture) {
        continue;
      }
      // Mark the ranges as uploaded and watch them. This is needed for scaled
      // resolves as well to detect when the CPU wants to reuse the memory for a
      // regular texture or a vertex buffer, and thus the scaled resolve version
      // is not up to date anymore.
      if (!texture->MakeUpToDateAndWatch(crit)) {
        continue;
      }

      texture->LogAction("Loaded");
    }
  }
}
bool TextureCache::LoadTextureData(Texture& texture, bool* loaded_out) {
  bool loaded_unused;
  bool& loaded = loaded_out ? *loaded_out : loaded_unused;
  loaded = true;
  // Lockless pre-check: if texture appears up-to-date, skip the lock.
  // This is safe because worst case is a false positive (we acquire lock
  // unnecessarily), never a false negative.
  if (!texture.base_outdated_lockless() && !texture.mips_outdated_lockless()) {
    return true;
  }

  // Check what needs to be uploaded.
  bool base_outdated, mips_outdated;
  bool base_comparable, mips_comparable;
  {
    auto global_lock = global_critical_region_.Acquire();
    base_outdated = texture.base_outdated(global_lock);
    mips_outdated = texture.mips_outdated(global_lock);
    base_comparable =
        base_outdated && texture.IsContentComparable(global_lock, false);
    mips_comparable =
        mips_outdated && texture.IsContentComparable(global_lock, true);
  }
  if (!base_outdated && !mips_outdated) {
    return true;
  }

  loaded = false;
  TextureKey texture_key = texture.key();

  // Implementation may load multiple blocks at once via accesses of up to 128
  // bits (R32G32B32A32_UINT), so aligning the size to this value to make sure
  // if the texture is small (especially if it's linear), the last blocks won't
  // be cut off (hosts may return 0, 0, 0, 0 for the whole R32G32B32A32_UINT
  // access for the non-16-aligned tail even if 1...15 bytes are actually
  // provided for it).

  OnTextureDataRequest(texture, base_outdated, mips_outdated);

  // Request uploading of the texture data to the shared memory.
  // This is also necessary when resolution scaling is used - the texture cache
  // relies on shared memory for invalidation of both unscaled and scaled
  // textures. Plus a texture may be unscaled partially, when only a portion of
  // its pages is invalidated, in this case we'll need the texture from the
  // shared memory to load the unscaled parts.
  // TODO(Triang3l): Load unscaled parts.
  std::pair<uint32_t, uint32_t> input_ranges[2];
  uint32_t input_count = 0;
  if (base_outdated) {
    input_ranges[input_count++] = {texture_key.base_page << 12,
        xe::align(texture.GetGuestBaseSize(), UINT32_C(16))};
  }
  if (mips_outdated) {
    input_ranges[input_count++] = {texture_key.mip_page << 12,
        xe::align(texture.GetGuestMipsSize(), UINT32_C(16))};
  }
  if (!shared_memory().RequestRanges(input_ranges, input_count)) return false;
  if (texture_key.scaled_resolve) {
    // Make sure all the scaled resolve memory is resident and accessible from
    // the shader, including any possible padding that hasn't yet been touched
    // by an actual resolve, but is still included in the texture size, so the
    // GPU won't be trying to access unmapped memory.
    if (!EnsureScaledResolveMemoryCommitted(texture_key.base_page << 12,
                                            texture.GetGuestBaseSize(), 4)) {
      return false;
    }
    if (!EnsureScaledResolveMemoryCommitted(texture_key.mip_page << 12,
                                            texture.GetGuestMipsSize(), 4)) {
      return false;
    }
  }

  // Actually load the texture data.
  if (!TextureReloadDiagnostics(texture_key, texture.loaded_once(),
                                  base_outdated, mips_outdated)) {
    // Load only what has changed.
    const bool load_base =
        base_outdated && texture.PrepareContentLoad(false, base_comparable);
    const bool load_mips =
        mips_outdated && texture.PrepareContentLoad(true, mips_comparable);
    if ((load_base || load_mips) &&
        !LoadTextureDataFromResidentMemoryImpl(texture, load_base,
                                               load_mips)) {
      return false;
    }
    texture.set_loaded_once();
  }

  loaded = true;

  // Mark the ranges as uploaded and watch them. This is needed for scaled
  // resolves as well to detect when the CPU wants to reuse the memory for a
  // regular texture or a vertex buffer, and thus the scaled resolve version is
  // not up to date anymore.
  if (!texture.MakeUpToDateAndWatch(global_critical_region_.Acquire())) {
    return false;
  }

  texture.LogAction("Loaded");

  return true;
}

void TextureCache::BindingInfoFromFetchConstant(
    const xenos::xe_gpu_texture_fetch_t& fetch, TextureKey& key_out,
    uint8_t* swizzled_signs_out) {
  // Reset the key and the signedness.
  key_out.MakeInvalid();
  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out =
        uint8_t(xenos::TextureSign::kUnsigned) * uint8_t(0b01010101);
  }

  switch (fetch.type) {
    case xenos::FetchConstantType::kTexture:
      break;
    case xenos::FetchConstantType::kInvalidTexture:
      if (cvars::gpu_allow_invalid_fetch_constants) {
        break;
      }
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "has \"invalid\" type! This is incorrect behavior, but you can try "
          "bypassing this by launching Xenia with "
          "--gpu_allow_invalid_fetch_constants=true.",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
    default:
      XELOGW(
          "Texture fetch constant ({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}) "
          "is completely invalid!",
          fetch.dword_0, fetch.dword_1, fetch.dword_2, fetch.dword_3,
          fetch.dword_4, fetch.dword_5);
      return;
  }

  uint32_t width_minus_1, height_minus_1, depth_or_array_size_minus_1;
  uint32_t base_page, mip_page, mip_max_level;
  texture_util::GetSubresourcesFromFetchConstant(
      fetch, &width_minus_1, &height_minus_1, &depth_or_array_size_minus_1,
      &base_page, &mip_page, nullptr, &mip_max_level);
  if (base_page == 0 && mip_page == 0) {
    // No texture data at all.
    return;
  }
  uint32_t pitch = fetch.pitch;
  if (fetch.dimension == xenos::DataDimension::k1D) {
    bool is_invalid_1d = false;
    // Handle wide 1D textures (> 8192 wide) by mapping them to a 2D grid.
    // The shader will convert 1D coordinates to 2D using the original width
    // from the fetch constant.
    if (width_minus_1 >= xenos::kTexture2DCubeMaxWidthHeight) {
      uint32_t total_width = width_minus_1 + 1;
      uint32_t row_width = xenos::kTexture2DCubeMaxWidthHeight;
      uint32_t num_rows = (total_width + row_width - 1) / row_width;
      num_rows = xenos::GetTexture1DWideRowCount(num_rows);
      width_minus_1 = row_width - 1;
      height_minus_1 = num_rows - 1;
      // Disable mipmaps for wide 1D textures. The shader's coordinate remapping
      // assumes base-level dimensions (num_rows), but at mip level N, the 2D
      // texture becomes (8192 >> N) x (num_rows >> N), which breaks the mapping
      // when num_rows >> N becomes 1 while the shader still expects multiple
      // rows. Mipmaps are rarely used with 1D lookup textures anyway.
      mip_max_level = 0;
      // The guest pitch is meaningless for a texture the guest believes is 1D
      // (the 9 bit field couldn't even express the line width, and it's 0 in
      // practice) - with it, every 8192-texel row was loaded from the first
      // row's memory, so data past the first 64 KB (with 8 bpp) was wrong.
      pitch = xenos::kTexture2DCubeMaxWidthHeight >> 5;
    }
    assert_false(fetch.tiled);
    if (fetch.tiled) {
      XELOGE(
          "1D texture has tiling enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    assert_false(fetch.packed_mips);
    if (fetch.packed_mips) {
      XELOGE(
          "1D texture has packed mips enabled in the fetch constant, but this "
          "appears to be completely wrong - ignoring! Report the game to Xenia "
          "developers");
      is_invalid_1d = true;
    }
    if (is_invalid_1d) {
      return;
    }
  }

  xenos::TextureFormat format = GetBaseFormat(fetch.format);

  key_out.base_page = base_page;
  key_out.mip_page = mip_page;
  key_out.dimension = fetch.dimension;
  key_out.width_minus_1 = width_minus_1;
  key_out.height_minus_1 = height_minus_1;
  key_out.depth_or_array_size_minus_1 = depth_or_array_size_minus_1;
  key_out.pitch = pitch;
  key_out.mip_max_level = mip_max_level;
  key_out.tiled = fetch.tiled;
  key_out.packed_mips = fetch.packed_mips;
  key_out.format = format;
  key_out.endianness = fetch.endianness;

  key_out.is_valid = 1;

  if (swizzled_signs_out != nullptr) {
    *swizzled_signs_out = texture_util::SwizzleSigns(fetch);
  }
}

void TextureCache::ResetTextureBindings(bool from_destructor) {
  uint32_t bindings_reset = 0;
  for (size_t i = 0; i < texture_bindings_.size(); ++i) {
    TextureBinding& binding = texture_bindings_[i];
    if (!binding.key.is_valid) {
      continue;
    }
    binding.Reset();
    bindings_reset |= UINT32_C(1) << i;
  }
  // Clear in-sync bits for all slots, including invalid-key ones: a slot
  // whose fetch constant was last seen producing an invalid key must still be
  // re-derived after a reset (e.g. trace playback restoring registers behind
  // WriteRegister's back), and with same-value fetch-constant writes no
  // longer dirtying bindings, this is the reset path's responsibility.
  texture_bindings_in_sync_ = 0;
  if (!from_destructor && bindings_reset) {
    UpdateTextureBindingsImpl(bindings_reset);
  }
}

void TextureCache::UpdateTexturesTotalHostMemoryUsage(uint64_t add,
                                                      uint64_t subtract) {
  textures_total_host_memory_usage_ =
      textures_total_host_memory_usage_ - subtract + add;
  COUNT_profile_set("gpu/texture_cache/total_host_memory_usage_mb",
                    uint32_t((textures_total_host_memory_usage_ +
                              ((UINT32_C(1) << 20) - 1)) >>
                             20));
}

bool TextureCache::IsRangeScaledResolved(uint32_t start_unscaled,
                                         uint32_t length_unscaled) {
  if (!IsDrawResolutionScaled()) {
    return false;
  }

  start_unscaled = std::min(start_unscaled, SharedMemory::kBufferSize);
  length_unscaled =
      std::min(length_unscaled, SharedMemory::kBufferSize - start_unscaled);
  if (!length_unscaled) {
    return false;
  }

  // Two-level check for faster rejection since resolve targets are usually
  // placed in relatively small and localized memory portions (confirmed by
  // testing - pretty much all times the deeper level was entered, the texture
  // was a resolve target).
  uint32_t page_first = start_unscaled >> 12;
  uint32_t page_last = (start_unscaled + length_unscaled - 1) >> 12;
  uint32_t block_first = page_first >> 5;
  uint32_t block_last = page_last >> 5;
  uint32_t l2_block_first = block_first >> 6;
  uint32_t l2_block_last = block_last >> 6;
  auto global_lock = global_critical_region_.Acquire();
  for (uint32_t i = l2_block_first; i <= l2_block_last; ++i) {
    uint64_t l2_block = scaled_resolve_pages_l2_[i];
    if (i == l2_block_first) {
      l2_block &= ~((UINT64_C(1) << (block_first & 63)) - 1);
    }
    if (i == l2_block_last && (block_last & 63) != 63) {
      l2_block &= (UINT64_C(1) << ((block_last & 63) + 1)) - 1;
    }
    uint32_t block_relative_index;
    while (xe::bit_scan_forward(l2_block, &block_relative_index)) {
      l2_block &= ~(UINT64_C(1) << block_relative_index);
      uint32_t block_index = (i << 6) + block_relative_index;
      uint32_t check_bits = UINT32_MAX;
      if (block_index == block_first) {
        check_bits &= ~((UINT32_C(1) << (page_first & 31)) - 1);
      }
      if (block_index == block_last && (page_last & 31) != 31) {
        check_bits &= (UINT32_C(1) << ((page_last & 31) + 1)) - 1;
      }
      if (scaled_resolve_pages_[block_index] & check_bits) {
        return true;
      }
    }
  }
  return false;
}

void TextureCache::ScaledResolveGlobalWatchCallbackThunk(
    const global_unique_lock_type& global_lock, void* context,
    uint32_t address_first, uint32_t address_last, bool invalidated_by_gpu) {
  TextureCache* texture_cache = reinterpret_cast<TextureCache*>(context);
  texture_cache->ScaledResolveGlobalWatchCallback(
      global_lock, address_first, address_last, invalidated_by_gpu);
}

void TextureCache::ScaledResolveGlobalWatchCallback(
    const global_unique_lock_type& global_lock, uint32_t address_first,
    uint32_t address_last, bool invalidated_by_gpu) {
  assert_true(IsDrawResolutionScaled());
  if (invalidated_by_gpu) {
    // Resolves themselves do exactly the opposite of what this should do.
    return;
  }
  // Mark scaled resolve ranges as non-scaled. Textures themselves will be
  // invalidated by their shared memory watches.
  uint32_t resolve_page_first = address_first >> 12;
  uint32_t resolve_page_last = address_last >> 12;
  uint32_t resolve_block_first = resolve_page_first >> 5;
  uint32_t resolve_block_last = resolve_page_last >> 5;
  uint32_t resolve_l2_block_first = resolve_block_first >> 6;
  uint32_t resolve_l2_block_last = resolve_block_last >> 6;
  for (uint32_t i = resolve_l2_block_first; i <= resolve_l2_block_last; ++i) {
    uint64_t resolve_l2_block = scaled_resolve_pages_l2_[i];
    // Pre-mask to only process blocks within the write range.
    if (i == resolve_l2_block_first) {
      resolve_l2_block &= ~((UINT64_C(1) << (resolve_block_first & 63)) - 1);
    }
    if (i == resolve_l2_block_last && (resolve_block_last & 63) != 63) {
      resolve_l2_block &= (UINT64_C(1) << ((resolve_block_last & 63) + 1)) - 1;
    }
    uint32_t resolve_block_relative_index;
    while (
        xe::bit_scan_forward(resolve_l2_block, &resolve_block_relative_index)) {
      resolve_l2_block &= ~(UINT64_C(1) << resolve_block_relative_index);
      uint32_t resolve_block_index = (i << 6) + resolve_block_relative_index;
      uint32_t resolve_keep_bits = 0;
      if (resolve_block_index == resolve_block_first) {
        resolve_keep_bits |= (UINT32_C(1) << (resolve_page_first & 31)) - 1;
      }
      if (resolve_block_index == resolve_block_last &&
          (resolve_page_last & 31) != 31) {
        resolve_keep_bits |=
            ~((UINT32_C(1) << ((resolve_page_last & 31) + 1)) - 1);
      }
      scaled_resolve_pages_[resolve_block_index] &= resolve_keep_bits;
      if (scaled_resolve_pages_[resolve_block_index] == 0) {
        scaled_resolve_pages_l2_[i] &=
            ~(UINT64_C(1) << resolve_block_relative_index);
      }
    }
  }
}

}  // namespace gpu
}  // namespace xe
