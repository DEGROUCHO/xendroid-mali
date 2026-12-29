/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/vulkan/vulkan_pipeline_cache.h"
#include "xenia/base/cp_wait_stats.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <set>

#if XE_PLATFORM_ANDROID || XE_PLATFORM_LINUX
#include <sys/resource.h>
#endif
#if defined(__ANDROID__)
#include <malloc.h>
#endif

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/shader_compile_counter.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/mapped_memory.h"
#include "xenia/base/profiling.h"
#include "xenia/base/xxhash.h"
#include "xenia/gpu/draw_util.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/pipeline_util.h"
#include "xenia/gpu/register_file.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/spirv_builder.h"
#include "xenia/gpu/spirv_builtin_geometry_shader.h"
#include "xenia/gpu/spirv_compatibility.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/gpu/vulkan/vulkan_compatibility.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/gpu/xenos.h"
#include "xenia/ui/vulkan/vulkan_util.h"

// Shader bytecode.
namespace shaders {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/adaptive_quad_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/adaptive_triangle_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/continuous_quad_1cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/continuous_quad_4cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/continuous_triangle_1cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/continuous_triangle_3cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/discrete_quad_1cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/discrete_quad_4cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/discrete_triangle_1cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/discrete_triangle_3cp_hs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/tessellation_adaptive_vs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/tessellation_indexed_vs.h"
// Placeholder pixel shader for pipeline hot-swap.
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/placeholder_ps.h"
// Ucode interpreter VS placeholder + its debug color pixel shader.
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/placeholder_color_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/ucode_interpreter_vs.h"
}  // namespace shaders

DECLARE_bool(log_vk_memory);

DEFINE_bool(force_depth_clamp, false,
            "Clamp depth instead of clipping at the near and far planes for "
            "every draw, not only those that disable clipping. A per-game fix "
            "(game_quirks): Spider-Man: Shattered Dimensions lost a band of "
            "the screen to black or duplicated geometry, Rise of the Tomb "
            "Raider its opening scene geometry. "
            "Needs the Vulkan depthClamp feature; a driver without it keeps "
            "clipping as before.",
            "GPU");
DEFINE_bool(vulkan_pipeline_cache_mapped_input, true,
            "Read the persistent driver pipeline cache from a read-only file "
            "mapping instead of duplicating it in the native heap. Release "
            "the input immediately after vkCreatePipelineCache, before "
            "precreating shader pipelines. Mapping failures use buffered IO.",
            "Vulkan");
DEFINE_bool(vulkan_pipeline_cache_hit_feedback, true,
            "On Vulkan 1.3, request whole-pipeline creation feedback and avoid "
            "re-saving the entire driver cache solely for pipelines already "
            "readily usable in that cache. Invalid/unavailable feedback and "
            "cache misses retain the normal persistence path.",
            "Vulkan");
DEFINE_bool(vulkan_pipeline_cache_split, true,
            "With pipeline_storage_precreate, use the persistent driver "
            "pipeline cache only to precreate the stored pipelines, then "
            "destroy it (it holds a copy of every binary the title ever "
            "compiled, ~200 MB of native heap for big titles). Pipelines "
            "compiled afterwards go to a small delta cache saved next to it, "
            "merged at the next start and folded into the base file when it "
            "grows.",
            "Vulkan");
DEFINE_bool(vulkan_release_shader_modules_after_precreate, true,
            "Once the stored pipelines are precreated, destroy the shader "
            "modules (the driver keeps a full SPIR-V copy in each) that can be "
            "rebuilt from their compressed SPIR-V; a later pipeline needing "
            "one rebuilds it.",
            "Vulkan");
DEFINE_bool(vulkan_shader_load_cache, true,
            "Look up IM_LOAD shaders in a content-verified direct-mapped cache "
            "(memcmp of the raw ucode) before hashing the whole ucode.",
            "GPU");
UPDATE_from_bool(vulkan_shader_load_cache, 2026, 10, 14, 22, false);

DEFINE_bool(
    pipeline_storage_precreate, true,
    "Create the pipelines described by previous runs when a title starts, so "
    "they do not compile mid-gameplay. Off still loads and reuses the stored "
    "shaders.",
    "GPU");

DEFINE_bool(vulkan_shader_storage_lazy, false,
            "With pipeline_storage_precreate=false, translate stored shader "
            "variants and create their Vulkan modules only when requested by "
            "the game. Keeps stored ucode, analysis and the driver cache.",
            "GPU");

DEFINE_int32(
    vulkan_pipeline_creation_threads, -1,
    "Number of threads used for graphics pipeline creation. -1 to calculate "
    "automatically (75% of logical CPU cores), a positive number to specify "
    "the number of threads explicitly (up to the number of logical CPU cores), "
    "0 to disable multithreaded pipeline creation.",
    "Vulkan");
DEFINE_bool(
    vulkan_async_skip_draws, true,
    "With asynchronous shader compilation: don't wait for pipeline creation "
    "at the submission boundary - draws whose pipeline hasn't finished "
    "compiling yet are dropped for that submission (brief pop-in of new "
    "objects instead of any wait). When false, the GPU thread waits at the "
    "end of each submission until every pipeline it recorded is ready, so no "
    "draw is ever lost.",
    "Vulkan");
UPDATE_from_bool(vulkan_async_skip_draws, 2026, 10, 5, 12, false);

DEFINE_bool(
    vulkan_placeholder_pipelines, false,
    "Asynchronous shader compilation async model (A/B). Default false: the "
    "fork's deferred-bind model - no placeholder is created, the pipeline slot "
    "stays VK_NULL_HANDLE, the command processor records a deferred bind of the "
    "stable slot pointer, and the submission boundary either waits for creation "
    "(vulkan_async_skip_draws=false) or drops the draws of still-unready "
    "pipelines at replay. Preferred because the skipped-draw pop-in is smoother "
    "than the jarring artifacts produced by the placeholder pipeline. When true, "
    "upstream xenia-edge's model is used instead: an immediate placeholder "
    "pipeline (no-op pixel shader, or a ucode-interpreter vertex shader) is "
    "created and hot-swapped for the real pipeline when it finishes compiling - "
    "the draw renders through the placeholder meanwhile. Both share the "
    "async_shader_compilation master switch and the creation threads.",
    "Vulkan");

DECLARE_bool(vulkan_fragment_shading_rate_dynamic);

DEFINE_bool(
    vulkan_dynamic_pipeline_state, true,
    "Use VK_EXT_extended_dynamic_state (and state 2/3 where available) to move "
    "cull/front-face/topology/depth/stencil/blend out of the baked pipeline "
    "key into dynamic state, collapsing pipeline permutations and reducing "
    "shader compilation stutter. Disable to fall back to fully static "
    "pipelines.",
    "Vulkan");

DECLARE_bool(vulkan_dynamic_rendering);
DECLARE_bool(spirv_disable_rounding_mode_rte);
DECLARE_bool(precise_interpolation);

DECLARE_bool(spirv_debug_ieee_multiply);

DECLARE_bool(vulkan_software_clip_planes);

namespace xe {
namespace gpu {
namespace vulkan {

namespace {
// log_vk_memory host memory accounting of the guest pipelines and the
// VkPipelineCache (nullptr - the driver's allocator - otherwise).
const VkAllocationCallbacks* kPipelineAllocator() {
  return ui::vulkan::VulkanDevice::host_allocation_callbacks(
      ui::vulkan::VulkanDevice::HostAllocationCategory::kGraphicsPipeline);
}
const VkAllocationCallbacks* kPipelineCacheAllocator() {
  return ui::vulkan::VulkanDevice::host_allocation_callbacks(
      ui::vulkan::VulkanDevice::HostAllocationCategory::kPipelineCache);
}
}  // namespace

VulkanPipelineCache::VulkanPipelineCache(
    VulkanCommandProcessor& command_processor,
    const RegisterFile& register_file,
    VulkanRenderTargetCache& render_target_cache,
    VkShaderStageFlags guest_shader_vertex_stages)
    : command_processor_(command_processor),
      register_file_(register_file),
      render_target_cache_(render_target_cache),
      guest_shader_vertex_stages_(guest_shader_vertex_stages),
      guest_shader_cache_(*this, register_file, render_target_cache) {}

VulkanPipelineCache::~VulkanPipelineCache() { Shutdown(); }

std::unique_ptr<SpirvShaderTranslator> VulkanPipelineCache::CreateTranslator()
    const {
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  bool edram_fragment_shader_interlock =
      render_target_cache_.GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;
  SpirvShaderTranslator::Features features(vulkan_device);
  // The command processor latched the mode when the GPU was initialized; the
  // cvar may differ when read later (a game quirk sets it as a game config
  // value, cleared and applied again when a title is loaded). Shaders for the
  // other set layout read descriptors the bound set doesn't have: GPU
  // translation faults (GROUP_ERROR_FATAL, GTA IV 29/10).
  features.bindless_textures = command_processor_.bindless_textures();
  features.bindless_nonuniform =
      features.bindless_nonuniform && features.bindless_textures;
  return std::make_unique<SpirvShaderTranslator>(
      features,
      render_target_cache_.msaa_2x_attachments_supported(),
      render_target_cache_.msaa_2x_no_attachments_supported(),
      edram_fragment_shader_interlock,
      render_target_cache_.draw_resolution_scale_x(),
      render_target_cache_.draw_resolution_scale_y());
}

bool VulkanPipelineCache::precise_interpolation_supported() const {
  // The translator gates emission on the device barycentric feature, so the
  // cvar is the only extra control here.
  return cvars::precise_interpolation;
}

bool VulkanPipelineCache::Initialize() {
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();

  // Cache device features for geometry shader creation.
  const SpirvShaderTranslator::Features features(vulkan_device);
  spirv_version_ = features.spirv_version;
  signed_zero_inf_nan_preserve_float32_ =
      features.signed_zero_inf_nan_preserve_float32;
  denorm_flush_to_zero_float32_ = features.denorm_flush_to_zero_float32;
  multiply_zero_nan_select_ = features.multiply_zero_nan_select;
  XELOGI("VulkanPipelineCache: multiply-by-zero emulation: {}",
         multiply_zero_nan_select_ ? "NaN select" : "operand test");
  XELOGI("VulkanPipelineCache: shader denormal flush-to-zero {}",
         denorm_flush_to_zero_float32_ ? "declared" : "not declared");
  rounding_mode_rte_float32_ = features.rounding_mode_rte_float32 &&
                               !cvars::spirv_disable_rounding_mode_rte;

  bool edram_fragment_shader_interlock =
      render_target_cache_.GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;

  // Resolve the extended-dynamic-state capabilities once. The fragment shader
  // interlock (FSI) render path configures depth / stencil / color blend in the
  // shader rather than via fixed-function state, so the dynamic state would
  // have no effect there - disable the feature entirely on that path so the
  // baked key and the dynamic emission can never disagree.
  {
    const ui::vulkan::VulkanDevice::Properties& device_properties =
        vulkan_device->properties();
    DynamicStateCapabilities& caps = dynamic_state_capabilities_;
    caps = DynamicStateCapabilities();
    // Compatibility rendering is the conservative path: state baked into
    // pipelines (correct on every driver) instead of extended dynamic state.
    if (cvars::vulkan_dynamic_pipeline_state &&
        !CompatibilityRendering() &&
        !edram_fragment_shader_interlock &&
        device_properties.extendedDynamicState) {
      caps.extended_dynamic_state = true;
      caps.depth_clamp_enable =
          device_properties.extendedDynamicState3DepthClampEnable;
      caps.polygon_mode = device_properties.extendedDynamicState3PolygonMode;
      caps.color_blend_enable =
          device_properties.extendedDynamicState3ColorBlendEnable;
      caps.color_blend_equation =
          device_properties.extendedDynamicState3ColorBlendEquation;
      caps.color_write_mask =
          device_properties.extendedDynamicState3ColorWriteMask;
      caps.primitive_topology_unrestricted =
          device_properties
              .extendedDynamicState3PrimitiveTopologyUnrestricted;
    }
    XELOGI("VulkanPipelineCache: extended dynamic state {}",
           caps.extended_dynamic_state ? "on" : "off");
    caps.fragment_shading_rate =
        cvars::vulkan_fragment_shading_rate_dynamic &&
        !CompatibilityRendering() &&
        !edram_fragment_shader_interlock &&
        vulkan_device->extensions().ext_KHR_fragment_shading_rate;
    if (cvars::vulkan_fragment_shading_rate_dynamic) {
      XELOGI("VulkanPipelineCache: dynamic fragment shading rate {}",
             caps.fragment_shading_rate ? "enabled" : "not available");
    }
  }

  if (!guest_shader_cache_.Initialize()) {
    return false;
  }

  if (edram_fragment_shader_interlock) {
    std::vector<uint8_t> depth_only_fragment_shader_code =
        guest_shader_cache_.translator().CreateDepthOnlyFragmentShader();
    depth_only_fragment_shader_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device,
        reinterpret_cast<const uint32_t*>(
            depth_only_fragment_shader_code.data()),
        depth_only_fragment_shader_code.size());
    if (depth_only_fragment_shader_ == VK_NULL_HANDLE) {
      XELOGE(
          "VulkanPipelineCache: Failed to create the depth/stencil-only "
          "fragment shader for the fragment shader interlock render backend "
          "implementation");
      return false;
    }
  }

  // Substitute fragment shaders for guest depth-only draws when in-PS float24
  // conversion is active - keep the depth buffer's encoding consistent with
  // PS-converted draws (matches the DXBC backend's
  // float24_{truncate,round}_ps).
  if (render_target_cache_.depth_float24_convert_in_pixel_shader()) {
    using DepthStencilMode =
        SpirvShaderTranslator::Modification::DepthStencilMode;
    auto build = [&](DepthStencilMode mode, VkShaderModule& out) -> bool {
      std::vector<uint8_t> code =
          guest_shader_cache_.translator().CreateDepthOnlyFragmentShader(mode);
      out = ui::vulkan::util::CreateShaderModule(
          vulkan_device, reinterpret_cast<const uint32_t*>(code.data()),
          code.size());
      return out != VK_NULL_HANDLE;
    };
    if (!build(DepthStencilMode::kFloat24Truncating,
               float24_truncate_fragment_shader_) ||
        !build(DepthStencilMode::kFloat24Rounding,
               float24_round_fragment_shader_)) {
      XELOGE(
          "VulkanPipelineCache: Failed to create the float24 substitute "
          "depth-only fragment shaders");
      return false;
    }
  }

  // Create tessellation shaders if tessellation is supported.
  if (vulkan_device->properties().tessellationShader) {
    // Vertex shaders for tessellation.
    tessellation_indexed_vs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::tessellation_indexed_vs,
        sizeof(shaders::tessellation_indexed_vs));
    tessellation_adaptive_vs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::tessellation_adaptive_vs,
        sizeof(shaders::tessellation_adaptive_vs));
    // Discrete mode hull shaders.
    discrete_triangle_1cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::discrete_triangle_1cp_hs,
        sizeof(shaders::discrete_triangle_1cp_hs));
    discrete_triangle_3cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::discrete_triangle_3cp_hs,
        sizeof(shaders::discrete_triangle_3cp_hs));
    discrete_quad_1cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::discrete_quad_1cp_hs,
        sizeof(shaders::discrete_quad_1cp_hs));
    discrete_quad_4cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::discrete_quad_4cp_hs,
        sizeof(shaders::discrete_quad_4cp_hs));
    // Continuous mode hull shaders.
    continuous_triangle_1cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::continuous_triangle_1cp_hs,
        sizeof(shaders::continuous_triangle_1cp_hs));
    continuous_triangle_3cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::continuous_triangle_3cp_hs,
        sizeof(shaders::continuous_triangle_3cp_hs));
    continuous_quad_1cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::continuous_quad_1cp_hs,
        sizeof(shaders::continuous_quad_1cp_hs));
    continuous_quad_4cp_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::continuous_quad_4cp_hs,
        sizeof(shaders::continuous_quad_4cp_hs));
    // Adaptive mode hull shaders.
    adaptive_triangle_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::adaptive_triangle_hs,
        sizeof(shaders::adaptive_triangle_hs));
    adaptive_quad_hs_ = ui::vulkan::util::CreateShaderModule(
        vulkan_device, shaders::adaptive_quad_hs,
        sizeof(shaders::adaptive_quad_hs));

    // Verify all tessellation shaders were created successfully.
    if (tessellation_indexed_vs_ == VK_NULL_HANDLE ||
        tessellation_adaptive_vs_ == VK_NULL_HANDLE ||
        discrete_triangle_1cp_hs_ == VK_NULL_HANDLE ||
        discrete_triangle_3cp_hs_ == VK_NULL_HANDLE ||
        discrete_quad_1cp_hs_ == VK_NULL_HANDLE ||
        discrete_quad_4cp_hs_ == VK_NULL_HANDLE ||
        continuous_triangle_1cp_hs_ == VK_NULL_HANDLE ||
        continuous_triangle_3cp_hs_ == VK_NULL_HANDLE ||
        continuous_quad_1cp_hs_ == VK_NULL_HANDLE ||
        continuous_quad_4cp_hs_ == VK_NULL_HANDLE ||
        adaptive_triangle_hs_ == VK_NULL_HANDLE ||
        adaptive_quad_hs_ == VK_NULL_HANDLE) {
      XELOGW(
          "VulkanPipelineCache: Failed to create one or more tessellation "
          "shaders - tessellation will not be available");
    }
  }

  // Create placeholder pixel shader for pipeline hot-swap (stutter reduction).
  placeholder_pixel_shader_ = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::placeholder_ps, sizeof(shaders::placeholder_ps));
  if (placeholder_pixel_shader_ == VK_NULL_HANDLE) {
    XELOGW(
        "VulkanPipelineCache: Failed to create placeholder pixel shader - "
        "pipeline hot-swap will not be available");
  }

  // Create the ucode interpreter VS placeholder (and its debug color PS). If it
  // fails, the interpreter is simply not used - the normal placeholder path
  // still applies.
  ucode_interpreter_vs_ = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::ucode_interpreter_vs,
      sizeof(shaders::ucode_interpreter_vs));
  if (ucode_interpreter_vs_ == VK_NULL_HANDLE) {
    XELOGW(
        "VulkanPipelineCache: Failed to create the ucode interpreter vertex "
        "shader - the VS interpreter placeholder will not be available");
  }
  placeholder_color_pixel_shader_ = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::placeholder_color_ps,
      sizeof(shaders::placeholder_color_ps));

  // Create Vulkan pipeline cache for faster pipeline creation.
  VkPipelineCacheCreateInfo pipeline_cache_create_info = {};
  pipeline_cache_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  if (vulkan_device->functions().vkCreatePipelineCache(
          vulkan_device->device(), &pipeline_cache_create_info,
          kPipelineCacheAllocator(), &vk_pipeline_cache_) != VK_SUCCESS) {
    XELOGW("VulkanPipelineCache: Failed to create pipeline cache");
    vk_pipeline_cache_ = VK_NULL_HANDLE;
  }

  uint32_t logical_processor_count = xe::threading::logical_processor_count();
  if (!logical_processor_count) {
    // Pick some reasonable amount if couldn't determine the number of cores.
    logical_processor_count = 6;
  }
  creation_completion_event_ =
      xe::threading::Event::CreateManualResetEvent(true);
  assert_not_null(creation_completion_event_);
  if (cvars::vulkan_pipeline_creation_threads != 0) {
    size_t creation_thread_count;
    if (cvars::vulkan_pipeline_creation_threads < 0) {
      creation_thread_count =
          std::max(logical_processor_count * 3 / 4, uint32_t(1));
    } else {
      creation_thread_count =
          std::min(uint32_t(cvars::vulkan_pipeline_creation_threads),
                   logical_processor_count);
    }
    creation_threads_shutdown_ = false;
    for (size_t i = 0; i < creation_thread_count; ++i) {
      std::unique_ptr<xe::threading::Thread> creation_thread =
          xe::threading::Thread::Create({}, [this]() { CreationThread(); });
      assert_not_null(creation_thread);
      creation_thread->set_name("Vulkan Pipelines");
      creation_threads_.push_back(std::move(creation_thread));
    }
  }

  return true;
}

void VulkanPipelineCache::Shutdown() {
  // Shut down shader storage first.
  ShutdownShaderStorage();

  // Shut down all threads, before destroying the pipelines since they may be
  // creating them.
  if (!creation_threads_.empty()) {
    {
      std::lock_guard<std::mutex> lock(creation_request_lock_);
      creation_threads_shutdown_ = true;
    }
    creation_request_cond_.notify_all();
    for (size_t i = 0; i < creation_threads_.size(); ++i) {
      xe::threading::Wait(creation_threads_[i].get(), false);
    }
    creation_threads_.clear();
  }
  // Clear any pending completion callback (may capture 'this') and reset
  // startup state.
  {
    std::lock_guard<std::mutex> lock(creation_request_lock_);
    creation_completion_callback_ = nullptr;
  }
  startup_loading_ = false;
  creation_completion_event_.reset();

  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Process any remaining deferred destructions (force destroy all since
  // device should be idle at shutdown).
  {
    std::lock_guard<std::mutex> lock(deferred_destroy_mutex_);
    for (const auto& pipeline_pair : deferred_destroy_pipelines_) {
      if (pipeline_pair.first != VK_NULL_HANDLE) {
        dfn.vkDestroyPipeline(device, pipeline_pair.first,
                              kPipelineAllocator());
      }
    }
    deferred_destroy_pipelines_.clear();
  }

  // Destroy all pipelines.
  last_pipeline_ = nullptr;
  for (const auto& pipeline_pair : pipelines_) {
    if (pipeline_pair.second.pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, pipeline_pair.second.pipeline,
                              kPipelineAllocator());
    }
  }
  pipelines_.clear();

  // Destroy the pipeline cache.
  JoinVkPipelineCacheSave();
  if (vk_pipeline_cache_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineCache(device, vk_pipeline_cache_,
                                kPipelineCacheAllocator());
    vk_pipeline_cache_ = VK_NULL_HANDLE;
  }
  if (vk_pipeline_cache_runtime_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineCache(device, vk_pipeline_cache_runtime_,
                                kPipelineCacheAllocator());
    vk_pipeline_cache_runtime_ = VK_NULL_HANDLE;
  }

  // Destroy all internal shaders.
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         depth_only_fragment_shader_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         float24_truncate_fragment_shader_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         float24_round_fragment_shader_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         placeholder_pixel_shader_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         ucode_interpreter_vs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         placeholder_color_pixel_shader_);
  // Destroy tessellation shaders.
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         tessellation_indexed_vs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         tessellation_adaptive_vs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         discrete_triangle_1cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         discrete_triangle_3cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         discrete_quad_1cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         discrete_quad_4cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         continuous_triangle_1cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         continuous_triangle_3cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         continuous_quad_1cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         continuous_quad_4cp_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         adaptive_triangle_hs_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyShaderModule, device,
                                         adaptive_quad_hs_);
  for (const auto& geometry_shader_pair : geometry_shaders_) {
    if (geometry_shader_pair.second != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, geometry_shader_pair.second, nullptr);
    }
  }
  geometry_shaders_.clear();

  // Destroy all translated shaders.
  shader_load_cache_.clear();
  for (auto it : shaders_) {
    delete it.second;
  }
  shaders_.clear();
  texture_binding_layout_map_.clear();
  texture_binding_layouts_.clear();

  // Shut down shader translation.
  guest_shader_cache_.Shutdown();
}

VulkanShader* VulkanPipelineCache::LoadShader(xenos::ShaderType shader_type,
                                              const uint32_t* host_address,
                                              uint32_t dword_count) {
  ShaderLoadCacheEntry* load_cache_entry = nullptr;
  if (cvars::vulkan_shader_load_cache && dword_count) {
    if (shader_load_cache_.empty()) {
      shader_load_cache_.resize(kShaderLoadCacheSize);
    }
    // Index by the size and a few raw dwords - position-independent, so
    // immediate loads from the ring buffer hit too. Exactness comes from the
    // full comparison below, not from the index.
    uint64_t key = uint64_t(dword_count) * 0x9E3779B97F4A7C15ull;
    key ^= host_address[0] * 0xC2B2AE3D27D4EB4Full;
    key ^= uint64_t(host_address[dword_count >> 1]) << 21;
    key ^= uint64_t(host_address[dword_count - 1]) * 0x165667B19E3779F9ull;
    key ^= key >> 29;
    load_cache_entry = &shader_load_cache_[key & (kShaderLoadCacheSize - 1)];
    if (load_cache_entry->shader &&
        load_cache_entry->raw_ucode.size() == dword_count &&
        !std::memcmp(load_cache_entry->raw_ucode.data(), host_address,
                     dword_count * sizeof(uint32_t))) {
      ++shader_load_cache_hits_;
      return load_cache_entry->shader;
    }
    ++shader_load_cache_misses_;
  }
  // Hash the input memory and lookup the shader.
  uint64_t data_hash =
      XXH3_64bits(host_address, dword_count * sizeof(uint32_t));
  auto it = shaders_.find(data_hash);
  if (it != shaders_.end()) {
    // Shader has been previously loaded.
    if (load_cache_entry) {
      load_cache_entry->shader = it->second;
      load_cache_entry->raw_ucode.assign(host_address,
                                         host_address + dword_count);
    }
    return it->second;
  }
  // Always create the shader and stash it away.
  // We need to track it even if it fails translation so we know not to try
  // again.
  VulkanShader* shader =
      new VulkanShader(command_processor_.GetVulkanDevice(), shader_type,
                       data_hash, host_address, dword_count);
  shaders_.emplace(data_hash, shader);
  if (load_cache_entry) {
    load_cache_entry->shader = shader;
    load_cache_entry->raw_ucode.assign(host_address, host_address + dword_count);
  }
  return shader;
}

SpirvShaderTranslator::Modification
VulkanPipelineCache::GetCurrentVertexShaderModification(
    const Shader& shader, Shader::HostVertexShaderType host_vertex_shader_type,
    uint32_t interpolator_mask, bool ps_param_gen_used) const {
  return SpirvShaderTranslator::Modification(
      guest_shader_cache_.GetVertexShaderModification(
          shader, host_vertex_shader_type, interpolator_mask,
          ps_param_gen_used));
}

SpirvShaderTranslator::Modification
VulkanPipelineCache::GetCurrentPixelShaderModification(
    const Shader& shader, uint32_t interpolator_mask, uint32_t param_gen_pos,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask, bool apply_polygon_offset_in_shader) const {
  return SpirvShaderTranslator::Modification(
      guest_shader_cache_.GetPixelShaderModification(
          shader, interpolator_mask, param_gen_pos, normalized_depth_control,
          normalized_color_mask, apply_polygon_offset_in_shader));
}

bool VulkanPipelineCache::EnsureShadersTranslated(
    VulkanShader::VulkanTranslation* vertex_shader,
    VulkanShader::VulkanTranslation* pixel_shader,
    SpirvShaderTranslator* translator) {
  // Edge flags are not supported yet (because polygon primitives are not).
  assert_true(register_file_.Get<reg::SQ_PROGRAM_CNTL>().vs_export_mode !=
                  xenos::VertexShaderExportMode::kPosition2VectorsEdge &&
              register_file_.Get<reg::SQ_PROGRAM_CNTL>().vs_export_mode !=
                  xenos::VertexShaderExportMode::kPosition2VectorsEdgeKill);
  assert_false(register_file_.Get<reg::SQ_PROGRAM_CNTL>().gen_index_vtx);
  // The shared translator is single-threaded, so background (creation-thread)
  // callers pass their own worker translator. Runtime translation always claims
  // the translation so it happens once even if draw and creation threads race
  // the same modification. The ucode interpreter defers translation entirely by
  // not calling this on the draw thread - the creation thread does it here.
  SpirvShaderTranslator& used_translator =
      translator ? *translator : guest_shader_cache_.translator();
  // A translation that failed was reported once: every later draw with it
  // just fails (no error line per draw).
  if (!vertex_shader->is_prepared() && vertex_shader->is_translated() &&
      !vertex_shader->is_valid()) {
    return false;
  }
  if (!vertex_shader->is_prepared()) {
    vertex_shader->shader().AnalyzeUcode(ucode_disasm_buffer_);
    if (!TranslateAnalyzedShader(used_translator, *vertex_shader,
                                 /*use_try_claim=*/true)) {
      XELOGE("Failed to translate the vertex shader!");
      return false;
    }
  }
  if (!vertex_shader->is_valid()) {
    // Translation attempted previously, but not valid.
    return false;
  }
  if (pixel_shader != nullptr) {
    if (!pixel_shader->is_prepared() && pixel_shader->is_translated() &&
        !pixel_shader->is_valid()) {
      return false;
    }
    if (!pixel_shader->is_prepared()) {
      pixel_shader->shader().AnalyzeUcode(ucode_disasm_buffer_);
      if (!TranslateAnalyzedShader(used_translator, *pixel_shader,
                                   /*use_try_claim=*/true)) {
        XELOGE("Failed to translate the pixel shader!");
        return false;
      }
    }
    if (!pixel_shader->is_valid()) {
      // Translation attempted previously, but not valid.
      return false;
    }
  }
  return true;
}

bool VulkanPipelineCache::CanCreatePipelineAsync(bool has_pixel_shader) const {
  return cvars::async_shader_compilation && !creation_threads_.empty() &&
         has_pixel_shader && placeholder_pixel_shader_ != VK_NULL_HANDLE;
}

const VulkanPipelineCache::PipelineLayoutProvider*
VulkanPipelineCache::GetGuestGraphicsPipelineLayout(
    const VulkanShader::VulkanTranslation* vertex_shader,
    const VulkanShader::VulkanTranslation* pixel_shader,
    bool* counts_complete_out) {
  // Binding counts come from translation. A shader whose bindings aren't ready
  // yet (being translated on a creation thread) reports 0 - reading its binding
  // vectors here would race the creation thread populating them. That yields
  // the minimal layout, and counts_complete_out reports false so the caller
  // can mark the layout for a later upgrade. bindings_ready() is monotonic, so
  // a false read can only under-report (never claim real counts it didn't
  // use).
  bool counts_complete = true;
  auto texture_count =
      [&counts_complete](
          const VulkanShader::VulkanTranslation* translation) -> size_t {
    const VulkanShader& shader =
        static_cast<const VulkanShader&>(translation->shader());
    if (!shader.bindings_ready()) {
      counts_complete = false;
      return 0;
    }
    return shader.GetTextureBindingsAfterTranslation().size();
  };
  auto sampler_count =
      [&counts_complete](
          const VulkanShader::VulkanTranslation* translation) -> size_t {
    const VulkanShader& shader =
        static_cast<const VulkanShader&>(translation->shader());
    if (!shader.bindings_ready()) {
      counts_complete = false;
      return 0;
    }
    return shader.GetSamplerBindingsAfterTranslation().size();
  };
  const PipelineLayoutProvider* layout = command_processor_.GetPipelineLayout(
      pixel_shader ? texture_count(pixel_shader) : 0,
      pixel_shader ? sampler_count(pixel_shader) : 0,
      texture_count(vertex_shader), sampler_count(vertex_shader));
  if (counts_complete_out) {
    *counts_complete_out = counts_complete;
  }
  return layout;
}

void VulkanPipelineCache::RefreshPipelineLayoutIfStale(
    Pipeline& pipeline, const VulkanShader::VulkanTranslation* vertex_shader,
    const VulkanShader::VulkanTranslation* pixel_shader) {
  if (!pipeline.pipeline_layout_stale.load(std::memory_order_acquire)) {
    return;
  }
  bool counts_complete;
  const PipelineLayoutProvider* layout =
      GetGuestGraphicsPipelineLayout(vertex_shader, pixel_shader,
                                     &counts_complete);
  if (layout && counts_complete) {
    // The creation job may store the same layout concurrently - the providers
    // are cached per count key, so both threads store an identical pointer.
    pipeline.pipeline_layout.store(layout, std::memory_order_release);
    pipeline.pipeline_layout_stale.store(false, std::memory_order_release);
  }
}

bool VulkanPipelineCache::ConfigurePipeline(
    VulkanShader::VulkanTranslation* vertex_shader,
    VulkanShader::VulkanTranslation* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    VulkanRenderTargetCache::RenderPassKey render_pass_key,
    bool use_interpreter, VulkanPipelineCache::Pipeline** pipeline_out) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  PipelineDescription description;
  if (!GetCurrentStateDescription(
          vertex_shader, pixel_shader, primitive_processing_result,
          normalized_depth_control, normalized_color_mask, render_pass_key,
          description)) {
    return false;
  }
  // Shader translation is first requested before RenderTargetCache::Update
  // so the command processor can collect sampler bindings. Apply the output
  // type marker here, after Update has selected this draw's actual pass key;
  // consulting last_update_render_pass_key() during that earlier translation
  // would observe the preceding draw and could mismatch this attachment.
  if (pixel_shader &&
      render_pass_key.color_rts_view_mode >=
          VulkanRenderTargetCache::kColorRTViewModeR32UintFirst &&
      render_pass_key.color_rts_view_mode <
          VulkanRenderTargetCache::kColorRTViewModeR32UintFirst +
              xenos::kMaxColorRenderTargets) {
    const uint32_t slot = render_pass_key.color_rts_view_mode -
                          VulkanRenderTargetCache::kColorRTViewModeR32UintFirst;
    if (pixel_shader->shader().writes_color_targets() &
        (uint32_t(1) << slot)) {
      SpirvShaderTranslator::Modification pixel_modification(
          description.pixel_shader_modification);
      pixel_modification.SetR32UintOutputSlot(slot);
      description.pixel_shader_modification = pixel_modification.value;
    }
  }
  // Device feature requirements (triangle fans, depth clamp, polygon mode, ...)
  // hinge on description fields that CanonicalizePipelineDescription normalizes
  // away when they are dynamic, so the post-canonicalization check inside
  // EnsurePipelineCreated would no longer see them. Validate against the real
  // (non-canonicalized) description here.
  const char* requirement_failure = "";
  if (!ArePipelineRequirementsMet(description, &requirement_failure)) {
    // The draws are dropped - name the missing capability once per shader
    // pair (ConfigurePipeline runs on the command processor thread only).
    static std::set<std::pair<uint64_t, uint64_t>> rejected_pairs;
    const uint64_t vs_hash = vertex_shader->shader().ucode_data_hash();
    const uint64_t ps_hash =
        pixel_shader ? pixel_shader->shader().ucode_data_hash() : 0;
    if (rejected_pairs.size() < 256 &&
        rejected_pairs.emplace(vs_hash, ps_hash).second) {
      const auto vm = SpirvShaderTranslator::Modification(
          description.vertex_shader_modification);
      const auto pm = SpirvShaderTranslator::Modification(
          description.pixel_shader_modification);
      XELOGW(
          "PipelineRejected: VS={:016X} PS={:016X}: {} | clip_planes={} "
          "cull={} vertex_kill_and={} vs_type={} vs_dyn_regs={} ps_dyn_regs={} "
          "topology={} geometry_shader={} polygon_mode={} depth_clamp={}",
          vs_hash, ps_hash, requirement_failure,
          uint32_t(vm.vertex.user_clip_plane_count),
          uint32_t(vm.vertex.user_clip_plane_cull),
          uint32_t(vm.vertex.vertex_kill_and),
          uint32_t(vm.vertex.host_vertex_shader_type),
          uint32_t(vm.vertex.dynamic_addressable_register_count),
          uint32_t(pm.pixel.dynamic_addressable_register_count),
          uint32_t(description.primitive_topology),
          uint32_t(description.geometry_shader),
          uint32_t(description.polygon_mode),
          uint32_t(description.depth_clamp_enable));
    }
    return false;
  }
  // Resolve the per-draw dynamic state from the non-canonicalized description
  // (the exact values the static pipeline would have baked), then canonicalize
  // the description so draws differing only in dynamic state share one pipeline.
  DynamicState dynamic_state;
  FillDynamicState(description, dynamic_state);
  CanonicalizePipelineDescription(description);
  if (last_pipeline_ && last_pipeline_->first == description) {
    last_pipeline_->second.dynamic_state = dynamic_state;
    RefreshPipelineLayoutIfStale(last_pipeline_->second, vertex_shader,
                                 pixel_shader);
    *pipeline_out = &last_pipeline_->second;
    return true;
  }
  auto it = pipelines_.find(description);
  if (it != pipelines_.end()) {
    it->second.dynamic_state = dynamic_state;
    RefreshPipelineLayoutIfStale(it->second, vertex_shader, pixel_shader);
    last_pipeline_ = &*it;
    *pipeline_out = &it->second;
    return true;
  }

  // Create the pipeline if not the latest and not already existing. For an
  // interpreter placeholder the shaders aren't translated yet, so their binding
  // counts read as 0 and this yields the minimal (no-texture) layout - it is
  // upgraded to the real layout by the creation thread after translation, or
  // by RefreshPipelineLayoutIfStale on an earlier cache hit.
  bool layout_counts_complete;
  const PipelineLayoutProvider* pipeline_layout =
      GetGuestGraphicsPipelineLayout(vertex_shader, pixel_shader,
                                     &layout_counts_complete);
  if (!pipeline_layout) {
    return false;
  }

  VkShaderModule geometry_shader = VK_NULL_HANDLE;
  if (description.geometry_shader != PipelineGeometryShader::kNone) {
    GeometryShaderKey geometry_shader_key;
    GuestSpirvShaderCache::GetGeometryShaderKey(
        description.geometry_shader, vertex_shader->modification(),
        pixel_shader ? pixel_shader->modification() : 0, geometry_shader_key);
    geometry_shader = GetGeometryShader(geometry_shader_key);
    if (geometry_shader == VK_NULL_HANDLE) {
      return false;
    }
  }

  VkRenderPass render_pass =
      render_target_cache_.GetPath() ==
              RenderTargetCache::Path::kPixelShaderInterlock
          ? render_target_cache_.GetFragmentShaderInterlockRenderPass()
          : render_target_cache_.GetHostRenderTargetsRenderPass(
                render_pass_key);
  if (render_pass == VK_NULL_HANDLE) {
    return false;
  }

  auto& pipeline_pair =
      *pipelines_.emplace(description, Pipeline(pipeline_layout)).first;
  pipeline_pair.second.dynamic_state = dynamic_state;
  pipeline_pair.second.pipeline_layout_stale.store(!layout_counts_complete,
                                                   std::memory_order_release);

  if (storage_writer_.is_active()) {
    VulkanShader& vs = static_cast<VulkanShader&>(vertex_shader->shader());
    if (vs.try_set_ucode_storage_index(storage_writer_.storage_index())) {
      shader_storage_file_flush_needed_ = true;
      storage_writer_.QueueShaderWrite(&vs);
    }
    if (pixel_shader) {
      VulkanShader& ps = static_cast<VulkanShader&>(pixel_shader->shader());
      if (ps.try_set_ucode_storage_index(storage_writer_.storage_index())) {
        shader_storage_file_flush_needed_ = true;
        storage_writer_.QueueShaderWrite(&ps);
      }
    }

    // Queued by the creation itself, once the driver has returned.
    pipeline_pair.second.storage_write_pending.store(
        true, std::memory_order_release);
  }

  // Get tessellation shaders if needed.
  VkShaderModule tessellation_vertex_shader = VK_NULL_HANDLE;
  VkShaderModule tessellation_control_shader = VK_NULL_HANDLE;
  XELOGD("VulkanPipelineCache: ConfigurePipeline tessellation_mode={} patch={}",
         static_cast<uint32_t>(description.tessellation_mode),
         static_cast<uint32_t>(description.tessellation_patch));
  if (description.tessellation_mode != PipelineTessellationMode::kNone) {
    tessellation_vertex_shader =
        GetTessellationVertexShader(description.tessellation_mode);
    // Determine if we should use multi-control-point hull shaders.
    // For adaptive mode, we always use multi-control-point (per-edge factors).
    // For discrete/continuous, the host vertex shader type determines this.
    bool use_control_point_count =
        (description.tessellation_mode == PipelineTessellationMode::kAdaptive);
    tessellation_control_shader = GetTessellationControlShader(
        description.tessellation_mode, description.tessellation_patch,
        use_control_point_count);
    if (tessellation_vertex_shader == VK_NULL_HANDLE ||
        tessellation_control_shader == VK_NULL_HANDLE) {
      XELOGE(
          "VulkanPipelineCache: Failed to get tessellation shaders for mode {} "
          "patch {}",
          static_cast<uint32_t>(description.tessellation_mode),
          static_cast<uint32_t>(description.tessellation_patch));
      return false;
    }
  }

  // Base creation arguments shared by both async models. Only the async
  // BEHAVIOR differs and is selected by the vulkan_placeholder_pipelines cvar:
  //   on  -> upstream placeholder hot-swap (immediate stand-in, swapped later)
  //   off -> fork deferred-bind (slot stays VK_NULL_HANDLE, bound by pointer,
  //          resolved/dropped at the submission boundary)
  PipelineCreationArguments creation_arguments;
  creation_arguments.pipeline = &pipeline_pair;
  creation_arguments.vertex_shader = vertex_shader;
  creation_arguments.pixel_shader = pixel_shader;
  creation_arguments.geometry_shader = geometry_shader;
  creation_arguments.tessellation_vertex_shader = tessellation_vertex_shader;
  creation_arguments.tessellation_control_shader = tessellation_control_shader;
  creation_arguments.render_pass = render_pass;
  creation_arguments.render_pass_key = render_pass_key;

  if (cvars::vulkan_placeholder_pipelines) {
    // === UPSTREAM: placeholder hot-swap async model ===
    // Create a fast placeholder pipeline immediately (fast compile) and queue
    // the real pipeline creation in the background. This reduces stutter from
    // pipeline compilation.
    bool use_async = CanCreatePipelineAsync(pixel_shader != nullptr);

    // The interpreter can only stand in via the async placeholder path.
    use_interpreter =
        use_interpreter && use_async && ucode_interpreter_vs_ != VK_NULL_HANDLE;

    if (use_async) {
      // The draw thread never translates for async pipelines (so it never
      // stalls on background translation). Create an immediate placeholder when
      // we can - the interpreter VS, or the real VS if it's already translated -
      // and queue the real pipeline (translate + create) on a background thread.
      // A non-interpretable draw whose shaders aren't translated yet gets NO
      // placeholder; the caller skips it until the real pipeline is ready. The
      // pipeline layout starts minimal (0 texture counts from untranslated
      // shaders) and is upgraded to the real one on the creation thread.
      pipeline_pair.second.uses_interpreter.store(use_interpreter,
                                                  std::memory_order_release);
      bool make_placeholder = use_interpreter || vertex_shader->is_translated();
      if (make_placeholder) {
        // Set is_placeholder BEFORE creating the pipeline to avoid a race with
        // the creation thread checking this flag.
        pipeline_pair.second.is_placeholder.store(true,
                                                  std::memory_order_release);
        PipelineCreationArguments placeholder_args;
        placeholder_args.pipeline = &pipeline_pair;
        placeholder_args.vertex_shader = vertex_shader;
        placeholder_args.pixel_shader = nullptr;  // Will use placeholder PS
        placeholder_args.geometry_shader = geometry_shader;
        placeholder_args.tessellation_vertex_shader = tessellation_vertex_shader;
        placeholder_args.tessellation_control_shader =
            tessellation_control_shader;
        placeholder_args.render_pass = render_pass;
        placeholder_args.render_pass_key = render_pass_key;
        bool placeholder_created =
            use_interpreter
                ? EnsurePipelineCreatedWithInterpreterPlaceholder(
                      placeholder_args)
                : EnsurePipelineCreatedWithPlaceholder(placeholder_args);
        if (placeholder_created) {
          if (use_interpreter) {
            XELOGI(
                "VS interpreter placeholder created (interpreter VS + no-op "
                "PS): VS {:016X}, PS {:016X}",
                vertex_shader->shader().ucode_data_hash(),
                pixel_shader ? pixel_shader->shader().ucode_data_hash() : 0);
          }
        } else {
          XELOGW(
              "VS {} placeholder FAILED to create - dropping draws until the "
              "real pipeline is ready: VS {:016X}, PS {:016X}",
              use_interpreter ? "interpreter" : "real-VS",
              vertex_shader->shader().ucode_data_hash(),
              pixel_shader ? pixel_shader->shader().ucode_data_hash() : 0);
          // No placeholder - fall through to queue-only (drop until ready).
          pipeline_pair.second.is_placeholder.store(false,
                                                    std::memory_order_release);
          pipeline_pair.second.uses_interpreter.store(false,
                                                      std::memory_order_release);
        }
      }

      // Queue the real pipeline creation in the background.
      if (pixel_shader) {
        uint32_t bound_rts =
            pipeline_util::GetBoundRTMaskFromNormalizedColorMask(
                normalized_color_mask);
        creation_arguments.priority = pipeline_util::CalculatePipelinePriority(
            bound_rts, pixel_shader->shader().writes_color_targets(),
            pixel_shader->shader().writes_depth());
      }
      {
        std::lock_guard<std::mutex> lock(creation_request_lock_);
        creation_queue_.push(creation_arguments);
      }
      creation_request_cond_.notify_one();
    } else {
      // Sync mode (no creation threads / async off / no pixel shader):
      // translate on this thread and create the pipeline immediately.
      if (!vertex_shader->is_translated()) {
        if (!EnsureShadersTranslated(vertex_shader, pixel_shader)) {
          return false;
        }
        const PipelineLayoutProvider* real_layout =
            GetGuestGraphicsPipelineLayout(vertex_shader, pixel_shader);
        if (!real_layout) {
          return false;
        }
        pipeline_pair.second.pipeline_layout.store(real_layout,
                                                   std::memory_order_release);
        pipeline_pair.second.pipeline_layout_stale.store(
            false, std::memory_order_release);
      }
      if (!EnsurePipelineCreated(creation_arguments)) {
        return false;
      }
    }
  } else {
    // === FORK: deferred-bind async model (no placeholder ever created) ===
    // Queue the pipeline to the creation threads and return the stable slot
    // immediately with the handle still VK_NULL_HANDLE. Nothing is compiled on
    // the GPU thread - the command processor records a deferred bind that
    // dereferences the slot at replay, and the submission boundary either waits
    // for creation to complete (default) or drops the draws of still-unready
    // pipelines (vulkan_async_skip_draws).
    bool use_async =
        cvars::async_shader_compilation && !creation_threads_.empty();
    if (use_async) {
      // Prioritize pipelines that write to visible render targets so the most
      // noticeable draws come back first.
      if (pixel_shader) {
        uint32_t bound_rts =
            pipeline_util::GetBoundRTMaskFromNormalizedColorMask(
                normalized_color_mask);
        creation_arguments.priority = pipeline_util::CalculatePipelinePriority(
            bound_rts, pixel_shader->shader().writes_color_targets(),
            pixel_shader->shader().writes_depth());
      }
      {
        std::lock_guard<std::mutex> lock(creation_request_lock_);
        creation_queue_.push(creation_arguments);
      }
      creation_request_cond_.notify_one();
    } else {
      // Sync mode or no creation threads: create inline on the GPU thread.
      if (!EnsurePipelineCreated(creation_arguments)) {
        return false;
      }
    }
  }

  last_pipeline_ = &pipeline_pair;
  *pipeline_out = &pipeline_pair.second;
  return true;
}

VkPipeline VulkanPipelineCache::CreateCachedComputePipeline(
    const VkComputePipelineCreateInfo& create_info) {
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  VkPipeline pipeline = VK_NULL_HANDLE;
  std::shared_lock<std::shared_mutex> cache_lock(
      vk_pipeline_cache_handle_mutex_);
  if (vulkan_device->functions().vkCreateComputePipelines(
          vulkan_device->device(), vk_pipeline_cache_, 1, &create_info, nullptr,
          &pipeline) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  vk_pipeline_cache_dirty_.store(true, std::memory_order_relaxed);
  return pipeline;
}

void VulkanPipelineCache::MaybeSaveVkPipelineCache() {
  // Periodically persist vk_pipeline_cache_ to disk so it survives Android
  // process kills (upstream only writes it in ShutdownShaderStorage, which
  // Android frequently skips). Throttled, and only when new pipelines were
  // created since the last save. Safe on the GPU thread concurrently with the
  // creation threads (the pipeline cache is internally synchronized).
  if (vk_pipeline_cache_split_pending_.load(std::memory_order_acquire)) {
    // No periodic save of the startup cache: the release saves it once if it
    // gained binaries.
    MaybeReleaseStartupPipelineCache();
    return;
  }
  if (vk_pipeline_cache_dirty_.load(std::memory_order_relaxed) &&
      vk_pipeline_cache_ != VK_NULL_HANDLE && !vk_pipeline_cache_path_.empty()) {
    static constexpr uint64_t kVkPipelineCacheSaveIntervalMs = 20000;
    const uint64_t now = xe::Clock::QueryHostUptimeMillis();
    if (vk_pipeline_cache_last_save_ms_ == 0 ||
        now - vk_pipeline_cache_last_save_ms_ >= kVkPipelineCacheSaveIntervalMs) {
      if (vk_pipeline_cache_save_running_.load(std::memory_order_acquire)) {
        // Previous save still writing - retry later, keeping the dirty flag.
        return;
      }
      if (vk_pipeline_cache_save_thread_.joinable()) {
        vk_pipeline_cache_save_thread_.join();
      }
      vk_pipeline_cache_dirty_.store(false, std::memory_order_relaxed);
      vk_pipeline_cache_last_save_ms_ = now;
      vk_pipeline_cache_save_running_.store(true, std::memory_order_release);
      // The pipeline cache is internally synchronized, so it can be read here
      // while the GPU and creation threads keep using it.
      vk_pipeline_cache_save_thread_ = std::thread([this]() {
#if XE_PLATFORM_ANDROID || XE_PLATFORM_LINUX
        setpriority(PRIO_PROCESS, 0, 10);
#endif
        SaveVkPipelineCache();
        vk_pipeline_cache_save_running_.store(false, std::memory_order_release);
      });
    }
  }
}

void VulkanPipelineCache::JoinVkPipelineCacheSave() {
  if (vk_pipeline_cache_save_thread_.joinable()) {
    vk_pipeline_cache_save_thread_.join();
  }
  vk_pipeline_cache_save_running_.store(false, std::memory_order_release);
}

void VulkanPipelineCache::EndSubmission() {
  MaybeSaveVkPipelineCache();

  if (shader_storage_file_flush_needed_ ||
      pipeline_storage_file_flush_needed_) {
    storage_writer_.RequestFlush(shader_storage_file_flush_needed_,
                                 pipeline_storage_file_flush_needed_);
    shader_storage_file_flush_needed_ = false;
    pipeline_storage_file_flush_needed_ = false;
  }

  if (creation_threads_.empty()) {
    // Process deferred destructions when GPU is idle
    ProcessDeferredDestructions();
    return;
  }

  if (startup_loading_ || cvars::vulkan_async_skip_draws) {
    // Fully asynchronous: never block the GPU thread on pipeline creation.
    // Deferred pipeline binds that still resolve to VK_NULL_HANDLE when the
    // command buffer is replayed drop their draws for that submission
    // (during the storage preload at startup, or always with
    // vulkan_async_skip_draws - pop-in instead of a wait).
    creation_request_cond_.notify_one();
  } else {
    // Blocking: wait for all queued pipelines so every deferred pipeline bind
    // recorded in this submission resolves to a created handle - no draws are
    // ever dropped in this mode.
    bool await_creation_completion_event;
    {
      std::lock_guard<std::mutex> lock(creation_request_lock_);
      await_creation_completion_event =
          !creation_queue_.empty() || creation_threads_busy_ != 0;
      if (await_creation_completion_event) {
        creation_completion_event_->Reset();
        creation_completion_set_event_.store(true, std::memory_order_release);
      }
    }
    if (await_creation_completion_event) {
      creation_request_cond_.notify_one();
      cp_wait_stats::Scope pipeline_wait(cp_wait_stats::kPipeline);
      xe::threading::Wait(creation_completion_event_.get(), false);
    }
  }

  // Process deferred destructions
  ProcessDeferredDestructions();
}

bool VulkanPipelineCache::IsCreatingPipelines() {
  if (creation_threads_.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(creation_request_lock_);
  return !creation_queue_.empty() || creation_threads_busy_ != 0;
}

void VulkanPipelineCache::AwaitPipelineCompletion() {
  if (creation_threads_.empty()) {
    return;
  }

  bool await_creation_completion_event;
  {
    std::lock_guard<std::mutex> lock(creation_request_lock_);
    await_creation_completion_event =
        !creation_queue_.empty() || creation_threads_busy_ != 0;
    if (await_creation_completion_event) {
      creation_completion_event_->Reset();
      creation_completion_set_event_.store(true, std::memory_order_release);
    }
  }

  if (await_creation_completion_event) {
    creation_request_cond_.notify_one();
    cp_wait_stats::Scope pipeline_wait(cp_wait_stats::kPipeline);
    xe::threading::Wait(creation_completion_event_.get(), false);
  }
}

void VulkanPipelineCache::AwaitPipeline(const Pipeline& pipeline) {
  if (creation_threads_.empty()) {
    return;
  }
  cp_wait_stats::Scope pipeline_wait(cp_wait_stats::kPipeline);
  const auto is_ready = [&pipeline]() {
    const VkPipeline created = pipeline.pipeline.load(std::memory_order_acquire);
    return created != VK_NULL_HANDLE &&
           created !=
               pipeline.placeholder_pipeline.load(std::memory_order_acquire);
  };
  while (!is_ready()) {
    {
      std::lock_guard<std::mutex> lock(creation_request_lock_);
      if (creation_queue_.empty() && creation_threads_busy_ == 0) {
        // Its creation has failed, or it completed after the check.
        return;
      }
    }
    xe::threading::NanoSleep(50000);
  }
}

void VulkanPipelineCache::CreationThread() {
  // Per-thread worker translator - the shared SpirvShaderTranslator is not
  // thread-safe, so the deferred ucode->SPIR-V build (VS interpreter
  // placeholder) runs here, off the main thread, one translator per creation
  // thread.
  std::unique_ptr<SpirvShaderTranslator> worker_translator =
      guest_shader_cache_.CreateWorkerTranslator();

  for (;;) {
    PipelineCreationArguments creation_arguments;
    {
      std::unique_lock<std::mutex> lock(creation_request_lock_);
      creation_request_cond_.wait(lock, [this]() {
        return !creation_queue_.empty() || creation_threads_shutdown_;
      });
      if (creation_threads_shutdown_) {
        break;
      }
      creation_arguments = creation_queue_.top();
      creation_queue_.pop();
      ++creation_threads_busy_;
    }

    // On failure the slot stays VK_NULL_HANDLE permanently - the deferred
    // pipeline bind resolves to null at every replay and the draws using this
    // pipeline are dropped (crash-free degradation).
    if (!EnsureShadersTranslated(creation_arguments.vertex_shader,
                                 creation_arguments.pixel_shader,
                                 worker_translator.get())) {
      XELOGE("Failed to translate shaders for pipeline creation");
    } else {
      // Async pipelines are created with a minimal (no-texture) layout on the
      // draw thread since their shaders weren't translated there (interpreter
      // placeholder, or drop-until-ready with no placeholder). Now that they're
      // translated, compute the real layout before creating the real pipeline.
      // Idempotent when the layout was already real (real-VS placeholder path).
      bool real_layout_counts_complete;
      const PipelineLayoutProvider* real_layout = GetGuestGraphicsPipelineLayout(
          creation_arguments.vertex_shader, creation_arguments.pixel_shader,
          &real_layout_counts_complete);
      if (real_layout) {
        creation_arguments.pipeline->second.pipeline_layout.store(
            real_layout, std::memory_order_release);
        if (real_layout_counts_complete) {
          creation_arguments.pipeline->second.pipeline_layout_stale.store(
              false, std::memory_order_release);
        }
      }
      if (!EnsurePipelineCreated(creation_arguments)) {
        XELOGE("Failed to create Vulkan pipeline");
      }
    }

    {
      std::unique_lock<std::mutex> lock(creation_request_lock_);
      --creation_threads_busy_;
      if (creation_threads_busy_ == 0 && creation_queue_.empty()) {
        // All pipelines created.
        if (creation_completion_set_event_.load(std::memory_order_acquire)) {
          // Signal the event (blocking mode).
          creation_completion_set_event_.store(false,
                                               std::memory_order_release);
          creation_completion_event_->Set();
        }
        if (creation_completion_callback_) {
          // Invoke completion callback (non-blocking mode).
          auto callback = std::move(creation_completion_callback_);
          creation_completion_callback_ = nullptr;
          lock.unlock();
          callback();
          lock.lock();
        }
      }
    }
  }
}

bool VulkanPipelineCache::TranslateAnalyzedShader(
    SpirvShaderTranslator& translator,
    VulkanShader::VulkanTranslation& translation, bool use_try_claim) {
  VulkanShader& shader = static_cast<VulkanShader&>(translation.shader());

  // Perform translation (optimization is already disabled in translator
  // constructor). If this fails the shader will be marked as invalid and
  // ignored later. The translation object is not thread-safe, so when draw and
  // creation threads can both reach the same modification, claim it so it's
  // translated exactly once and the loser waits for the winner.
  if (!translation.is_translated()) {
    bool should_translate = true;
    if (use_try_claim) {
      should_translate = translation.TryClaimTranslation();
      if (!should_translate) {
        while (!translation.is_translated()) {
          xe::threading::MaybeYield();
        }
      }
    }
    if (should_translate) {
      bool profile = cvars::shader_profiling;
      std::chrono::steady_clock::time_point spirv_gen_start;
      if (profile) {
        spirv_gen_start = std::chrono::steady_clock::now();
      }
      if (!translator.TranslateAnalyzedShader(translation)) {
        XELOGE("Shader {:016X} translation failed; marking as ignored",
               shader.ucode_data_hash());
        return false;
      }
      if (profile) {
        XELOGI(
            "shader_profiling: {} {:016X} ucode->SPIR-V {:.3f} ms {} B SPIR-V",
            shader.type() == xenos::ShaderType::kVertex ? "vertex" : "pixel",
            shader.ucode_data_hash(),
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - spirv_gen_start)
                .count(),
            translation.translated_binary().size());
      }
    }
  }

  if (!translation.is_valid()) {
    return false;
  }
  // A different modification may be publishing this shader's shared bindings.
  // Wait only after a valid translation, since invalid shaders publish none.
  while (!shader.bindings_ready()) {
    xe::threading::MaybeYield();
  }
  if (translation.GetOrCreateShaderModule() == VK_NULL_HANDLE) {
    return false;
  }

  // Dump shader files if desired.
  if (!cvars::dump_shaders.empty()) {
    translation.Dump(cvars::dump_shaders, "vulkan");
  }

  // Serialize completion as well as claiming: another modification must not
  // consume the UIDs while the first caller is still assigning them.
  std::lock_guard<std::mutex> layout_lock(layouts_mutex_);
  // Set up the texture binding layout.
  if (shader.EnterBindingLayoutUserUIDSetup()) {
    // texture_binding_layout_map_ / texture_binding_layouts_ are shared and may
    // be mutated concurrently now that pixel shaders (which can have textures)
    // are translated on multiple creation threads for deferred interpreter
    // draws.
    // Obtain the unique IDs of the binding layout if there are any texture
    // bindings, for invalidation in the command processor.
    size_t texture_binding_layout_uid = kLayoutUIDEmpty;
    const std::vector<VulkanShader::TextureBinding>& texture_bindings =
        shader.GetTextureBindingsAfterTranslation();
    size_t texture_binding_count = texture_bindings.size();
    if (texture_binding_count) {
      size_t texture_binding_layout_bytes =
          texture_binding_count * sizeof(*texture_bindings.data());
      uint64_t texture_binding_layout_hash =
          XXH3_64bits(texture_bindings.data(), texture_binding_layout_bytes);
      auto found_range =
          texture_binding_layout_map_.equal_range(texture_binding_layout_hash);
      for (auto it = found_range.first; it != found_range.second; ++it) {
        if (it->second.vector_span_length == texture_binding_count &&
            !std::memcmp(
                texture_binding_layouts_.data() + it->second.vector_span_offset,
                texture_bindings.data(), texture_binding_layout_bytes)) {
          texture_binding_layout_uid = it->second.uid;
          break;
        }
      }
      if (texture_binding_layout_uid == kLayoutUIDEmpty) {
        static_assert(
            kLayoutUIDEmpty == 0,
            "Layout UID is size + 1 because it's assumed that 0 is the UID for "
            "an empty layout");
        texture_binding_layout_uid = texture_binding_layout_map_.size() + 1;
        LayoutUID new_uid;
        new_uid.uid = texture_binding_layout_uid;
        new_uid.vector_span_offset = texture_binding_layouts_.size();
        new_uid.vector_span_length = texture_binding_count;
        texture_binding_layouts_.resize(new_uid.vector_span_offset +
                                        texture_binding_count);
        std::memcpy(
            texture_binding_layouts_.data() + new_uid.vector_span_offset,
            texture_bindings.data(), texture_binding_layout_bytes);
        texture_binding_layout_map_.emplace(texture_binding_layout_hash,
                                            new_uid);
      }
    }
    shader.SetTextureBindingLayoutUserUID(texture_binding_layout_uid);

    // Use the sampler count for samplers because it's the only thing that must
    // be the same for layouts to be compatible in this case
    // (instruction-specified parameters are used as overrides for creating
    // actual samplers).
    static_assert(
        kLayoutUIDEmpty == 0,
        "Empty layout UID is assumed to be 0 because for bindful samplers, the "
        "UID is their count");
    shader.SetSamplerBindingLayoutUserUID(
        shader.GetSamplerBindingsAfterTranslation().size());
  }

  translation.PublishPrepared();
  return true;
}

void VulkanPipelineCache::TranslateShadersForStorage(
    const std::set<std::pair<uint64_t, uint64_t>>& translations_needed,
    bool edram_fsi_used) {
  uint64_t translation_start = xe::Clock::QueryHostTickCount();

  std::vector<std::pair<VulkanShader*, uint64_t>> translations_to_do;
  translations_to_do.reserve(translations_needed.size());
  for (const auto& needed : translations_needed) {
    auto shader_it = shaders_.find(needed.first);
    if (shader_it == shaders_.end()) {
      continue;
    }
    VulkanShader* shader = shader_it->second;
    VulkanShader::VulkanTranslation* translation =
        static_cast<VulkanShader::VulkanTranslation*>(
            shader->GetOrCreateTranslation(needed.second));
    if (translation && !translation->is_translated()) {
      translations_to_do.emplace_back(shader, needed.second);
    }
  }

  if (translations_to_do.empty()) {
    return;
  }

  std::atomic<size_t> translation_index{0};
  std::atomic<size_t> translations_completed{0};

  const ui::vulkan::VulkanDevice* vulkan_device =
      command_processor_.GetVulkanDevice();
  bool msaa_2x_attachments =
      render_target_cache_.msaa_2x_attachments_supported();
  bool msaa_2x_no_attachments =
      render_target_cache_.msaa_2x_no_attachments_supported();
  uint32_t draw_res_x = render_target_cache_.draw_resolution_scale_x();
  uint32_t draw_res_y = render_target_cache_.draw_resolution_scale_y();
  SpirvShaderTranslator::Features translator_features(vulkan_device);

  auto translate_function = [this, &translations_to_do, &translation_index,
                             &translations_completed, vulkan_device,
                             msaa_2x_attachments, msaa_2x_no_attachments,
                             edram_fsi_used, draw_res_x, draw_res_y,
                             translator_features]() {
    // Each thread needs its own translator.
    SpirvShaderTranslator translator(
        translator_features, msaa_2x_attachments,
        msaa_2x_no_attachments, edram_fsi_used, draw_res_x, draw_res_y);

    while (true) {
      size_t index = translation_index.fetch_add(1);
      if (index >= translations_to_do.size()) {
        break;
      }
      VulkanShader* shader = translations_to_do[index].first;
      uint64_t modification = translations_to_do[index].second;
      VulkanShader::VulkanTranslation* translation =
          static_cast<VulkanShader::VulkanTranslation*>(
              shader->GetTranslation(modification));
      if (translation && !translation->is_translated()) {
        // Pipeline creation threads left running by earlier draws may reach
        // the same modification: claim it like they do.
        if (TranslateAnalyzedShader(translator, *translation,
                                    /*use_try_claim=*/true)) {
          translations_completed.fetch_add(1);
        }
      }
    }
  };

  size_t thread_count = 0;
  if (cvars::vulkan_pipeline_creation_threads != 0) {
    uint32_t logical_processor_count =
        std::max(uint32_t(1), xe::threading::logical_processor_count());
    if (cvars::vulkan_pipeline_creation_threads < 0) {
      thread_count = std::max(logical_processor_count * 3 / 4, uint32_t(1));
    } else {
      thread_count = std::min(uint32_t(cvars::vulkan_pipeline_creation_threads),
                              logical_processor_count);
    }
    thread_count = std::min(thread_count, translations_to_do.size());
  }

  std::vector<std::unique_ptr<xe::threading::Thread>> translation_threads;
  for (size_t i = 0; i < thread_count; ++i) {
    auto thread = xe::threading::Thread::Create({}, translate_function);
    if (thread) {
      thread->set_name("Shader Translation");
      translation_threads.push_back(std::move(thread));
    }
  }

  // Main thread also participates.
  translate_function();

  for (auto& thread : translation_threads) {
    xe::threading::Wait(thread.get(), false);
  }

  XELOGI("Translated {} shaders in {} ms", translations_completed.load(),
         (xe::Clock::QueryHostTickCount() - translation_start) * 1000 /
             xe::Clock::QueryHostTickFrequency());
}

void VulkanPipelineCache::WritePipelineRenderTargetDescription(
    reg::RB_BLENDCONTROL blend_control, uint32_t write_mask,
    PipelineRenderTarget& render_target_out) const {
  if (write_mask) {
    assert_zero(write_mask & ~uint32_t(0b1111));
    // 32 because of 0x1F mask, for safety (all unknown to zero).
    static constexpr PipelineBlendFactor kBlendFactorMap[32] = {
        /*  0 */ PipelineBlendFactor::kZero,
        /*  1 */ PipelineBlendFactor::kOne,
        /*  2 */ PipelineBlendFactor::kZero,  // ?
        /*  3 */ PipelineBlendFactor::kZero,  // ?
        /*  4 */ PipelineBlendFactor::kSrcColor,
        /*  5 */ PipelineBlendFactor::kOneMinusSrcColor,
        /*  6 */ PipelineBlendFactor::kSrcAlpha,
        /*  7 */ PipelineBlendFactor::kOneMinusSrcAlpha,
        /*  8 */ PipelineBlendFactor::kDstColor,
        /*  9 */ PipelineBlendFactor::kOneMinusDstColor,
        /* 10 */ PipelineBlendFactor::kDstAlpha,
        /* 11 */ PipelineBlendFactor::kOneMinusDstAlpha,
        /* 12 */ PipelineBlendFactor::kConstantColor,
        /* 13 */ PipelineBlendFactor::kOneMinusConstantColor,
        /* 14 */ PipelineBlendFactor::kConstantAlpha,
        /* 15 */ PipelineBlendFactor::kOneMinusConstantAlpha,
        /* 16 */ PipelineBlendFactor::kSrcAlphaSaturate,
    };
    // Like kBlendFactorMap, but with the color factors changed to their alpha
    // equivalents. Alpha is scalar, so hardware treats a _COLOR factor in the
    // alpha slot as the matching _ALPHA factor.
    static constexpr PipelineBlendFactor kBlendFactorAlphaMap[32] = {
        /*  0 */ PipelineBlendFactor::kZero,
        /*  1 */ PipelineBlendFactor::kOne,
        /*  2 */ PipelineBlendFactor::kZero,  // ?
        /*  3 */ PipelineBlendFactor::kZero,  // ?
        /*  4 */ PipelineBlendFactor::kSrcAlpha,
        /*  5 */ PipelineBlendFactor::kOneMinusSrcAlpha,
        /*  6 */ PipelineBlendFactor::kSrcAlpha,
        /*  7 */ PipelineBlendFactor::kOneMinusSrcAlpha,
        /*  8 */ PipelineBlendFactor::kDstAlpha,
        /*  9 */ PipelineBlendFactor::kOneMinusDstAlpha,
        /* 10 */ PipelineBlendFactor::kDstAlpha,
        /* 11 */ PipelineBlendFactor::kOneMinusDstAlpha,
        /* 12 */ PipelineBlendFactor::kConstantAlpha,
        /* 13 */ PipelineBlendFactor::kOneMinusConstantAlpha,
        /* 14 */ PipelineBlendFactor::kConstantAlpha,
        /* 15 */ PipelineBlendFactor::kOneMinusConstantAlpha,
        /* 16 */ PipelineBlendFactor::kSrcAlphaSaturate,
    };
    render_target_out.src_color_blend_factor =
        kBlendFactorMap[uint32_t(blend_control.color_srcblend)];
    render_target_out.dst_color_blend_factor =
        kBlendFactorMap[uint32_t(blend_control.color_destblend)];
    render_target_out.color_blend_op = blend_control.color_comb_fcn;
    render_target_out.src_alpha_blend_factor =
        kBlendFactorAlphaMap[uint32_t(blend_control.alpha_srcblend)];
    render_target_out.dst_alpha_blend_factor =
        kBlendFactorAlphaMap[uint32_t(blend_control.alpha_destblend)];
    render_target_out.alpha_blend_op = blend_control.alpha_comb_fcn;
    if (!command_processor_.GetVulkanDevice()
             ->properties()
             .constantAlphaColorBlendFactors) {
      if (blend_control.color_srcblend == xenos::BlendFactor::kConstantAlpha) {
        render_target_out.src_color_blend_factor =
            PipelineBlendFactor::kConstantColor;
      } else if (blend_control.color_srcblend ==
                 xenos::BlendFactor::kOneMinusConstantAlpha) {
        render_target_out.src_color_blend_factor =
            PipelineBlendFactor::kOneMinusConstantColor;
      }
      if (blend_control.color_destblend == xenos::BlendFactor::kConstantAlpha) {
        render_target_out.dst_color_blend_factor =
            PipelineBlendFactor::kConstantColor;
      } else if (blend_control.color_destblend ==
                 xenos::BlendFactor::kOneMinusConstantAlpha) {
        render_target_out.dst_color_blend_factor =
            PipelineBlendFactor::kOneMinusConstantColor;
      }
    }
  } else {
    render_target_out.src_color_blend_factor = PipelineBlendFactor::kOne;
    render_target_out.dst_color_blend_factor = PipelineBlendFactor::kZero;
    render_target_out.color_blend_op = xenos::BlendOp::kAdd;
    render_target_out.src_alpha_blend_factor = PipelineBlendFactor::kOne;
    render_target_out.dst_alpha_blend_factor = PipelineBlendFactor::kZero;
    render_target_out.alpha_blend_op = xenos::BlendOp::kAdd;
  }
  render_target_out.color_write_mask = write_mask;
}

bool VulkanPipelineCache::GetCurrentStateDescription(
    const VulkanShader::VulkanTranslation* vertex_shader,
    const VulkanShader::VulkanTranslation* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    VulkanRenderTargetCache::RenderPassKey render_pass_key,
    PipelineDescription& description_out) const {
  description_out.Reset();

  const ui::vulkan::VulkanDevice::Properties& device_properties =
      command_processor_.GetVulkanDevice()->properties();

  const RegisterFile& regs = register_file_;
  auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();

  description_out.vertex_shader_hash =
      vertex_shader->shader().ucode_data_hash();
  description_out.vertex_shader_modification = vertex_shader->modification();
  if (pixel_shader) {
    description_out.pixel_shader_hash =
        pixel_shader->shader().ucode_data_hash();
    description_out.pixel_shader_modification = pixel_shader->modification();
    description_out.texture_sign_classes = texture_sign_classes_;
    description_out.texture_exp_adjust_zero = uint32_t(texture_exp_adjust_zero_);
  }
  // Same normalization as the framebuffer key: the loadOp discard bits do not
  // affect pipeline compatibility under dynamic rendering, and letting them
  // into the key duplicates pipelines.
  description_out.render_pass_key =
      render_target_cache_.NormalizeKeyForCacheLookup(render_pass_key);

  // TODO(Triang3l): Implement primitive types currently using geometry shaders
  // without them.
  PipelineGeometryShader geometry_shader = PipelineGeometryShader::kNone;
  PipelinePrimitiveTopology primitive_topology;

  // Handle tessellated and non-tessellated draws separately, like D3D12.
  if (primitive_processing_result.IsTessellated()) {
    // Tessellation is enabled - use patch list topology.
    primitive_topology = PipelinePrimitiveTopology::kPatchList;

    // Get tessellation mode from registers.
    auto vgt_hos_cntl = regs.Get<reg::VGT_HOS_CNTL>();
    switch (vgt_hos_cntl.tess_mode) {
      case xenos::TessellationMode::kDiscrete:
        description_out.tessellation_mode = PipelineTessellationMode::kDiscrete;
        break;
      case xenos::TessellationMode::kContinuous:
        description_out.tessellation_mode =
            PipelineTessellationMode::kContinuous;
        break;
      case xenos::TessellationMode::kAdaptive:
        description_out.tessellation_mode = PipelineTessellationMode::kAdaptive;
        break;
      default:
        // Unknown tessellation mode, fall back to discrete.
        description_out.tessellation_mode = PipelineTessellationMode::kDiscrete;
        break;
    }

    // Determine patch type based on primitive type.
    switch (primitive_processing_result.host_primitive_type) {
      case xenos::PrimitiveType::kTriangleList:
      case xenos::PrimitiveType::kTrianglePatch:
        description_out.tessellation_patch =
            PipelineTessellationPatchType::kTriangle;
        break;
      case xenos::PrimitiveType::kQuadList:
      case xenos::PrimitiveType::kQuadPatch:
        description_out.tessellation_patch =
            PipelineTessellationPatchType::kQuad;
        break;
      default:
        XELOGE("VulkanPipelineCache: Unsupported tessellated primitive type {}",
               uint32_t(primitive_processing_result.host_primitive_type));
        return false;
    }
  } else {
    // Non-tessellated draw.
    switch (primitive_processing_result.host_primitive_type) {
      case xenos::PrimitiveType::kPointList:
        geometry_shader = PipelineGeometryShader::kPointList;
        primitive_topology = PipelinePrimitiveTopology::kPointList;
        break;
      case xenos::PrimitiveType::kLineList:
        primitive_topology = PipelinePrimitiveTopology::kLineList;
        break;
      case xenos::PrimitiveType::kLineStrip:
        primitive_topology = PipelinePrimitiveTopology::kLineStrip;
        break;
      case xenos::PrimitiveType::kTriangleList:
        primitive_topology = PipelinePrimitiveTopology::kTriangleList;
        break;
      case xenos::PrimitiveType::kTriangleFan:
        // The check should be performed at primitive processing time.
        assert_true(device_properties.triangleFans);
        primitive_topology = PipelinePrimitiveTopology::kTriangleFan;
        break;
      case xenos::PrimitiveType::kTriangleStrip:
        primitive_topology = PipelinePrimitiveTopology::kTriangleStrip;
        break;
      case xenos::PrimitiveType::kRectangleList:
        // Only use geometry shader if not using the fallback AsTriangleStrip
        // vertex shader type (which is used when geometry shaders aren't
        // supported).
        if (primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip) {
          geometry_shader = PipelineGeometryShader::kRectangleList;
        }
        primitive_topology = PipelinePrimitiveTopology::kTriangleList;
        break;
      case xenos::PrimitiveType::kQuadList:
        geometry_shader = PipelineGeometryShader::kQuadList;
        primitive_topology = PipelinePrimitiveTopology::kLineListWithAdjacency;
        break;
      default:
        // TODO(Triang3l): Remaining primitive types.
        return false;
    }
  }
  description_out.geometry_shader = geometry_shader;
  description_out.primitive_topology = primitive_topology;
  description_out.primitive_restart =
      primitive_processing_result.host_primitive_reset_enabled;

  description_out.depth_clamp_enable =
      device_properties.depthClamp &&
      (!draw_util::IsZClipped(regs) ||
       cvars::force_depth_clamp);

  // TODO(Triang3l): Tessellation.
  bool primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  if (primitive_polygonal) {
    // Vulkan only allows the polygon mode to be set for both faces - pick the
    // most special one (more likely to represent the developer's deliberate
    // intentions - fill is very generic, wireframe is common in debug, points
    // are for pretty unusual things, but closer to debug purposes too - on the
    // Xenos, points have the lowest register value and triangles have the
    // highest) based on which faces are not culled.
    bool cull_front = pa_su_sc_mode_cntl.cull_front;
    bool cull_back = pa_su_sc_mode_cntl.cull_back;
    description_out.cull_front = cull_front;
    description_out.cull_back = cull_back;
    if (device_properties.fillModeNonSolid) {
      xenos::PolygonType polygon_type = xenos::PolygonType::kTriangles;
      if (!cull_front) {
        polygon_type =
            std::min(polygon_type, pa_su_sc_mode_cntl.polymode_front_ptype);
      }
      if (!cull_back) {
        polygon_type =
            std::min(polygon_type, pa_su_sc_mode_cntl.polymode_back_ptype);
      }
      if (pa_su_sc_mode_cntl.poly_mode != xenos::PolygonModeEnable::kDualMode) {
        polygon_type = xenos::PolygonType::kTriangles;
      }
      switch (polygon_type) {
        case xenos::PolygonType::kPoints:
          // When points are not supported, use lines instead, preserving
          // debug-like purpose.
          description_out.polygon_mode = device_properties.pointPolygons
                                             ? PipelinePolygonMode::kPoint
                                             : PipelinePolygonMode::kLine;
          break;
        case xenos::PolygonType::kLines:
          description_out.polygon_mode = PipelinePolygonMode::kLine;
          break;
        case xenos::PolygonType::kTriangles:
          description_out.polygon_mode = PipelinePolygonMode::kFill;
          break;
        default:
          assert_unhandled_case(polygon_type);
          return false;
      }
    } else {
      description_out.polygon_mode = PipelinePolygonMode::kFill;
    }
    description_out.front_face_clockwise = pa_su_sc_mode_cntl.face != 0;
  } else {
    description_out.polygon_mode = PipelinePolygonMode::kFill;
  }

  if (render_target_cache_.GetPath() ==
      RenderTargetCache::Path::kHostRenderTargets) {
    if (render_pass_key.depth_and_color_used & 1) {
      if (normalized_depth_control.z_enable) {
        description_out.depth_write_enable =
            normalized_depth_control.z_write_enable;
        description_out.depth_compare_op = normalized_depth_control.zfunc;
      } else {
        description_out.depth_compare_op = xenos::CompareFunction::kAlways;
      }
      if (normalized_depth_control.stencil_enable) {
        description_out.stencil_test_enable = 1;
        description_out.stencil_front_fail_op =
            normalized_depth_control.stencilfail;
        description_out.stencil_front_pass_op =
            normalized_depth_control.stencilzpass;
        description_out.stencil_front_depth_fail_op =
            normalized_depth_control.stencilzfail;
        description_out.stencil_front_compare_op =
            normalized_depth_control.stencilfunc;
        if (primitive_polygonal && normalized_depth_control.backface_enable) {
          description_out.stencil_back_fail_op =
              normalized_depth_control.stencilfail_bf;
          description_out.stencil_back_pass_op =
              normalized_depth_control.stencilzpass_bf;
          description_out.stencil_back_depth_fail_op =
              normalized_depth_control.stencilzfail_bf;
          description_out.stencil_back_compare_op =
              normalized_depth_control.stencilfunc_bf;
        } else {
          description_out.stencil_back_fail_op =
              description_out.stencil_front_fail_op;
          description_out.stencil_back_pass_op =
              description_out.stencil_front_pass_op;
          description_out.stencil_back_depth_fail_op =
              description_out.stencil_front_depth_fail_op;
          description_out.stencil_back_compare_op =
              description_out.stencil_front_compare_op;
        }
      }
    }

    // Color blending and write masks (filled only for the attachments present
    // in the render pass object).
    uint32_t render_pass_color_rts = render_pass_key.depth_and_color_used >> 1;
    assert_true(device_properties.independentBlend);
    uint32_t render_pass_color_rts_remaining = render_pass_color_rts;
    uint32_t color_rt_index;
    while (xe::bit_scan_forward(render_pass_color_rts_remaining,
                                &color_rt_index)) {
      render_pass_color_rts_remaining &= ~(uint32_t(1) << color_rt_index);
      WritePipelineRenderTargetDescription(
          regs.Get<reg::RB_BLENDCONTROL>(
              reg::RB_BLENDCONTROL::rt_register_indices[color_rt_index]),
          (normalized_color_mask >> (color_rt_index * 4)) & 0b1111,
          description_out.render_targets[color_rt_index]);
    }
  }

  return true;
}

void VulkanPipelineCache::CanonicalizePipelineDescription(
    PipelineDescription& description) const {
  const DynamicStateCapabilities& caps = dynamic_state_capabilities_;
  if (!caps.extended_dynamic_state) {
    return;
  }

  // Input assembly (EDS1/EDS2 core).
  if (caps.primitive_topology_unrestricted) {
    description.primitive_topology = PipelinePrimitiveTopology::kPointList;
  } else {
    // Keep only the topology class (0=point, 1=line, 2=triangle, 3=patch) so
    // pipelines of different classes don't collapse together (dynamic topology
    // can't cross the class baked into the pipeline). The concrete topology
    // within the class is set dynamically.
    uint32_t topology_class;
    switch (description.primitive_topology) {
      case PipelinePrimitiveTopology::kPointList:
        topology_class = 0;
        break;
      case PipelinePrimitiveTopology::kLineList:
      case PipelinePrimitiveTopology::kLineStrip:
      case PipelinePrimitiveTopology::kLineListWithAdjacency:
        topology_class = 1;
        break;
      case PipelinePrimitiveTopology::kPatchList:
        topology_class = 3;
        break;
      default:
        topology_class = 2;
        break;
    }
    description.topology_class = topology_class;
    description.primitive_topology = PipelinePrimitiveTopology::kPointList;
  }
  description.primitive_restart = 0;

  // Rasterization (EDS1/EDS2 core).
  description.cull_front = 0;
  description.cull_back = 0;
  description.front_face_clockwise = 0;

  // Depth / stencil (EDS1/EDS2 core).
  description.depth_write_enable = 0;
  description.depth_compare_op = xenos::CompareFunction::kNever;
  description.stencil_test_enable = 0;
  description.stencil_front_fail_op = xenos::StencilOp::kKeep;
  description.stencil_front_pass_op = xenos::StencilOp::kKeep;
  description.stencil_front_depth_fail_op = xenos::StencilOp::kKeep;
  description.stencil_front_compare_op = xenos::CompareFunction::kNever;
  description.stencil_back_fail_op = xenos::StencilOp::kKeep;
  description.stencil_back_pass_op = xenos::StencilOp::kKeep;
  description.stencil_back_depth_fail_op = xenos::StencilOp::kKeep;
  description.stencil_back_compare_op = xenos::CompareFunction::kNever;

  // EDS3 sub-features (conditional - only zero a field when it's actually made
  // dynamic; otherwise keep it baked so differently-baked pipelines don't
  // collide).
  if (caps.depth_clamp_enable) {
    description.depth_clamp_enable = 0;
  }
  if (caps.polygon_mode) {
    description.polygon_mode = PipelinePolygonMode::kFill;
  }
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    PipelineRenderTarget& rt = description.render_targets[i];
    // Blend enable is derived from the equation, so zeroing the equation also
    // collapses the enable. Only zero the equation when both enable and
    // equation are dynamic (the static pipeline needs a valid equation when
    // enable is baked-on but equation is dynamic, and vice versa).
    if (caps.color_blend_enable && caps.color_blend_equation) {
      rt.src_color_blend_factor = PipelineBlendFactor::kOne;
      rt.dst_color_blend_factor = PipelineBlendFactor::kZero;
      rt.color_blend_op = xenos::BlendOp::kAdd;
      rt.src_alpha_blend_factor = PipelineBlendFactor::kOne;
      rt.dst_alpha_blend_factor = PipelineBlendFactor::kZero;
      rt.alpha_blend_op = xenos::BlendOp::kAdd;
    }
    if (caps.color_write_mask) {
      rt.color_write_mask = 0;
    }
  }
}

void VulkanPipelineCache::FillDynamicState(
    const PipelineDescription& description, DynamicState& dynamic_state) const {
  static constexpr VkBlendFactor kBlendFactorMap[] = {
      VK_BLEND_FACTOR_ZERO,
      VK_BLEND_FACTOR_ONE,
      VK_BLEND_FACTOR_SRC_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
      VK_BLEND_FACTOR_DST_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
      VK_BLEND_FACTOR_SRC_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      VK_BLEND_FACTOR_DST_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
      VK_BLEND_FACTOR_CONSTANT_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
      VK_BLEND_FACTOR_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
  };
  static constexpr VkBlendOp kBlendOpMap[] = {
      VK_BLEND_OP_ADD,           VK_BLEND_OP_SUBTRACT,
      VK_BLEND_OP_MIN,           VK_BLEND_OP_MAX,
      VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_ADD,
      VK_BLEND_OP_ADD,           VK_BLEND_OP_ADD};

  // Input assembly.
  switch (description.primitive_topology) {
    case PipelinePrimitiveTopology::kPointList:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      break;
    case PipelinePrimitiveTopology::kLineList:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      break;
    case PipelinePrimitiveTopology::kLineStrip:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleList:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      break;
    case PipelinePrimitiveTopology::kTriangleStrip:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleFan:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      break;
    case PipelinePrimitiveTopology::kLineListWithAdjacency:
      dynamic_state.primitive_topology =
          VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
      break;
    case PipelinePrimitiveTopology::kPatchList:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
      break;
    default:
      dynamic_state.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      break;
  }
  dynamic_state.primitive_restart_enable =
      description.primitive_restart ? VK_TRUE : VK_FALSE;

  // Rasterization.
  dynamic_state.cull_mode = VK_CULL_MODE_NONE;
  if (description.cull_front) {
    dynamic_state.cull_mode |= VK_CULL_MODE_FRONT_BIT;
  }
  if (description.cull_back) {
    dynamic_state.cull_mode |= VK_CULL_MODE_BACK_BIT;
  }
  dynamic_state.front_face = description.front_face_clockwise
                                 ? VK_FRONT_FACE_CLOCKWISE
                                 : VK_FRONT_FACE_COUNTER_CLOCKWISE;
  dynamic_state.depth_clamp_enable =
      description.depth_clamp_enable ? VK_TRUE : VK_FALSE;
  switch (description.polygon_mode) {
    case PipelinePolygonMode::kLine:
      dynamic_state.polygon_mode = VK_POLYGON_MODE_LINE;
      break;
    case PipelinePolygonMode::kPoint:
      dynamic_state.polygon_mode = VK_POLYGON_MODE_POINT;
      break;
    default:
      dynamic_state.polygon_mode = VK_POLYGON_MODE_FILL;
      break;
  }

  // Depth / stencil. Mirror the static path's implicit depth-test-enable
  // (enabled when writing or comparing with anything other than Always).
  bool depth_test_enable =
      description.depth_write_enable ||
      description.depth_compare_op != xenos::CompareFunction::kAlways;
  dynamic_state.depth_test_enable = depth_test_enable ? VK_TRUE : VK_FALSE;
  dynamic_state.depth_write_enable =
      description.depth_write_enable ? VK_TRUE : VK_FALSE;
  dynamic_state.depth_compare_op =
      VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                  uint32_t(description.depth_compare_op));
  dynamic_state.stencil_test_enable =
      description.stencil_test_enable ? VK_TRUE : VK_FALSE;
  dynamic_state.stencil_front.failOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_front_fail_op));
  dynamic_state.stencil_front.passOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_front_pass_op));
  dynamic_state.stencil_front.depthFailOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_front_depth_fail_op));
  dynamic_state.stencil_front.compareOp =
      VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                  uint32_t(description.stencil_front_compare_op));
  dynamic_state.stencil_front.compareMask = 0;
  dynamic_state.stencil_front.writeMask = 0;
  dynamic_state.stencil_front.reference = 0;
  dynamic_state.stencil_back.failOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_back_fail_op));
  dynamic_state.stencil_back.passOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_back_pass_op));
  dynamic_state.stencil_back.depthFailOp =
      VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                  uint32_t(description.stencil_back_depth_fail_op));
  dynamic_state.stencil_back.compareOp =
      VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                  uint32_t(description.stencil_back_compare_op));
  dynamic_state.stencil_back.compareMask = 0;
  dynamic_state.stencil_back.writeMask = 0;
  dynamic_state.stencil_back.reference = 0;

  // Color blend (per render target).
  uint32_t color_rts_used = description.render_pass_key.depth_and_color_used >> 1;
  dynamic_state.color_rts_used = color_rts_used;
  bool rt0_rgb_premult = false;
  bool rt0_a_premult = false;
  {
    SpirvShaderTranslator::Modification pixel_shader_modification(
        description.pixel_shader_modification);
    const bool r32_uint_output =
        pixel_shader_modification.GetR32UintOutputSlot() != UINT32_MAX;
    rt0_rgb_premult = !r32_uint_output &&
        pixel_shader_modification.pixel.rt0_blend_rgb_factor_for_premult !=
        xenos::BlendFactor::kOne;
    rt0_a_premult = !r32_uint_output &&
        pixel_shader_modification.pixel.rt0_blend_a_factor_for_premult !=
        xenos::BlendFactor::kOne;
  }
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    const PipelineRenderTarget& rt = description.render_targets[i];
    bool blend_enable =
        rt.src_color_blend_factor != PipelineBlendFactor::kOne ||
        rt.dst_color_blend_factor != PipelineBlendFactor::kZero ||
        rt.color_blend_op != xenos::BlendOp::kAdd ||
        rt.src_alpha_blend_factor != PipelineBlendFactor::kOne ||
        rt.dst_alpha_blend_factor != PipelineBlendFactor::kZero ||
        rt.alpha_blend_op != xenos::BlendOp::kAdd;
    dynamic_state.color_blend_enable[i] = blend_enable ? VK_TRUE : VK_FALSE;
    VkColorBlendEquationEXT& equation = dynamic_state.color_blend_equation[i];
    equation.srcColorBlendFactor =
        kBlendFactorMap[uint32_t(rt.src_color_blend_factor)];
    equation.dstColorBlendFactor =
        kBlendFactorMap[uint32_t(rt.dst_color_blend_factor)];
    equation.colorBlendOp = kBlendOpMap[uint32_t(rt.color_blend_op)];
    equation.srcAlphaBlendFactor =
        kBlendFactorMap[uint32_t(rt.src_alpha_blend_factor)];
    equation.dstAlphaBlendFactor =
        kBlendFactorMap[uint32_t(rt.dst_alpha_blend_factor)];
    equation.alphaBlendOp = kBlendOpMap[uint32_t(rt.alpha_blend_op)];
    // Mirror the static path's premultiplied-source-factor fixup for RT0.
    if (i == 0 && blend_enable) {
      if (rt0_rgb_premult) {
        equation.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
      }
      if (rt0_a_premult) {
        equation.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      }
    }
    dynamic_state.color_write_mask[i] =
        VkColorComponentFlags(rt.color_write_mask);
  }
}

bool VulkanPipelineCache::ArePipelineRequirementsMet(
    const PipelineDescription& description, const char** reason) const {
  auto reject = [reason](const char* why) {
    if (reason) {
      *reason = why;
    }
    return false;
  };
  VkShaderStageFlags vertex_shader_stage =
      Shader::IsHostVertexShaderTypeDomain(
          SpirvShaderTranslator::Modification(
              description.vertex_shader_modification)
              .vertex.host_vertex_shader_type)
          ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
          : VK_SHADER_STAGE_VERTEX_BIT;
  if (!(guest_shader_vertex_stages_ & vertex_shader_stage)) {
    return reject("vertex stage");
  }

  const ui::vulkan::VulkanDevice::Properties& device_properties =
      command_processor_.GetVulkanDevice()->properties();

  const auto vm = SpirvShaderTranslator::Modification(description.vertex_shader_modification);
  const auto pm = SpirvShaderTranslator::Modification(description.pixel_shader_modification);
  // Reject unsupported built-ins before entering the driver, including stored
  // pipeline descriptions from before software clipping was available.
  if (vm.vertex.user_clip_plane_count) {
    if (vm.vertex.user_clip_plane_cull) {
      if (!device_properties.shaderCullDistance) return reject("clip planes as cull distances");
    } else if (!device_properties.shaderClipDistance) {
      if (!cvars::vulkan_software_clip_planes || !device_properties.sampleRateShading ||
          vm.vertex.dynamic_addressable_register_count != 255 ||
          pm.pixel.dynamic_addressable_register_count < 126 ||
          description.geometry_shader != PipelineGeometryShader::kNone) {
        return reject("clip planes without clip distances (software clipping unavailable)");
      }
    }
  }
  if (vm.vertex.vertex_kill_and && !device_properties.shaderCullDistance) {
    return reject("vertex kill (AND) without cull distances");
  }

  if (!device_properties.geometryShader &&
      description.geometry_shader != PipelineGeometryShader::kNone) {
    return reject("geometry shader");
  }

  if (!device_properties.triangleFans &&
      description.primitive_topology ==
          PipelinePrimitiveTopology::kTriangleFan) {
    return reject("triangle fans");
  }

  if (!device_properties.depthClamp && description.depth_clamp_enable) {
    return reject("depth clamp");
  }

  if (!device_properties.pointPolygons &&
      description.polygon_mode == PipelinePolygonMode::kPoint) {
    return reject("point polygons");
  }

  if (!device_properties.fillModeNonSolid &&
      description.polygon_mode != PipelinePolygonMode::kFill) {
    return reject("non-solid fill mode");
  }

  assert_true(device_properties.independentBlend);

  if (!device_properties.constantAlphaColorBlendFactors) {
    uint32_t color_rts_remaining =
        description.render_pass_key.depth_and_color_used >> 1;
    uint32_t color_rt_index;
    while (xe::bit_scan_forward(color_rts_remaining, &color_rt_index)) {
      color_rts_remaining &= ~(uint32_t(1) << color_rt_index);
      const PipelineRenderTarget& color_rt =
          description.render_targets[color_rt_index];
      if (color_rt.src_color_blend_factor ==
              PipelineBlendFactor::kConstantAlpha ||
          color_rt.src_color_blend_factor ==
              PipelineBlendFactor::kOneMinusConstantAlpha ||
          color_rt.dst_color_blend_factor ==
              PipelineBlendFactor::kConstantAlpha ||
          color_rt.dst_color_blend_factor ==
              PipelineBlendFactor::kOneMinusConstantAlpha) {
        return reject("constant alpha blend factors");
      }
    }
  }

  return true;
}

VkShaderModule VulkanPipelineCache::GetGeometryShader(GeometryShaderKey key) {
  auto it = geometry_shaders_.find(key);
  if (it != geometry_shaders_.end()) {
    return it->second;
  }

  // When user clip planes are present, the max count is used to reduce
  // variants.
  std::vector<unsigned int> shader_code =
      BuildGuestPrimitiveGeometryShaderSpirv(
          BuiltinGeometryShaderType(uint32_t(key.type)), key.interpolator_count,
          key.user_clip_plane_count > 0 ? 6u : 0u,
          bool(key.user_clip_plane_cull), bool(key.has_vertex_kill_and),
          bool(key.has_point_size), bool(key.has_point_coordinates),
          spirv_version_, denorm_flush_to_zero_float32_,
          signed_zero_inf_nan_preserve_float32_, rounding_mode_rte_float32_);

  // With --dump_shaders, write the built-in GS SPIR-V for signature checks.
  if (!cvars::dump_shaders.empty() && !shader_code.empty()) {
    std::filesystem::path dir = std::filesystem::absolute(cvars::dump_shaders);
    std::filesystem::create_directories(dir);
    std::filesystem::path spirv_path =
        dir / fmt::format("shader_geometry_{:08X}.spirv.bin.geom", key.key);
    if (FILE* spirv_file = xe::filesystem::OpenFile(spirv_path, "wb")) {
      fwrite(shader_code.data(), sizeof(uint32_t), shader_code.size(),
             spirv_file);
      fclose(spirv_file);
    }
  }

  // Create the shader module, and store the handle even if creation fails not
  // to try to create it again later.
  VkShaderModule shader_module = ui::vulkan::util::CreateShaderModule(
      command_processor_.GetVulkanDevice(),
      reinterpret_cast<const uint32_t*>(shader_code.data()),
      sizeof(uint32_t) * shader_code.size());
  if (shader_module == VK_NULL_HANDLE) {
    XELOGE(
        "VulkanPipelineCache: Failed to create the primitive type geometry "
        "shader 0x{:08X}",
        key.key);
  }
  geometry_shaders_.emplace(key, shader_module);
  return shader_module;
}

VkShaderModule VulkanPipelineCache::GetTessellationControlShader(
    PipelineTessellationMode mode, PipelineTessellationPatchType patch_type,
    bool use_control_point_count) const {
  if (mode == PipelineTessellationMode::kNone ||
      patch_type == PipelineTessellationPatchType::kNone) {
    return VK_NULL_HANDLE;
  }

  switch (mode) {
    case PipelineTessellationMode::kDiscrete:
      if (patch_type == PipelineTessellationPatchType::kTriangle) {
        return use_control_point_count ? discrete_triangle_3cp_hs_
                                       : discrete_triangle_1cp_hs_;
      } else {
        return use_control_point_count ? discrete_quad_4cp_hs_
                                       : discrete_quad_1cp_hs_;
      }
    case PipelineTessellationMode::kContinuous:
      if (patch_type == PipelineTessellationPatchType::kTriangle) {
        return use_control_point_count ? continuous_triangle_3cp_hs_
                                       : continuous_triangle_1cp_hs_;
      } else {
        return use_control_point_count ? continuous_quad_4cp_hs_
                                       : continuous_quad_1cp_hs_;
      }
    case PipelineTessellationMode::kAdaptive:
      // Adaptive mode always uses per-corner control points.
      if (patch_type == PipelineTessellationPatchType::kTriangle) {
        return adaptive_triangle_hs_;
      } else {
        return adaptive_quad_hs_;
      }
    default:
      return VK_NULL_HANDLE;
  }
}

VkShaderModule VulkanPipelineCache::GetTessellationVertexShader(
    PipelineTessellationMode mode) const {
  if (mode == PipelineTessellationMode::kNone) {
    return VK_NULL_HANDLE;
  }
  // Adaptive mode reads edge factors from index buffer; other modes pass
  // vertex indices.
  return (mode == PipelineTessellationMode::kAdaptive)
             ? tessellation_adaptive_vs_
             : tessellation_indexed_vs_;
}

bool VulkanPipelineCache::EnsurePipelineCreatedWithInterpreterPlaceholder(
    const PipelineCreationArguments& creation_arguments) {
  VkShaderModule placeholder_ps =
      (cvars::async_shader_vs_interpreter_debug_color &&
       placeholder_color_pixel_shader_ != VK_NULL_HANDLE)
          ? placeholder_color_pixel_shader_
          : placeholder_pixel_shader_;
  return EnsurePipelineCreated(creation_arguments, placeholder_ps,
                               ucode_interpreter_vs_);
}

bool VulkanPipelineCache::EnsurePipelineCreated(
    const PipelineCreationArguments& creation_arguments,
    VkShaderModule fragment_shader_override,
    VkShaderModule vertex_shader_override) {
  // Check if we already have a pipeline.
  // If it's a placeholder and we're not creating another placeholder,
  // we need to replace it with the real pipeline.
  VkPipeline existing_pipeline =
      creation_arguments.pipeline->second.pipeline.load(
          std::memory_order_acquire);
  bool is_placeholder = creation_arguments.pipeline->second.is_placeholder.load(
      std::memory_order_acquire);
  bool creating_placeholder = fragment_shader_override != VK_NULL_HANDLE;

  if (existing_pipeline != VK_NULL_HANDLE) {
    if (!is_placeholder || creating_placeholder) {
      // Already have a real pipeline, or trying to create another placeholder.
      return true;
    }
    // Have a placeholder, and we're creating the real pipeline to replace it.
  }

  // This function preferably should validate the description to prevent
  // unsupported behavior that may be dangerous/crashing because pipelines can
  // be created from the disk storage.

  if (creation_arguments.pixel_shader) {
    XELOGGPU("Creating graphics pipeline state with VS {:016X}, PS {:016X}",
             creation_arguments.vertex_shader->shader().ucode_data_hash(),
             creation_arguments.pixel_shader->shader().ucode_data_hash());
  } else {
    XELOGGPU("Creating graphics pipeline state with VS {:016X}",
             creation_arguments.vertex_shader->shader().ucode_data_hash());
  }

  const PipelineDescription& description = creation_arguments.pipeline->first;
  if (!ArePipelineRequirementsMet(description)) {
    assert_always(
        "When creating a new pipeline, the description must not require "
        "unsupported features, and when loading the pipeline storage, "
        "pipelines with unsupported features must be filtered out");
    return false;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();

  bool edram_fragment_shader_interlock =
      render_target_cache_.GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;

  bool is_tessellated =
      description.tessellation_mode != PipelineTessellationMode::kNone;

  // Up to 5 shader stages: VS, TCS, TES, GS, FS.
  std::array<VkPipelineShaderStageCreateInfo, 5> shader_stages;
  uint32_t shader_stage_count = 0;

  // Vertex shader or tessellation evaluation shader. The interpreter
  // placeholder substitutes its own fixed VS module, so the guest VS is
  // intentionally not translated yet in that case.
  if (vertex_shader_override == VK_NULL_HANDLE) {
    assert_true(creation_arguments.vertex_shader->is_translated());
    if (!creation_arguments.vertex_shader->is_valid()) {
      return false;
    }
  }

  if (is_tessellated) {
    // For tessellation: use our pre-compiled VS for passing data to TCS,
    // then TCS (hull shader), then the translated Xenos vertex shader as TES
    // (domain shader).

    // Tessellation vertex shader (passes indices to TCS).
    VkPipelineShaderStageCreateInfo& shader_stage_tess_vs =
        shader_stages[shader_stage_count++];
    shader_stage_tess_vs.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_tess_vs.pNext = nullptr;
    shader_stage_tess_vs.flags = 0;
    shader_stage_tess_vs.stage = VK_SHADER_STAGE_VERTEX_BIT;
    shader_stage_tess_vs.module = creation_arguments.tessellation_vertex_shader;
    shader_stage_tess_vs.pName = "main";
    shader_stage_tess_vs.pSpecializationInfo = nullptr;

    // Tessellation control shader (hull shader).
    VkPipelineShaderStageCreateInfo& shader_stage_tcs =
        shader_stages[shader_stage_count++];
    shader_stage_tcs.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_tcs.pNext = nullptr;
    shader_stage_tcs.flags = 0;
    shader_stage_tcs.stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    shader_stage_tcs.module = creation_arguments.tessellation_control_shader;
    shader_stage_tcs.pName = "main";
    shader_stage_tcs.pSpecializationInfo = nullptr;

    // Tessellation evaluation shader (domain shader) - the translated Xenos
    // vertex shader.
    VkPipelineShaderStageCreateInfo& shader_stage_tes =
        shader_stages[shader_stage_count++];
    shader_stage_tes.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_tes.pNext = nullptr;
    shader_stage_tes.flags = 0;
    shader_stage_tes.stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    // GetOrCreateShaderModule, not shader_module(): the module is created
    // lazily after is_translated() is set, and another thread may have
    // translated the VS without creating the module yet, so shader_module()
    // could still be null.
    shader_stage_tes.module =
        creation_arguments.vertex_shader->GetOrCreateShaderModule();
    if (shader_stage_tes.module == VK_NULL_HANDLE) {
      return false;
    }
    shader_stage_tes.pName = "main";
    shader_stage_tes.pSpecializationInfo = nullptr;
  } else {
    // Non-tessellated: standard vertex shader.
    VkPipelineShaderStageCreateInfo& shader_stage_vertex =
        shader_stages[shader_stage_count++];
    shader_stage_vertex.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_vertex.pNext = nullptr;
    shader_stage_vertex.flags = 0;
    shader_stage_vertex.stage = VK_SHADER_STAGE_VERTEX_BIT;
    // GetOrCreateShaderModule, not shader_module() - see the TES note above.
    shader_stage_vertex.module =
        vertex_shader_override != VK_NULL_HANDLE
            ? vertex_shader_override
            : creation_arguments.vertex_shader->GetOrCreateShaderModule();
    if (shader_stage_vertex.module == VK_NULL_HANDLE) {
      return false;
    }
    shader_stage_vertex.pName = "main";
    shader_stage_vertex.pSpecializationInfo = nullptr;
  }

  // Geometry shader.
  if (creation_arguments.geometry_shader != VK_NULL_HANDLE) {
    VkPipelineShaderStageCreateInfo& shader_stage_geometry =
        shader_stages[shader_stage_count++];
    shader_stage_geometry.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_geometry.pNext = nullptr;
    shader_stage_geometry.flags = 0;
    shader_stage_geometry.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    shader_stage_geometry.module = creation_arguments.geometry_shader;
    shader_stage_geometry.pName = "main";
    shader_stage_geometry.pSpecializationInfo = nullptr;
  }
  // Fragment shader.
  VkPipelineShaderStageCreateInfo& shader_stage_fragment =
      shader_stages[shader_stage_count++];
  shader_stage_fragment.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  shader_stage_fragment.pNext = nullptr;
  shader_stage_fragment.flags = 0;
  shader_stage_fragment.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  shader_stage_fragment.module = VK_NULL_HANDLE;
  shader_stage_fragment.pName = "main";
  shader_stage_fragment.pSpecializationInfo = nullptr;
  // The texture sign classes (spirv_texture_sign_specialization) - entries
  // for constants a shader doesn't have are ignored.
  VkSpecializationMapEntry texture_sign_class_map_entries
      [SpirvShaderTranslator::kTextureSignClassFetchConstantCount + 1];
  uint32_t texture_sign_class_values
      [SpirvShaderTranslator::kTextureSignClassFetchConstantCount + 1];
  VkSpecializationInfo texture_sign_class_specialization_info;
  if (fragment_shader_override != VK_NULL_HANDLE) {
    // Use the override shader (for placeholder pipelines).
    shader_stage_fragment.module = fragment_shader_override;
  } else if (creation_arguments.pixel_shader) {
    assert_true(creation_arguments.pixel_shader->is_translated());
    if (!creation_arguments.pixel_shader->is_valid()) {
      return false;
    }
    shader_stage_fragment.module =
        creation_arguments.pixel_shader->GetOrCreateShaderModule();
    if (shader_stage_fragment.module == VK_NULL_HANDLE) {
      return false;
    }
    uint32_t texture_sign_class_count = 0;
    for (uint32_t i = 0;
         i < SpirvShaderTranslator::kTextureSignClassFetchConstantCount; ++i) {
      uint32_t sign_class = (description.texture_sign_classes >> (2 * i)) & 3;
      if (!sign_class) {
        continue;
      }
      VkSpecializationMapEntry& map_entry =
          texture_sign_class_map_entries[texture_sign_class_count];
      map_entry.constantID =
          SpirvShaderTranslator::kSpecIdTextureSignClassFirst + i;
      map_entry.offset = sizeof(uint32_t) * texture_sign_class_count;
      map_entry.size = sizeof(uint32_t);
      texture_sign_class_values[texture_sign_class_count++] = sign_class;
    }
    // spirv_texture_exp_adjust_specialization.
    if (description.texture_exp_adjust_zero) {
      VkSpecializationMapEntry& map_entry =
          texture_sign_class_map_entries[texture_sign_class_count];
      map_entry.constantID = SpirvShaderTranslator::kSpecIdTextureExpAdjustZero;
      map_entry.offset = sizeof(uint32_t) * texture_sign_class_count;
      map_entry.size = sizeof(VkBool32);
      texture_sign_class_values[texture_sign_class_count++] = VK_TRUE;
    }
    if (texture_sign_class_count) {
      texture_sign_class_specialization_info.mapEntryCount =
          texture_sign_class_count;
      texture_sign_class_specialization_info.pMapEntries =
          texture_sign_class_map_entries;
      texture_sign_class_specialization_info.dataSize =
          sizeof(uint32_t) * texture_sign_class_count;
      texture_sign_class_specialization_info.pData = texture_sign_class_values;
      shader_stage_fragment.pSpecializationInfo =
          &texture_sign_class_specialization_info;
    }
  } else {
    if (edram_fragment_shader_interlock) {
      shader_stage_fragment.module = depth_only_fragment_shader_;
    } else if (render_target_cache_.depth_float24_convert_in_pixel_shader() &&
               (description.depth_write_enable ||
                description.depth_compare_op !=
                    xenos::CompareFunction::kAlways) &&
               (description.render_pass_key.depth_and_color_used & 0b1) &&
               description.render_pass_key.depth_format ==
                   xenos::DepthRenderTargetFormat::kD24FS8) {
      // No guest pixel shader, but depth matters and the host buffer is
      // float24 - bind a substitute that converts gl_FragCoord.z so the
      // depth buffer encoding stays consistent with PS-converted draws.
      shader_stage_fragment.module = render_target_cache_.depth_float24_round()
                                         ? float24_round_fragment_shader_
                                         : float24_truncate_fragment_shader_;
    }
  }
  if (shader_stage_fragment.module == VK_NULL_HANDLE) {
    --shader_stage_count;
  }

  VkPipelineVertexInputStateCreateInfo vertex_input_state = {};
  vertex_input_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

  VkPipelineInputAssemblyStateCreateInfo input_assembly_state;
  input_assembly_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  input_assembly_state.pNext = nullptr;
  input_assembly_state.flags = 0;
  switch (description.primitive_topology) {
    case PipelinePrimitiveTopology::kPointList:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      assert_false(description.primitive_restart);
      if (description.primitive_restart) {
        return false;
      }
      break;
    case PipelinePrimitiveTopology::kLineList:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      assert_false(description.primitive_restart);
      if (description.primitive_restart) {
        return false;
      }
      break;
    case PipelinePrimitiveTopology::kLineStrip:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleList:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      assert_false(description.primitive_restart);
      if (description.primitive_restart) {
        return false;
      }
      break;
    case PipelinePrimitiveTopology::kTriangleStrip:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleFan:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      break;
    case PipelinePrimitiveTopology::kLineListWithAdjacency:
      input_assembly_state.topology =
          VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
      assert_false(description.primitive_restart);
      if (description.primitive_restart) {
        return false;
      }
      break;
    case PipelinePrimitiveTopology::kPatchList:
      input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
      assert_false(description.primitive_restart);
      if (description.primitive_restart) {
        return false;
      }
      break;
    default:
      assert_unhandled_case(description.primitive_topology);
      return false;
  }
  input_assembly_state.primitiveRestartEnable =
      description.primitive_restart ? VK_TRUE : VK_FALSE;
  // When topology is dynamic but may not cross its class, the description was
  // canonicalized to kPointList with the real class kept in topology_class.
  // The pipeline must be baked with a topology of that class so dynamic
  // topology stays within it (Vulkan ignores the concrete value otherwise).
  const DynamicStateCapabilities& dyn_caps = dynamic_state_capabilities_;
  if (dyn_caps.extended_dynamic_state &&
      !dyn_caps.primitive_topology_unrestricted) {
    switch (description.topology_class) {
      case 0:
        input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        break;
      case 1:
        input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        break;
      case 3:
        input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        break;
      default:
        input_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        break;
    }
  }

  VkPipelineViewportStateCreateInfo viewport_state;
  viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport_state.pNext = nullptr;
  viewport_state.flags = 0;
  viewport_state.viewportCount = 1;
  viewport_state.pViewports = nullptr;
  viewport_state.scissorCount = 1;
  viewport_state.pScissors = nullptr;

  VkPipelineRasterizationStateCreateInfo rasterization_state = {};
  rasterization_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rasterization_state.depthClampEnable =
      description.depth_clamp_enable ? VK_TRUE : VK_FALSE;
  switch (description.polygon_mode) {
    case PipelinePolygonMode::kFill:
      rasterization_state.polygonMode = VK_POLYGON_MODE_FILL;
      break;
    case PipelinePolygonMode::kLine:
      rasterization_state.polygonMode = VK_POLYGON_MODE_LINE;
      break;
    case PipelinePolygonMode::kPoint:
      rasterization_state.polygonMode = VK_POLYGON_MODE_POINT;
      break;
    default:
      assert_unhandled_case(description.polygon_mode);
      return false;
  }
  rasterization_state.cullMode = VK_CULL_MODE_NONE;
  if (description.cull_front) {
    rasterization_state.cullMode |= VK_CULL_MODE_FRONT_BIT;
  }
  if (description.cull_back) {
    rasterization_state.cullMode |= VK_CULL_MODE_BACK_BIT;
  }
  rasterization_state.frontFace = description.front_face_clockwise
                                      ? VK_FRONT_FACE_CLOCKWISE
                                      : VK_FRONT_FACE_COUNTER_CLOCKWISE;
  // Depth bias is dynamic (even toggling - pipeline creation is expensive).
  // "If no depth attachment is present, r is undefined" in the depth bias
  // formula, though Z has no effect on anything if a depth attachment is not
  // used (the guest shader can't access Z), enabling only when there's a
  // depth / stencil attachment for correctness.
  rasterization_state.depthBiasEnable =
      (!edram_fragment_shader_interlock &&
       (description.render_pass_key.depth_and_color_used & 0b1))
          ? VK_TRUE
          : VK_FALSE;
  // TODO(Triang3l): Wide lines.
  rasterization_state.lineWidth = 1.0f;

  VkSampleMask sample_mask = UINT32_MAX;
  VkPipelineMultisampleStateCreateInfo multisample_state = {};
  multisample_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  if (render_target_cache_.msaa_single_sample_rasterization()) {
    // The images are single-sampled, and so is the rasterization into them.
    multisample_state.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  } else if (description.render_pass_key.msaa_samples ==
                 xenos::MsaaSamples::k2X &&
             !render_target_cache_.IsMsaa2xSupported(
          !edram_fragment_shader_interlock &&
          description.render_pass_key.depth_and_color_used != 0)) {
    // Using sample 0 as 0 and 3 as 1 for 2x instead (not exactly the same
    // sample locations, but still top-left and bottom-right - however, this can
    // be adjusted with custom sample locations).
    multisample_state.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
    sample_mask = 0b1001;
    // TODO(Triang3l): Research sample mask behavior without attachments (in
    // Direct3D, it's completely ignored in this case).
    multisample_state.pSampleMask = &sample_mask;
  } else {
    multisample_state.rasterizationSamples = VkSampleCountFlagBits(
        uint32_t(1) << uint32_t(description.render_pass_key.msaa_samples));
  }

  VkPipelineDepthStencilStateCreateInfo depth_stencil_state = {};
  depth_stencil_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  depth_stencil_state.pNext = nullptr;
  if (!edram_fragment_shader_interlock) {
    if (description.depth_write_enable ||
        description.depth_compare_op != xenos::CompareFunction::kAlways) {
      depth_stencil_state.depthTestEnable = VK_TRUE;
      depth_stencil_state.depthWriteEnable =
          description.depth_write_enable ? VK_TRUE : VK_FALSE;
      depth_stencil_state.depthCompareOp =
          VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                      uint32_t(description.depth_compare_op));
    }
    if (description.stencil_test_enable) {
      depth_stencil_state.stencilTestEnable = VK_TRUE;
      depth_stencil_state.front.failOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_front_fail_op));
      depth_stencil_state.front.passOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_front_pass_op));
      depth_stencil_state.front.depthFailOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_front_depth_fail_op));
      depth_stencil_state.front.compareOp =
          VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                      uint32_t(description.stencil_front_compare_op));
      depth_stencil_state.back.failOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_back_fail_op));
      depth_stencil_state.back.passOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_back_pass_op));
      depth_stencil_state.back.depthFailOp =
          VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) +
                      uint32_t(description.stencil_back_depth_fail_op));
      depth_stencil_state.back.compareOp =
          VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                      uint32_t(description.stencil_back_compare_op));
    }
    // The masks are always dynamic here, so the spec ignores these values, but
    // Arm drivers before r43 break the dynamic write mask with discard / alpha
    // to coverage when the static one is 0 (ANGLE
    // useNonZeroStencilWriteMaskStaticState).
    depth_stencil_state.front.compareMask = 0xFF;
    depth_stencil_state.front.writeMask = 0xFF;
    depth_stencil_state.back.compareMask = 0xFF;
    depth_stencil_state.back.writeMask = 0xFF;
  }

  VkPipelineColorBlendStateCreateInfo color_blend_state = {};
  color_blend_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  VkPipelineColorBlendAttachmentState
      color_blend_attachments[xenos::kMaxColorRenderTargets] = {};
  if (!edram_fragment_shader_interlock) {
    uint32_t color_rts_used =
        description.render_pass_key.depth_and_color_used >> 1;
    {
      static constexpr VkBlendFactor kBlendFactorMap[] = {
          VK_BLEND_FACTOR_ZERO,
          VK_BLEND_FACTOR_ONE,
          VK_BLEND_FACTOR_SRC_COLOR,
          VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
          VK_BLEND_FACTOR_DST_COLOR,
          VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
          VK_BLEND_FACTOR_SRC_ALPHA,
          VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
          VK_BLEND_FACTOR_DST_ALPHA,
          VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
          VK_BLEND_FACTOR_CONSTANT_COLOR,
          VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
          VK_BLEND_FACTOR_CONSTANT_ALPHA,
          VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
          VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
      };
      // 8 entries for safety since 3 bits from the guest are passed directly.
      static constexpr VkBlendOp kBlendOpMap[] = {VK_BLEND_OP_ADD,
                                                  VK_BLEND_OP_SUBTRACT,
                                                  VK_BLEND_OP_MIN,
                                                  VK_BLEND_OP_MAX,
                                                  VK_BLEND_OP_REVERSE_SUBTRACT,
                                                  VK_BLEND_OP_ADD,
                                                  VK_BLEND_OP_ADD,
                                                  VK_BLEND_OP_ADD};
      // Check if the shader pre-multiplies by blend factors for MIN/MAX.
      SpirvShaderTranslator::Modification pixel_shader_modification(
          description.pixel_shader_modification);
      const bool r32_uint_output =
          pixel_shader_modification.GetR32UintOutputSlot() != UINT32_MAX;
      bool rt0_rgb_premult = !r32_uint_output &&
          pixel_shader_modification.pixel.rt0_blend_rgb_factor_for_premult !=
          xenos::BlendFactor::kOne;
      bool rt0_a_premult = !r32_uint_output &&
          pixel_shader_modification.pixel.rt0_blend_a_factor_for_premult !=
          xenos::BlendFactor::kOne;

      uint32_t color_rts_remaining = color_rts_used;
      uint32_t color_rt_index;
      while (xe::bit_scan_forward(color_rts_remaining, &color_rt_index)) {
        color_rts_remaining &= ~(uint32_t(1) << color_rt_index);
        VkPipelineColorBlendAttachmentState& color_blend_attachment =
            color_blend_attachments[color_rt_index];
        const PipelineRenderTarget& color_rt =
            description.render_targets[color_rt_index];
        if (color_rt.src_color_blend_factor != PipelineBlendFactor::kOne ||
            color_rt.dst_color_blend_factor != PipelineBlendFactor::kZero ||
            color_rt.color_blend_op != xenos::BlendOp::kAdd ||
            color_rt.src_alpha_blend_factor != PipelineBlendFactor::kOne ||
            color_rt.dst_alpha_blend_factor != PipelineBlendFactor::kZero ||
            color_rt.alpha_blend_op != xenos::BlendOp::kAdd) {
          color_blend_attachment.blendEnable = VK_TRUE;
          color_blend_attachment.srcColorBlendFactor =
              kBlendFactorMap[uint32_t(color_rt.src_color_blend_factor)];
          color_blend_attachment.dstColorBlendFactor =
              kBlendFactorMap[uint32_t(color_rt.dst_color_blend_factor)];
          color_blend_attachment.colorBlendOp =
              kBlendOpMap[uint32_t(color_rt.color_blend_op)];
          color_blend_attachment.srcAlphaBlendFactor =
              kBlendFactorMap[uint32_t(color_rt.src_alpha_blend_factor)];
          color_blend_attachment.dstAlphaBlendFactor =
              kBlendFactorMap[uint32_t(color_rt.dst_alpha_blend_factor)];
          color_blend_attachment.alphaBlendOp =
              kBlendOpMap[uint32_t(color_rt.alpha_blend_op)];

          // If the shader pre-multiplies by the source blend factor for RT0
          // MIN/MAX, set the pipeline source factor to ONE since it's already
          // applied in the shader.
          if (color_rt_index == 0) {
            if (rt0_rgb_premult) {
              color_blend_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            }
            if (rt0_a_premult) {
              color_blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            }
          }
        }
        color_blend_attachment.colorWriteMask =
            VkColorComponentFlags(color_rt.color_write_mask);
      }
    }
    color_blend_state.attachmentCount = 32 - xe::lzcnt(color_rts_used);
    color_blend_state.pAttachments = color_blend_attachments;
  }

  std::array<VkDynamicState, 28> dynamic_states;
  VkPipelineDynamicStateCreateInfo dynamic_state;
  dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic_state.pNext = nullptr;
  dynamic_state.flags = 0;
  dynamic_state.dynamicStateCount = 0;
  dynamic_state.pDynamicStates = dynamic_states.data();
  // Regardless of whether some of this state actually has any effect on the
  // pipeline, marking all as dynamic because otherwise, binding any pipeline
  // with such state not marked as dynamic will cause the dynamic state to be
  // invalidated (again, even if it has no effect).
  dynamic_states[dynamic_state.dynamicStateCount++] = VK_DYNAMIC_STATE_VIEWPORT;
  dynamic_states[dynamic_state.dynamicStateCount++] = VK_DYNAMIC_STATE_SCISSOR;
  if (!edram_fragment_shader_interlock) {
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_DEPTH_BIAS;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_BLEND_CONSTANTS;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_STENCIL_REFERENCE;
  }
  if (dyn_caps.fragment_shading_rate) {
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
  }
  // Extended dynamic state - must exactly match the fields canonicalized out of
  // the pipeline key (see CanonicalizePipelineDescription) and emitted per draw
  // by VulkanCommandProcessor::UpdateDynamicState.
  if (dyn_caps.extended_dynamic_state) {
    // EDS1 / EDS2 (core in Vulkan 1.3).
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_CULL_MODE;
    dynamic_states[dynamic_state.dynamicStateCount++] =
        VK_DYNAMIC_STATE_FRONT_FACE;
    if (!edram_fragment_shader_interlock) {
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_STENCIL_OP;
    }
    // EDS3 sub-features (each gated separately).
    if (dyn_caps.depth_clamp_enable) {
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    }
    if (dyn_caps.polygon_mode) {
      dynamic_states[dynamic_state.dynamicStateCount++] =
          VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    }
    if (!edram_fragment_shader_interlock) {
      if (dyn_caps.color_blend_enable) {
        dynamic_states[dynamic_state.dynamicStateCount++] =
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
      }
      if (dyn_caps.color_blend_equation) {
        dynamic_states[dynamic_state.dynamicStateCount++] =
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
      }
      if (dyn_caps.color_write_mask) {
        dynamic_states[dynamic_state.dynamicStateCount++] =
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
      }
    }
  }
  assert_true(dynamic_state.dynamicStateCount <= dynamic_states.size());

  // Tessellation state (only used when tessellation is active).
  VkPipelineTessellationStateCreateInfo tessellation_state = {};
  tessellation_state.sType =
      VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
  if (is_tessellated) {
    // Determine patch control point count based on mode and patch type.
    // For adaptive mode, we use the actual patch corner count (3 for triangles,
    // 4 for quads) since each control point has its own edge factor.
    // For discrete/continuous modes, we use 1 control point (the Xenos vertex
    // shader receives the patch index and computes all corners internally).
    if (description.tessellation_mode == PipelineTessellationMode::kAdaptive) {
      tessellation_state.patchControlPoints =
          (description.tessellation_patch ==
           PipelineTessellationPatchType::kTriangle)
              ? 3
              : 4;
    } else {
      tessellation_state.patchControlPoints = 1;
    }
  }

  // Dynamic rendering support (VK_KHR_dynamic_rendering / Vulkan 1.3).
  VkPipelineRenderingCreateInfo pipeline_rendering_create_info = {};
  VkFormat color_attachment_formats[xenos::kMaxColorRenderTargets] = {};
  bool use_dynamic_rendering = cvars::vulkan_dynamic_rendering &&
                               vulkan_device->properties().dynamicRendering;

  if (use_dynamic_rendering) {
    pipeline_rendering_create_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    VulkanRenderTargetCache::RenderPassKey key =
        creation_arguments.render_pass_key;

    // Set up color attachment formats.
    uint32_t color_attachment_count = 0;
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (key.depth_and_color_used & (1 << (1 + i))) {
        color_attachment_formats[i] =
            render_target_cache_.GetColorRenderPassVulkanFormat(key, i);
        color_attachment_count = i + 1;
      }
    }
    pipeline_rendering_create_info.colorAttachmentCount =
        color_attachment_count;
    pipeline_rendering_create_info.pColorAttachmentFormats =
        color_attachment_formats;

    // Set up depth/stencil format.
    if (key.depth_and_color_used & 0b1) {
      VkFormat depth_format =
          render_target_cache_.GetDepthVulkanFormat(key.depth_format);
      pipeline_rendering_create_info.depthAttachmentFormat = depth_format;
      pipeline_rendering_create_info.stencilAttachmentFormat = depth_format;
    }
  }

  VkGraphicsPipelineCreateInfo pipeline_create_info;
  pipeline_create_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  pipeline_create_info.pNext =
      use_dynamic_rendering ? &pipeline_rendering_create_info : nullptr;
  pipeline_create_info.flags = 0;
  pipeline_create_info.stageCount = shader_stage_count;
  pipeline_create_info.pStages = shader_stages.data();
  pipeline_create_info.pVertexInputState = &vertex_input_state;
  pipeline_create_info.pInputAssemblyState = &input_assembly_state;
  pipeline_create_info.pTessellationState =
      is_tessellated ? &tessellation_state : nullptr;
  pipeline_create_info.pViewportState = &viewport_state;
  pipeline_create_info.pRasterizationState = &rasterization_state;
  pipeline_create_info.pMultisampleState = &multisample_state;
  pipeline_create_info.pDepthStencilState = &depth_stencil_state;
  pipeline_create_info.pColorBlendState = &color_blend_state;
  pipeline_create_info.pDynamicState = &dynamic_state;
  pipeline_create_info.layout =
      creation_arguments.pipeline->second.pipeline_layout
          .load(std::memory_order_acquire)
          ->GetPipelineLayout();
  pipeline_create_info.renderPass =
      use_dynamic_rendering ? VK_NULL_HANDLE : creation_arguments.render_pass;
  pipeline_create_info.subpass = 0;
  pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  pipeline_create_info.basePipelineIndex = -1;

  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  // Count this pipeline compile for the debug overlay's "compiling" counter
  // (decremented automatically when this scope exits).
  xe::ScopedShaderCompile compile_guard;
  bool profile = cvars::shader_profiling;
  std::chrono::steady_clock::time_point pso_create_start;
  if (profile) {
    pso_create_start = std::chrono::steady_clock::now();
  }
  if (profile) {
    // Record the input before entering the driver so a compiler crash can be
    // attributed to a shader variant rather than the last completed pipeline.
    XELOGI("shader_profiling: pipeline begin VS {:016X}/{:016X} PS "
           "{:016X}/{:016X} gs={} tess={} stages={}",
           creation_arguments.vertex_shader->shader().ucode_data_hash(),
           creation_arguments.vertex_shader->modification(),
           creation_arguments.pixel_shader
               ? creation_arguments.pixel_shader->shader().ucode_data_hash() : 0,
           creation_arguments.pixel_shader
               ? creation_arguments.pixel_shader->modification() : 0,
           uint32_t(description.geometry_shader), is_tessellated,
           shader_stage_count);
  }
  // A loaded cache can supply thousands of already-cached pipelines. A
  // successful creation alone does not mean new compile data was added: marking
  // every cache hit dirty repeatedly serialized hundreds of MB on Mali. Only
  // the whole-pipeline APPLICATION cache-hit signal is sufficient here; valid
  // per-stage feedback or the driver's own internal cache are not used.
  VkPipelineCreationFeedback cache_feedback = {};
  VkPipelineCreationFeedbackCreateInfo cache_feedback_info = {};
  const bool request_cache_feedback =
      cvars::vulkan_pipeline_cache_hit_feedback &&
      vulkan_device->properties().apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0);
  if (request_cache_feedback) {
    cache_feedback_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
    cache_feedback_info.pNext = pipeline_create_info.pNext;
    cache_feedback_info.pPipelineCreationFeedback = &cache_feedback;
    // Stage feedback is optional; request only the whole-pipeline result.
    pipeline_create_info.pNext = &cache_feedback_info;
  }
  VkPipeline pipeline;
  VkResult result;
  // Paired with "Pipeline created": a creation the driver never returns from
  // (seen on Mali r49 with Dead or Alive Xtreme 2) is the one left unpaired.
  XELOGI("Pipeline creating ({}) for VS {:016X}, PS {:016X}",
         creating_placeholder ? "placeholder" : "real",
         creation_arguments.vertex_shader->shader().ucode_data_hash(),
         creation_arguments.pixel_shader
             ? creation_arguments.pixel_shader->shader().ucode_data_hash()
             : 0);
  bool feedback_valid = false;
  bool application_cache_hit = false;
  {
    // The startup cache may be swapped for the runtime one; a creation, and
    // the dirty mark of the cache it went to, never straddle the swap.
    std::shared_lock<std::shared_mutex> cache_lock(
        vk_pipeline_cache_handle_mutex_);
    const VkPipelineCache creation_cache = vk_pipeline_cache_;
    result = dfn.vkCreateGraphicsPipelines(device, creation_cache, 1,
                                           &pipeline_create_info,
                                           kPipelineAllocator(), &pipeline);
    if (result == VK_SUCCESS) {
      feedback_valid =
          request_cache_feedback &&
          (cache_feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT);
      application_cache_hit =
          feedback_valid && creation_cache != VK_NULL_HANDLE &&
          (cache_feedback.flags &
           VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
      if (!application_cache_hit) {
        // Do not clear an earlier miss when a later pipeline hits the cache.
        vk_pipeline_cache_dirty_.store(true, std::memory_order_relaxed);
      }
    }
  }
  if (result == VK_SUCCESS) {
    if (request_cache_feedback) {
      if (application_cache_hit) {
        vk_pipeline_cache_feedback_hits_.fetch_add(1, std::memory_order_relaxed);
      } else if (feedback_valid) {
        vk_pipeline_cache_feedback_misses_.fetch_add(1,
                                                     std::memory_order_relaxed);
      } else {
        vk_pipeline_cache_feedback_invalid_.fetch_add(1,
                                                      std::memory_order_relaxed);
      }
      uint64_t feedback_count =
          vk_pipeline_cache_feedback_count_.fetch_add(1,
                                                      std::memory_order_relaxed) +
          1;
      if (cvars::log_vk_memory && !(feedback_count % 256)) {
        XELOGI("VkPipelineCacheFeedback: hits={} misses={} invalid={} "
               "(whole-pipeline application cache)",
               vk_pipeline_cache_feedback_hits_.load(std::memory_order_relaxed),
               vk_pipeline_cache_feedback_misses_.load(std::memory_order_relaxed),
               vk_pipeline_cache_feedback_invalid_.load(
                   std::memory_order_relaxed));
      }
    }
    if (profile) {
      // Driver SPIR-V->ISA compile + link time.
      XELOGI(
          "shader_profiling: pipeline create ({}) VS {:016X} PS {:016X} {:.3f} "
          "ms",
          creating_placeholder ? "placeholder" : "real",
          creation_arguments.vertex_shader->shader().ucode_data_hash(),
          creation_arguments.pixel_shader
              ? creation_arguments.pixel_shader->shader().ucode_data_hash()
              : 0,
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - pso_create_start)
              .count());
    }
  }
  if (result != VK_SUCCESS) {
    if (creation_arguments.pixel_shader) {
      XELOGE(
          "Failed to create graphics pipeline with VS {:016X}, PS {:016X} "
          "(tessellated={}, result={})",
          creation_arguments.vertex_shader->shader().ucode_data_hash(),
          creation_arguments.pixel_shader->shader().ucode_data_hash(),
          is_tessellated, static_cast<int>(result));
    } else {
      XELOGE(
          "Failed to create graphics pipeline with VS {:016X} "
          "(tessellated={}, result={})",
          creation_arguments.vertex_shader->shader().ucode_data_hash(),
          is_tessellated, static_cast<int>(result));
    }
    return false;
  }

  // Publish the new pipeline. Each slot is normally created exactly once, but
  // if a concurrent create slipped through (e.g. the storage preload and a
  // draw racing on the same description), defer the destruction of the
  // replaced handle until the GPU is done with any submission that may
  // reference it.
  //
  // Record the placeholder handle before publishing it, so a draw that observes
  // this pipeline handle also observes it as the placeholder (see Pipeline::
  // placeholder_pipeline). Stored before the exchange so the release on the
  // exchange carries it.
  if (creating_placeholder) {
    creation_arguments.pipeline->second.placeholder_pipeline.store(
        pipeline, std::memory_order_release);
  }
  VkPipeline old_pipeline =
      creation_arguments.pipeline->second.pipeline.exchange(
          pipeline, std::memory_order_acq_rel);
  if (old_pipeline != VK_NULL_HANDLE) {
    uint64_t current_submission = command_processor_.GetCurrentSubmission();
    {
      std::lock_guard<std::mutex> lock(deferred_destroy_mutex_);
      deferred_destroy_pipelines_.emplace_back(old_pipeline,
                                               current_submission);
    }
  }

  // Mark as no longer a placeholder (for the case where we just created real).
  if (!creating_placeholder) {
    creation_arguments.pipeline->second.is_placeholder.store(
        false, std::memory_order_release);
    cp_wait_stats::pipelines_created.fetch_add(1, std::memory_order_relaxed);
    if (creation_arguments.pipeline->second.storage_write_pending.exchange(
            false, std::memory_order_acq_rel) &&
        storage_writer_.is_active()) {
      const PipelineDescription& created_description =
          creation_arguments.pipeline->first;
      PipelineStoredDescription stored_description;
      stored_description.description_hash = created_description.GetHash();
      std::memcpy(&stored_description.description, &created_description,
                  sizeof(created_description));
      storage_writer_.QueuePipelineWrite(stored_description);
      pipeline_storage_file_flush_needed_ = true;
    }
    XELOGI("Pipeline created for VS {:016X}, PS {:016X}",
           creation_arguments.vertex_shader->shader().ucode_data_hash(),
           creation_arguments.pixel_shader
               ? creation_arguments.pixel_shader->shader().ucode_data_hash()
               : 0);
  }

  return true;
}

void VulkanPipelineCache::ProcessDeferredDestructions() {
  std::vector<VkPipeline> pipelines_to_destroy;

  uint64_t completed_submission = command_processor_.GetCompletedSubmission();

  {
    std::lock_guard<std::mutex> lock(deferred_destroy_mutex_);
    if (deferred_destroy_pipelines_.empty()) {
      return;
    }

    // Only destroy pipelines whose submission has completed on the GPU.
    // Keep pipelines that are still potentially in-flight.
    auto it = deferred_destroy_pipelines_.begin();
    while (it != deferred_destroy_pipelines_.end()) {
      if (it->second <= completed_submission) {
        // This submission has completed, safe to destroy.
        pipelines_to_destroy.push_back(it->first);
        it = deferred_destroy_pipelines_.erase(it);
      } else {
        ++it;
      }
    }
  }

  if (pipelines_to_destroy.empty()) {
    return;
  }

  // Destroy pipelines now that we know GPU is done with them.
  const ui::vulkan::VulkanDevice* vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  VkDevice device = vulkan_device->device();

  for (VkPipeline pipeline : pipelines_to_destroy) {
    if (pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, pipeline, kPipelineAllocator());
    }
  }
}

void VulkanPipelineCache::InitializeShaderStorage(
    const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
    std::function<void()> completion_callback) {
  ShutdownShaderStorage();

  shader_storage_title_id_ = title_id;

  if (!blocking) {
    startup_loading_ = true;
    if (completion_callback) {
      completion_callback = [this, orig = std::move(completion_callback)]() {
        startup_loading_ = false;
        orig();
      };
    } else {
      completion_callback = [this]() { startup_loading_ = false; };
    }
  }

  bool edram_fsi_used = render_target_cache_.GetPath() ==
                        RenderTargetCache::Path::kPixelShaderInterlock;

  ShaderStorageWriter<PipelineStoredDescription>::PipelineStorageConfig
      pipeline_config;
  pipeline_config.file_suffix =
      fmt::format(".{}.vk.xpso", edram_fsi_used ? "fsi" : "fbo");
  pipeline_config.api_magic = kPipelineStorageAPIMagicVulkan;
  pipeline_config.version =
      std::max(PipelineDescription::kVersion,
               SpirvShaderTranslator::Modification::kVersion);

  uint32_t storage_index = storage_writer_.storage_index() + 1;

  std::vector<PipelineStoredDescription> pipeline_stored_descriptions;
  if (!storage_writer_.InitializeShaderStorage(
          cache_root, title_id, pipeline_config,
          // Shader load callback.
          [&](xenos::ShaderType type, const uint32_t* ucode_dwords,
              uint32_t ucode_dword_count, uint64_t ucode_data_hash) {
            VulkanShader* shader =
                LoadShader(type, ucode_dwords, ucode_dword_count);
            if (!shader || shader->ucode_storage_index() == storage_index) {
              return true;  // Continue reading.
            }
            shader->set_ucode_storage_index(storage_index);
            if (!shader->is_ucode_analyzed()) {
              shader->AnalyzeUcode(ucode_disasm_buffer_);
            }
            return true;
          },
          // Shader translate callback - handles parallel translation.
          [this, edram_fsi_used](const std::set<std::pair<uint64_t, uint64_t>>
                                     & translations_needed) {
            if (cvars::vulkan_shader_storage_lazy &&
                !cvars::pipeline_storage_precreate) {
              // Runtime EnsureShadersTranslated / creation workers claim and
              // translate each requested variant. Keep ucode analysis and the
              // storage indices loaded above; completion callback still runs.
              XELOGI("ShaderStorage: deferred {} stored translations until use",
                     translations_needed.size());
            } else {
              TranslateShadersForStorage(translations_needed, edram_fsi_used);
            }
          },
          pipeline_stored_descriptions)) {
    if (completion_callback) {
      completion_callback();
    }
    return;
  }
  shader_storage_file_flush_needed_ = false;
  pipeline_storage_file_flush_needed_ = false;

  // Load VkPipelineCache from disk if available.
  auto shader_storage_local_root = GetShaderStorageLocalRoot(cache_root);
  if (!std::filesystem::exists(shader_storage_local_root)) {
    std::error_code ec;
    std::filesystem::create_directories(shader_storage_local_root, ec);
  }
  vk_pipeline_cache_path_ =
      shader_storage_local_root /
      (denorm_flush_to_zero_float32_
           ? fmt::format("{:08X}.vk.bin", shader_storage_title_id_)
           // The driver's binaries are for the SPIR-V actually produced -
           // keep caches of different float controls apart instead of
           // growing one with binaries that are never used again.
           : fmt::format("{:08X}.noftz.vk.bin", shader_storage_title_id_));
  if (multiply_zero_nan_select_) {
    // Different SPIR-V for every multiplication - separate binaries.
    vk_pipeline_cache_path_ += ".nanz";
  }
  if (cvars::spirv_debug_ieee_multiply) {
    // Measurement runs must not fill the real cache with their binaries.
    vk_pipeline_cache_path_ += ".debug";
  }

  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Keep the cache input file-backed: large title caches otherwise duplicate
  // hundreds of MB in the native heap while the driver builds its own cache.
  // The writer atomically renames a new file, so an existing read-only mapping
  // remains an immutable snapshot even when a save finishes concurrently.
  std::unique_ptr<xe::MappedMemory> pipeline_cache_mapping;
  if (cvars::vulkan_pipeline_cache_mapped_input) {
    pipeline_cache_mapping = xe::MappedMemory::Open(
        vk_pipeline_cache_path_, xe::MappedMemory::Mode::kRead);
  }
  std::vector<uint8_t> pipeline_cache_data;
  if (pipeline_cache_mapping) {
    XELOGI("Mapped {} bytes of VkPipelineCache data (no heap copy)",
           pipeline_cache_mapping->size());
  } else if (FILE* cache_file =
                 xe::filesystem::OpenFile(vk_pipeline_cache_path_, "rb")) {
    xe::filesystem::Seek(cache_file, 0, SEEK_END);
    int64_t cache_size = xe::filesystem::Tell(cache_file);
    if (cache_size > 0) {
      pipeline_cache_data.resize(size_t(cache_size));
      xe::filesystem::Seek(cache_file, 0, SEEK_SET);
      pipeline_cache_data.resize(fread(pipeline_cache_data.data(), 1,
                                       pipeline_cache_data.size(), cache_file));
    }
    fclose(cache_file);
    XELOGI("Loaded {} bytes of VkPipelineCache data",
           pipeline_cache_data.size());
  }

  // Recreate the VkPipelineCache with the loaded data.
  JoinVkPipelineCacheSave();
  std::unique_lock<std::shared_mutex> cache_handle_lock(
      vk_pipeline_cache_handle_mutex_);
  if (vk_pipeline_cache_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineCache(device, vk_pipeline_cache_,
                                kPipelineCacheAllocator());
    vk_pipeline_cache_ = VK_NULL_HANDLE;
  }
  if (vk_pipeline_cache_runtime_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineCache(device, vk_pipeline_cache_runtime_,
                                kPipelineCacheAllocator());
    vk_pipeline_cache_runtime_ = VK_NULL_HANDLE;
  }
  vk_pipeline_cache_split_pending_.store(false, std::memory_order_release);
  vk_pipeline_cache_split_active_ = false;
  vk_pipeline_cache_compact_ = false;
  VkPipelineCacheCreateInfo pipeline_cache_create_info = {};
  pipeline_cache_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  pipeline_cache_create_info.initialDataSize =
      pipeline_cache_mapping ? pipeline_cache_mapping->size()
                             : pipeline_cache_data.size();
  pipeline_cache_create_info.pInitialData =
      pipeline_cache_mapping
          ? pipeline_cache_mapping->data()
          : (pipeline_cache_data.empty() ? nullptr : pipeline_cache_data.data());
  if (dfn.vkCreatePipelineCache(device, &pipeline_cache_create_info,
                                kPipelineCacheAllocator(),
                                &vk_pipeline_cache_) != VK_SUCCESS) {
    XELOGW(
        "VulkanPipelineCache: Failed to create pipeline cache with "
        "initial data, creating empty cache");
    vk_pipeline_cache_ = VK_NULL_HANDLE;
    pipeline_cache_create_info.initialDataSize = 0;
    pipeline_cache_create_info.pInitialData = nullptr;
    dfn.vkCreatePipelineCache(device, &pipeline_cache_create_info,
                                kPipelineCacheAllocator(),
                              &vk_pipeline_cache_);
  }

  // vkCreatePipelineCache consumed the input before returning. Neither the
  // mapping nor a buffered fallback needs to survive the (possibly blocking)
  // shader and graphics pipeline preload below.
  vk_pipeline_cache_startup_bytes_ =
      pipeline_cache_mapping ? pipeline_cache_mapping->size()
                             : pipeline_cache_data.size();
  pipeline_cache_mapping.reset();
  std::vector<uint8_t>().swap(pipeline_cache_data);
  pipeline_cache_create_info.pInitialData = nullptr;
  pipeline_cache_create_info.initialDataSize = 0;

  vk_pipeline_cache_delta_path_ = vk_pipeline_cache_path_;
  vk_pipeline_cache_delta_path_ += ".delta";
  if (cvars::vulkan_pipeline_cache_split && cvars::pipeline_storage_precreate &&
      vk_pipeline_cache_ != VK_NULL_HANDLE) {
    // The delta file holds what the runtime caches of earlier sessions
    // compiled. Merged into the startup cache for precreation, and kept as
    // the runtime cache so new binaries accumulate in the small file.
    std::unique_ptr<xe::MappedMemory> delta_mapping = xe::MappedMemory::Open(
        vk_pipeline_cache_delta_path_, xe::MappedMemory::Mode::kRead);
    const size_t delta_bytes = delta_mapping ? delta_mapping->size() : 0;
    VkPipelineCacheCreateInfo delta_create_info = {};
    delta_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    delta_create_info.initialDataSize = delta_bytes;
    delta_create_info.pInitialData =
        delta_bytes ? delta_mapping->data() : nullptr;
    VkPipelineCache runtime_cache = VK_NULL_HANDLE;
    if (dfn.vkCreatePipelineCache(device, &delta_create_info,
                                  kPipelineCacheAllocator(),
                                  &runtime_cache) != VK_SUCCESS) {
      runtime_cache = VK_NULL_HANDLE;
      delta_create_info.initialDataSize = 0;
      delta_create_info.pInitialData = nullptr;
      if (dfn.vkCreatePipelineCache(device, &delta_create_info,
                                    kPipelineCacheAllocator(),
                                    &runtime_cache) != VK_SUCCESS) {
        runtime_cache = VK_NULL_HANDLE;
      }
    }
    delta_mapping.reset();
    if (runtime_cache != VK_NULL_HANDLE) {
      if (delta_create_info.initialDataSize &&
          dfn.vkMergePipelineCaches(device, vk_pipeline_cache_, 1,
                                    &runtime_cache) != VK_SUCCESS) {
        XELOGW("VkPipelineCache split: merging the delta failed");
      }
      vk_pipeline_cache_runtime_ = runtime_cache;
      // Fold the delta into the base file once it is no longer small, so the
      // runtime cache (and each of its saves) stays small.
      vk_pipeline_cache_compact_ =
          delta_bytes >
          std::max(size_t(32) << 20, vk_pipeline_cache_startup_bytes_ / 4);
      vk_pipeline_cache_split_pending_.store(true, std::memory_order_release);
      XELOGI(
          "VkPipelineCache split: startup cache {} bytes + delta {} bytes for "
          "precreation{}",
          vk_pipeline_cache_startup_bytes_, delta_bytes,
          vk_pipeline_cache_compact_ ? ", delta folded into the base after"
                                     : "");
    }
  }
  // Only pipelines compiled from now on are new to the files.
  vk_pipeline_cache_dirty_.store(false, std::memory_order_relaxed);
  cache_handle_lock.unlock();

  // Create pipelines from stored descriptions.
  if (!cvars::pipeline_storage_precreate) {
    XELOGI("Pipeline cache: skipping pre-creation of {} stored pipelines",
           pipeline_stored_descriptions.size());
    pipeline_stored_descriptions.clear();
  }
  if (!pipeline_stored_descriptions.empty()) {
    uint64_t pipeline_creation_start = xe::Clock::QueryHostTickCount();

    size_t pipelines_created = 0;
    size_t pipelines_already_exist = 0;
    size_t pipelines_vs_not_found = 0;
    size_t pipelines_vs_translation_missing = 0;
    size_t pipelines_ps_not_found = 0;
    size_t pipelines_ps_translation_missing = 0;
    size_t pipelines_render_pass_failed = 0;
    size_t pipelines_layout_failed = 0;
    size_t pipelines_requirements_not_met = 0;

    for (const PipelineStoredDescription& pipeline_stored_description :
         pipeline_stored_descriptions) {
      const PipelineDescription& pipeline_description =
          pipeline_stored_description.description;

      // Skip pipelines not supported by this device.
      if (!ArePipelineRequirementsMet(pipeline_description)) {
        ++pipelines_requirements_not_met;
        continue;
      }

      // Skip already known pipelines.
      auto it = pipelines_.find(pipeline_description);
      if (it != pipelines_.end()) {
        ++pipelines_already_exist;
        continue;
      }

      // Look up vertex shader.
      auto vertex_shader_it =
          shaders_.find(pipeline_description.vertex_shader_hash);
      if (vertex_shader_it == shaders_.end()) {
        ++pipelines_vs_not_found;
        continue;
      }
      VulkanShader* vertex_shader = vertex_shader_it->second;
      VulkanShader::VulkanTranslation* vertex_translation =
          static_cast<VulkanShader::VulkanTranslation*>(
              vertex_shader->GetTranslation(
                  pipeline_description.vertex_shader_modification));
      if (!vertex_translation || !vertex_translation->is_translated() ||
          !vertex_translation->is_valid()) {
        ++pipelines_vs_translation_missing;
        continue;
      }

      // Look up pixel shader if present.
      VulkanShader* pixel_shader = nullptr;
      VulkanShader::VulkanTranslation* pixel_translation = nullptr;
      if (pipeline_description.pixel_shader_hash) {
        auto pixel_shader_it =
            shaders_.find(pipeline_description.pixel_shader_hash);
        if (pixel_shader_it == shaders_.end()) {
          ++pipelines_ps_not_found;
          continue;
        }
        pixel_shader = pixel_shader_it->second;
        pixel_translation = static_cast<VulkanShader::VulkanTranslation*>(
            pixel_shader->GetTranslation(
                pipeline_description.pixel_shader_modification));
        if (!pixel_translation || !pixel_translation->is_translated() ||
            !pixel_translation->is_valid()) {
          ++pipelines_ps_translation_missing;
          continue;
        }
      }

      // Get render pass.
      VkRenderPass render_pass =
          render_target_cache_.GetPath() ==
                  RenderTargetCache::Path::kPixelShaderInterlock
              ? render_target_cache_.GetFragmentShaderInterlockRenderPass()
              : render_target_cache_.GetHostRenderTargetsRenderPass(
                    pipeline_description.render_pass_key);
      if (render_pass == VK_NULL_HANDLE) {
        ++pipelines_render_pass_failed;
        continue;
      }

      // Get pipeline layout.
      const PipelineLayoutProvider* pipeline_layout =
          command_processor_.GetPipelineLayout(
              pixel_shader
                  ? pixel_shader->GetTextureBindingsAfterTranslation().size()
                  : 0,
              pixel_shader
                  ? pixel_shader->GetSamplerBindingsAfterTranslation().size()
                  : 0,
              vertex_shader->GetTextureBindingsAfterTranslation().size(),
              vertex_shader->GetSamplerBindingsAfterTranslation().size());
      if (!pipeline_layout) {
        ++pipelines_layout_failed;
        continue;
      }

      // Get geometry shader if needed.
      VkShaderModule geometry_shader = VK_NULL_HANDLE;
      if (pipeline_description.geometry_shader !=
          PipelineGeometryShader::kNone) {
        GeometryShaderKey geometry_shader_key;
        GuestSpirvShaderCache::GetGeometryShaderKey(
            pipeline_description.geometry_shader,
            vertex_translation->modification(),
            pixel_translation ? pixel_translation->modification() : 0,
            geometry_shader_key);
        geometry_shader = GetGeometryShader(geometry_shader_key);
        if (geometry_shader == VK_NULL_HANDLE) {
          continue;
        }
      }

      // Get tessellation shaders if needed.
      VkShaderModule tessellation_vertex_shader = VK_NULL_HANDLE;
      VkShaderModule tessellation_control_shader = VK_NULL_HANDLE;
      if (pipeline_description.tessellation_mode !=
          PipelineTessellationMode::kNone) {
        tessellation_vertex_shader =
            GetTessellationVertexShader(pipeline_description.tessellation_mode);
        bool use_control_point_count =
            (pipeline_description.tessellation_mode ==
             PipelineTessellationMode::kAdaptive);
        tessellation_control_shader = GetTessellationControlShader(
            pipeline_description.tessellation_mode,
            pipeline_description.tessellation_patch, use_control_point_count);
        if (tessellation_vertex_shader == VK_NULL_HANDLE ||
            tessellation_control_shader == VK_NULL_HANDLE) {
          continue;
        }
      }

      // Create the pipeline entry.
      auto& pipeline_pair =
          *pipelines_.emplace(pipeline_description, Pipeline(pipeline_layout))
               .first;

      // Queue for creation.
      if (!creation_threads_.empty()) {
        // Calculate priority based on whether shader writes to visible RTs.
        uint8_t priority = 0;
        if (pixel_shader) {
          uint32_t bound_rts =
              (pipeline_description.render_targets[0].color_write_mask ? 1
                                                                       : 0) |
              (pipeline_description.render_targets[1].color_write_mask ? 2
                                                                       : 0) |
              (pipeline_description.render_targets[2].color_write_mask ? 4
                                                                       : 0) |
              (pipeline_description.render_targets[3].color_write_mask ? 8 : 0);
          priority = pipeline_util::CalculatePipelinePriority(
              bound_rts, pixel_shader->writes_color_targets(),
              pixel_shader->writes_depth());
        }

        std::lock_guard<std::mutex> lock(creation_request_lock_);
        PipelineCreationArguments creation_arguments;
        creation_arguments.pipeline = &pipeline_pair;
        creation_arguments.vertex_shader = vertex_translation;
        creation_arguments.pixel_shader = pixel_translation;
        creation_arguments.geometry_shader = geometry_shader;
        creation_arguments.tessellation_vertex_shader =
            tessellation_vertex_shader;
        creation_arguments.tessellation_control_shader =
            tessellation_control_shader;
        creation_arguments.render_pass = render_pass;
        creation_arguments.render_pass_key =
            pipeline_description.render_pass_key;
        creation_arguments.priority = priority;
        creation_queue_.push(creation_arguments);
        creation_request_cond_.notify_one();
      } else {
        // No creation threads - create synchronously.
        PipelineCreationArguments creation_arguments;
        creation_arguments.pipeline = &pipeline_pair;
        creation_arguments.vertex_shader = vertex_translation;
        creation_arguments.pixel_shader = pixel_translation;
        creation_arguments.geometry_shader = geometry_shader;
        creation_arguments.tessellation_vertex_shader =
            tessellation_vertex_shader;
        creation_arguments.tessellation_control_shader =
            tessellation_control_shader;
        creation_arguments.render_pass = render_pass;
        creation_arguments.render_pass_key =
            pipeline_description.render_pass_key;
        EnsurePipelineCreated(creation_arguments);
      }

      ++pipelines_created;
    }

    if (!creation_threads_.empty()) {
      if (blocking) {
        // Blocking mode: wait for all pipelines to be created.
        bool await_creation_completion_event;
        {
          std::lock_guard<std::mutex> lock(creation_request_lock_);
          await_creation_completion_event =
              !creation_queue_.empty() || creation_threads_busy_ != 0;
          if (await_creation_completion_event) {
            creation_completion_event_->Reset();
            creation_completion_set_event_.store(true,
                                                 std::memory_order_release);
          }
        }
        if (await_creation_completion_event) {
          creation_request_cond_.notify_one();
          cp_wait_stats::Scope pipeline_wait(cp_wait_stats::kPipeline);
          xe::threading::Wait(creation_completion_event_.get(), false);
        }
      } else {
        // Non-blocking mode: store callback for later invocation.
        std::lock_guard<std::mutex> lock(creation_request_lock_);
        if (creation_queue_.empty() && creation_threads_busy_ == 0) {
          // No work pending - callback will be invoked at end of function.
        } else {
          creation_completion_callback_ = std::move(completion_callback);
          completion_callback = nullptr;  // Prevent invocation at end
        }
      }
    }

    XELOGI("Pipeline cache: {} created, {} already exist, {} total in {} ms",
           pipelines_created, pipelines_already_exist,
           pipeline_stored_descriptions.size(),
           (xe::Clock::QueryHostTickCount() - pipeline_creation_start) * 1000 /
               xe::Clock::QueryHostTickFrequency());

    if (pipelines_vs_not_found || pipelines_vs_translation_missing ||
        pipelines_ps_not_found || pipelines_ps_translation_missing ||
        pipelines_render_pass_failed || pipelines_layout_failed ||
        pipelines_requirements_not_met) {
      XELOGI(
          "Pipeline cache skipped: {} VS not found, {} VS translation missing, "
          "{} PS not found, {} PS translation missing, {} render pass failed, "
          "{} layout failed, {} requirements not met",
          pipelines_vs_not_found, pipelines_vs_translation_missing,
          pipelines_ps_not_found, pipelines_ps_translation_missing,
          pipelines_render_pass_failed, pipelines_layout_failed,
          pipelines_requirements_not_met);
    }
  }

  // Invoke completion callback if no async work was queued.
  if (completion_callback) {
    completion_callback();
  }
}

void VulkanPipelineCache::SaveVkPipelineCache() {
  if (vk_pipeline_cache_path_.empty()) {
    return;
  }
  std::shared_lock<std::shared_mutex> cache_lock(
      vk_pipeline_cache_handle_mutex_);
  if (vk_pipeline_cache_ == VK_NULL_HANDLE) {
    return;
  }
  SaveVkPipelineCacheTo(vk_pipeline_cache_,
                        vk_pipeline_cache_split_active_
                            ? vk_pipeline_cache_delta_path_
                            : vk_pipeline_cache_path_);
}

void VulkanPipelineCache::MaybeReleaseStartupPipelineCache() {
  if (startup_loading_.load(std::memory_order_relaxed) ||
      IsCreatingPipelines() ||
      vk_pipeline_cache_save_running_.load(std::memory_order_acquire)) {
    return;
  }
  if (vk_pipeline_cache_save_thread_.joinable()) {
    vk_pipeline_cache_save_thread_.join();
  }
  // The same quiet point for the shader modules: no creation is queued or
  // running, and only this thread queues creations.
  if (cvars::vulkan_release_shader_modules_after_precreate) {
    std::lock_guard<std::mutex> lock(creation_request_lock_);
    if (creation_queue_.empty() && creation_threads_busy_ == 0) {
      size_t released = 0;
      for (const auto& shader_pair : shaders_) {
        for (const auto& translation_pair :
             shader_pair.second->translations()) {
          released += static_cast<VulkanShader::VulkanTranslation*>(
                          translation_pair.second)
                          ->ReleaseShaderModule();
        }
      }
      XELOGI(
          "Shader modules: released {} after precreation, {} bytes of "
          "compressed SPIR-V kept to rebuild them",
          released, VulkanShader::CompressedSpirvBytes());
    }
  }
  vk_pipeline_cache_split_pending_.store(false, std::memory_order_release);
  vk_pipeline_cache_last_save_ms_ = xe::Clock::QueryHostUptimeMillis();
  vk_pipeline_cache_save_running_.store(true, std::memory_order_release);
  vk_pipeline_cache_save_thread_ = std::thread([this]() {
#if XE_PLATFORM_ANDROID || XE_PLATFORM_LINUX
    setpriority(PRIO_PROCESS, 0, 10);
#endif
    ReleaseStartupPipelineCache();
    vk_pipeline_cache_save_running_.store(false, std::memory_order_release);
  });
}

void VulkanPipelineCache::ReleaseStartupPipelineCache() {
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkPipelineCache startup_cache;
  bool save_startup;
  {
    std::unique_lock<std::shared_mutex> cache_lock(
        vk_pipeline_cache_handle_mutex_);
    startup_cache = vk_pipeline_cache_;
    VkPipelineCache runtime_cache = vk_pipeline_cache_runtime_;
    vk_pipeline_cache_runtime_ = VK_NULL_HANDLE;
    if (startup_cache == VK_NULL_HANDLE || runtime_cache == VK_NULL_HANDLE) {
      vk_pipeline_cache_runtime_ = runtime_cache;
      return;
    }
    // Pipelines that missed the cache during precreation (or that the game
    // needed meanwhile) exist only in the startup cache.
    save_startup = vk_pipeline_cache_compact_ ||
                   vk_pipeline_cache_dirty_.exchange(false,
                                                     std::memory_order_relaxed);
    if (save_startup) {
      // The base file will contain the delta: restart the delta empty.
      VkPipelineCacheCreateInfo empty_create_info = {};
      empty_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
      VkPipelineCache empty_cache;
      if (dfn.vkCreatePipelineCache(device, &empty_create_info,
                                    kPipelineCacheAllocator(),
                                    &empty_cache) == VK_SUCCESS) {
        dfn.vkDestroyPipelineCache(device, runtime_cache,
                                   kPipelineCacheAllocator());
        runtime_cache = empty_cache;
      }
      // Otherwise the delta cache stays; its saves only duplicate entries the
      // next merge drops.
    }
    vk_pipeline_cache_ = runtime_cache;
    vk_pipeline_cache_split_active_ = true;
  }

  // Nothing creates pipelines with the startup cache any more.
  bool base_saved = false;
  if (save_startup) {
    base_saved = SaveVkPipelineCacheTo(startup_cache, vk_pipeline_cache_path_);
    if (base_saved) {
      std::error_code remove_error;
      std::filesystem::remove(vk_pipeline_cache_delta_path_, remove_error);
    }
  }
  dfn.vkDestroyPipelineCache(device, startup_cache, kPipelineCacheAllocator());
#if defined(__ANDROID__) && defined(M_PURGE_ALL)
  mallopt(M_PURGE_ALL, 0);
#elif defined(__ANDROID__) && defined(M_PURGE)
  mallopt(M_PURGE, 0);
#endif
  XELOGI(
      "VkPipelineCache split: startup cache ({} bytes loaded) destroyed after "
      "precreation{}; new pipelines use the delta cache",
      vk_pipeline_cache_startup_bytes_,
      save_startup ? (base_saved ? ", base file rewritten with the new binaries"
                                 : ", FAILED to rewrite the base file")
                   : "");
}

bool VulkanPipelineCache::SaveVkPipelineCacheTo(
    VkPipelineCache cache, const std::filesystem::path& path) {
  const ui::vulkan::VulkanDevice* const vulkan_device =
      command_processor_.GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  bool saved = false;
  size_t cache_size = 0;
  if (dfn.vkGetPipelineCacheData(device, cache, &cache_size, nullptr) ==
          VK_SUCCESS &&
      cache_size > 0) {
    std::vector<uint8_t> cache_data(cache_size);
    if (dfn.vkGetPipelineCacheData(device, cache, &cache_size,
                                   cache_data.data()) == VK_SUCCESS) {
      // Write a temporary file and rename it over the cache, so a process kill
      // mid-write never leaves a truncated cache behind.
      std::filesystem::path temp_path = path;
      temp_path += ".tmp";
      if (FILE* cache_file = xe::filesystem::OpenFile(temp_path, "wb")) {
        bool written =
            fwrite(cache_data.data(), 1, cache_size, cache_file) == cache_size;
        written = (fclose(cache_file) == 0) && written;
        std::error_code rename_error;
        if (written) {
          std::filesystem::rename(temp_path, path, rename_error);
        }
        if (written && !rename_error) {
          saved = true;
          XELOGI("Saved {} bytes of VkPipelineCache data to {}", cache_size,
                 xe::path_to_utf8(path.filename()));
        } else {
          std::filesystem::remove(temp_path, rename_error);
          XELOGE("Failed to write VkPipelineCache file: {}",
                 xe::path_to_utf8(path));
        }
      } else {
        XELOGE("Failed to open VkPipelineCache file for writing: {}",
               xe::path_to_utf8(path));
      }
    }
  } else {
    XELOGW("VkPipelineCache data unavailable for saving (size {})",
           cache_size);
  }
  return saved;
}

void VulkanPipelineCache::ShutdownShaderStorage() {
  JoinVkPipelineCacheSave();
  // Save VkPipelineCache to disk before shutting down storage.
  if (vk_pipeline_cache_split_pending_.exchange(false,
                                                std::memory_order_acq_rel)) {
    // Precreation never ended: the startup cache holds base, delta and any
    // new binary.
    if (!vk_pipeline_cache_path_.empty() &&
        (vk_pipeline_cache_compact_ ||
         vk_pipeline_cache_dirty_.exchange(false, std::memory_order_relaxed))) {
      std::shared_lock<std::shared_mutex> cache_lock(
          vk_pipeline_cache_handle_mutex_);
      if (vk_pipeline_cache_ != VK_NULL_HANDLE &&
          SaveVkPipelineCacheTo(vk_pipeline_cache_, vk_pipeline_cache_path_)) {
        std::error_code remove_error;
        std::filesystem::remove(vk_pipeline_cache_delta_path_, remove_error);
      }
    }
  } else {
    SaveVkPipelineCache();
  }
  vk_pipeline_cache_path_.clear();

  // Shut down the storage writer (closes files, stops write thread).
  storage_writer_.ShutdownShaderStorage();
  shader_storage_file_flush_needed_ = false;
  pipeline_storage_file_flush_needed_ = false;
  shader_storage_title_id_ = 0;
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
