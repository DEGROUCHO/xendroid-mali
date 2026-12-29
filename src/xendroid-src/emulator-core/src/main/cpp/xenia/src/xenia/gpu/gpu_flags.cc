/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/gpu_flags.h"

#include "xenia/base/logging.h"
#include "xenia/base/platform.h"
#include "xenia/ui/renderdoc_api.h"

// Unified-memory hosts (Apple Silicon, Windows on ARM) benefit from aliasing
// guest RAM directly. x86-64 hosts are overwhelmingly discrete, where it is
// slow, so default off there.
#if XE_ARCH_ARM64
#define XE_GPU_ZERO_COPY_DEFAULT true
#else
#define XE_GPU_ZERO_COPY_DEFAULT false
#endif
DEFINE_bool(
    shared_memory_zero_copy, XE_GPU_ZERO_COPY_DEFAULT,
    "Alias guest RAM directly as the GPU shared-memory buffer instead "
    "of uploading dirty pages each frame. Removes upload copies and "
    "keeps memexport and resolve output coherent with the CPU for free. "
    "Default on for ARM64 (unified-memory) builds, off for x86-64. "
    "Turn off on discrete GPUs, where shared-memory fetches cross PCIe "
    "and are slow.",
    "GPU");
#undef XE_GPU_ZERO_COPY_DEFAULT

DEFINE_bool(
    memexport_bound_ranges, false,
    "Track only the elements a draw can write as written by a memory export, "
    "where the vertex shader calculates the export index from the vertex index "
    "and constants, instead of the whole stream. Off until measured on every "
    "test game: a range that is too small would leave stale data.",
    "GPU");

DEFINE_bool(use_50Hz_mode, false, "Enables usage of PAL-50 mode.", "Console");

DEFINE_path(trace_gpu_prefix, "scratch/gpu/",
            "Prefix path for GPU trace files.", "GPU");
DEFINE_bool(trace_gpu_stream, false, "Trace all GPU packets.", "GPU");
DEFINE_path(trace_gpu_frame_request, "",
            "Recording builds only (XE_FORCE_TRACE_WRITER): when this file "
            "appears, it is removed and the next guest frame is written as a "
            "single-frame trace (.xtr) under trace_gpu_prefix.",
            "GPU");
DEFINE_bool(trace_gpu_texture_ram_always, false,
            "Recording builds only: record guest RAM for every texture bound "
            "in a traced frame (except recent resolve destinations) instead "
            "of leaving the pages the GPU wrote to the trace's initial "
            "download of the shared memory buffer.",
            "GPU");
DEFINE_uint32(trace_replay_log_every, 120,
              "Frame trace replay loop (launch target ending in .xtr): log a "
              "TraceReplay line every this many iterations.",
              "GPU");

DEFINE_path(
    dump_shaders, "",
    "For shader debugging, path to dump GPU shaders to as they are compiled.",
    "GPU");

DEFINE_bool(guest_display_refresh_cap, true,
            "Control guest vblank timing.\n"
            "  true: Fixed rate vblanks (50Hz PAL, 60Hz NTSC based on "
            "use_50Hz_mode).\n"
            "  false: Unlimited vblanks, allows the guest to run as fast as "
            "possible.",
            "GPU");

DEFINE_uint32(
    cp_wait_reg_mem_poll_us, 0,
    "With fixed rate vblanks, poll an unmatched WAIT_REG_MEM every this many "
    "microseconds instead of sleeping the guest's wait/0x100 milliseconds. "
    "The console's CP re-reads memory every few hundred GPU clocks, so a 1 ms "
    "sleep delays the CP by up to 1 ms each time the guest's render thread "
    "writes the value right after the poll. 0 keeps the millisecond sleeps.",
    "GPU");

DEFINE_uint32(
    framerate_limit, 60,
    "Host frame rate limit in FPS. 0 = unlimited.\n"
    "Throttles presentation without affecting guest vblank timing.\n"
    "Guest vblanks are controlled by use_50Hz_mode (50Hz PAL, 60Hz NTSC).\n"
    "Defaults to 60 here rather than unlimited: the console never presented "
    "faster, and on a handheld the frames past the panel's refresh are heat "
    "and battery for no visible gain.",
    "GPU");
UPDATE_from_uint32(framerate_limit, 2026, 10, 5, 12, 0);

DEFINE_bool(
    framerate_limit_adaptive, false,
    "With framerate_limit of 40 or more: when the game can't hold the limit "
    "for 3 seconds, present at half of it (60 -> 30) at an even pace, and "
    "return to the full limit once a frame's work fits in 80% of the "
    "full-rate period for 6 seconds. Trades an uneven 35-50 FPS for a steady "
    "30 with idle time, which is what lets the CPU and GPU clocks drop. Off by "
    "default: a game that runs at 40 should show 40 unless the player asks for "
    "the steady pace.",
    "GPU");
UPDATE_from_bool(framerate_limit_adaptive, 2026, 12, 29, 14, true);
// Respect an explicitly disabled game profile, including pre-migration configs.
DEFINE_uint32(
    framerate_limit_adaptive_mid, 0,
    "With framerate_limit_adaptive: an intermediate frame rate between the "
    "limit and half of it (40 for a limit of 60) that the limiter settles on "
    "when the game can hold it but not the full limit, and climbs back "
    "through from the half rate. Only smooth on a display whose refresh rate "
    "is a multiple of it (120 Hz for 40): the Android shell sets it when the "
    "display has such a mode and asks for that mode while it is in use. 0 = "
    "two steps only (limit and half).",
    "GPU");

void SetGuestDisplayRefreshCap(bool value) {
  OVERRIDE_bool(guest_display_refresh_cap, value);
}

void SetFramerateLimit(uint32_t value) {
  OVERRIDE_uint32(framerate_limit, value);
}

DEFINE_bool(
    gpu_allow_invalid_fetch_constants, true,
    "Allow texture and vertex fetch constants with invalid type - generally "
    "unsafe because the constant may contain completely invalid values, but "
    "may be used to bypass fetch constant type errors in certain games until "
    "the real reason why they're invalid is found.",
    "GPU");
DEFINE_bool(
    gpu_allow_invalid_upload_range, false,
    "Allows games to read data from pages that are marked as no access.",
    "GPU");

DEFINE_bool(
    non_seamless_cube_map, true,
    "Disable filtering between cube map faces near edges where possible "
    "(Vulkan with VK_EXT_non_seamless_cube_map) to reproduce the Direct3D 9 "
    "behavior.",
    "GPU");

// Extremely bright screen borders in 4D5307E6.
// Reading between texels with half-pixel offset in 58410954.
DEFINE_bool(
    half_pixel_offset, true,
    "Enable support of vertex half-pixel offset (D3D9 PA_SU_VTX_CNTL "
    "PIX_CENTER). Generally games are aware of the half-pixel offset, and "
    "having this enabled is the correct behavior (disabling this may "
    "significantly break post-processing in some games), but in certain games "
    "it might have been ignored, resulting in slight blurriness of UI "
    "textures, for instance, when they are read between texels rather than "
    "at texel centers, or the leftmost/topmost pixels may not be fully covered "
    "when MSAA is used with fullscreen passes.",
    "GPU");

DEFINE_int32(occlusion_query_fake_lower_threshold, 80,
             "Lower end of the fake sample count value written on "
             "EVENT_WRITE_ZPD when real occlusion queries are disabled: the "
             "count walks down from the upper end and wraps here.\n"
             "-1 writes nothing, resulting in some games that sit and hang.\n"
             "0 lets the walk reach 0, so now and then an object reads as "
             "(almost) occluded for one frame: Halo: Reach then draws it with "
             "its low-detail model or not at all (one-frame flicker of rocks, "
             "trees, characters).",
             "GPU");
UPDATE_from_int32(occlusion_query_fake_lower_threshold, 2026, 10, 5, 12, 80);
// Back to 80 since q646: with 0 the fake count walked down to 0 and Halo
// Reach drew rocks, trees and characters with their low-detail model for one
// frame.
UPDATE_from_int32(occlusion_query_fake_lower_threshold, 2026, 11, 1, 13, 0);
DEFINE_int32(occlusion_query_fake_upper_threshold, 100,
             "Upper end of the fake sample count value written on "
             "EVENT_WRITE_ZPD when real occlusion queries are disabled.\n"
             "Keep this higher than occlusion_query_fake_lower_threshold.\n"
             "Ignored if occlusion_query_fake_lower_threshold is -1.",
             "GPU");
DEFINE_bool(occlusion_query_log, false,
            "Log occlusion query lifetime and summary stats.", "GPU");
DEFINE_int32(occlusion_query_querybatch_range, 0,
             "Range of fake sample count values to walk for titles using the\n"
             "D3D QueryBatch standard before wrapping back to\n"
             "occlusion_query_fake_lower_threshold. This shouldn't be changed\n"
             "from the default value of 0 (disabled) unless necessary for a\n"
             "specific title.",
             "GPU");
DEFINE_double(
    occlusion_query_saturation, 1.0,
    "Compress higher occlusion query sample counts before guest writeback.\n"
    "This can be useful if effects such as lens flares appear too bright\n"
    "or too strong.\n"
    "1.0 = default behavior\n"
    "0.0 = collapse all nonzero sample counts to 1\n"
    "Values around 0.90 are a good starting point for subtle tuning.",
    "GPU");

uint32_t GetGuestVblankRateHz() { return cvars::use_50Hz_mode ? 50 : 60; }

DEFINE_bool(
    gpu_debug_markers, false,
    "Insert debug markers into GPU command streams for tools like RenderDoc. "
    "Annotates draw calls with Xbox 360 GPU context (primitive type, shader "
    "hashes, vertex count, etc). Automatically enabled when RenderDoc is "
    "detected. Has minimal overhead when disabled.",
    "GPU");

bool IsGpuDebugMarkersEnabled() {
  // Cache the result - RenderDoc detection only needs to happen once.
  static bool cached = false;
  static bool result = false;
  if (!cached) {
    cached = true;
    if (cvars::gpu_debug_markers) {
      result = true;
      XELOGI("GPU debug markers enabled via CVAR");
    } else {
      auto renderdoc_api = xe::ui::RenderDocAPI::CreateIfConnected();
      if (renderdoc_api) {
        result = true;
        XELOGI("GPU debug markers auto-enabled (RenderDoc detected)");
      }
    }
  }
  return result;
}

// TODO(Triang3l): Make accuracy (ROV/FSI) the default when it's optimized
// better (for instance, using static shader modifications to pass render
// target parameters).
DEFINE_string(
    render_target_path, "performance",
    "Render target emulation path to use across all GPU backends.\n"
    "Use: [performance, accuracy]\n"
    " performance:\n"
    "  Host render targets and fixed-function blending and depth/stencil "
    "testing, copying between render targets when needed.\n"
    "  Lower accuracy (limited pixel format support).\n"
    "  Performance limited primarily by render target layout changes requiring "
    "copying, but generally higher.\n"
    "  Maps to 'fbo' on Vulkan and 'rtv' on D3D12.\n"
    " accuracy:\n"
    "  Manual pixel packing, blending and depth/stencil testing, with free "
    "render target layout changes.\n"
    "  Requires GPU supporting fragment shader interlock (Vulkan) or "
    "rasterizer-ordered views (D3D12).\n"
    "  Highest accuracy (all pixel formats handled in software).\n"
    "  Performance limited primarily by overdraw.\n"
    "  Maps to 'fsi' on Vulkan and 'rov' on D3D12.",
    "GPU");

DEFINE_bool(submit_on_primary_buffer_end, true,
            "Submit the command buffer when a PM4 primary buffer ends if it's "
            "possible to submit immediately to try to reduce frame latency.",
            "GPU");

DEFINE_bool(no_discard_stencil_in_transfer_pipelines, false,
            "Skip stencil bit discard in render target transfer pipelines. "
            "May improve performance on some GPUs.",
            "GPU");

DEFINE_bool(
    async_shader_compilation, true,
    "Compile shaders and create pipelines asynchronously in background "
    "threads. "
    "Eliminates shader compilation stutter but may cause brief rendering "
    "artifacts while pipelines are being created. When disabled, pipelines are "
    "created synchronously which causes stutter but no visual artifacts.",
    "GPU");

DEFINE_bool(async_shader_vs_interpreter, true,
            "Render new vertex shaders with the ucode interpreter while they "
            "translate and compile in the background, instead of stalling on "
            "translation. Requires async_shader_compilation.",
            "GPU");
DEFINE_bool(
    async_shader_vs_interpreter_debug_color, false,
    "Draw ucode interpreter VS placeholders with a flat grey pixel "
    "shader so the interim geometry is visible (host render target path "
    "only). Requires async_shader_vs_interpreter.",
    "GPU");
DEFINE_bool(
    async_shader_skip_draws, true,
    "Skip draws whose shaders can't render immediately via a placeholder "
    "(no interpreter stand-in, e.g. tessellation or textured/memexport/loop "
    "vertex shaders) until their real pipeline compiles in the background, "
    "instead of translating them on the draw thread. Avoids stutter but the "
    "geometry pops in a few frames later.",
    "GPU");

DEFINE_bool(
    shader_profiling, false,
    "Log shader translation and host pipeline (PSO) creation timings, tagged "
    "with 'shader_profiling:'. Off by default because it logs per shader and "
    "per pipeline.",
    "GPU");

DEFINE_bool(
    readback_resolve_half_pixel_offset, false,
    "When resolution scaling is active, sample from the center of each scaled "
    "pixel block during readback resolve instead of the top-left corner. May "
    "improve image quality in some cases but can break games that rely on "
    "reading back specific pixel values (e.g., for gamma detection).",
    "GPU");

DEFINE_bool(
    gpu_untile_predicated_tiling, false,
    "Draw predicated tiling (720p surfaces with MSAA that do not fit the EDRAM "
    "and are rendered in horizontal strips) once instead of once per strip. "
    "The screen extents the guest asks for each draw are reported as the first "
    "strip only, so the guest masks the geometry out of the later strips; the "
    "first strip is drawn with the window offset removed and the scissor "
    "opened to the whole screen into the host render targets (already taller "
    "than a strip), and the resolves and clears of every strip are served "
    "from its own rows; a later strip's own draws before its resolves (GTA "
    "IV's depth clear) are dropped, its rows being drawn already, while the "
    "resolves of every strip are kept. GTA IV: image identical to the tiled "
    "path at the strip boundaries, command processor time per frame -10%, "
    "draws 6976 -> 4665. Off by default: other tiled games draw only the "
    "first strip (Need for Speed: Most Wanted in 16:9 and Assassin's Creed "
    "show the upper part only); kept on for GTA IV through game_quirks.cc.",
    "GPU");
// A first version was on by default only briefly: GTA IV showed a seam with
// stale content below it. The second update returns configs written by that
// version (true) to the default of the time.
UPDATE_from_bool(gpu_untile_predicated_tiling, 2026, 11, 11, 18, false);
UPDATE_from_bool(gpu_untile_predicated_tiling, 2026, 11, 11, 19, true);
// On by default again: the seam is fixed (the resolves of strips 2-3 were
// skipped as the strip's own draws).
UPDATE_from_bool(gpu_untile_predicated_tiling, 2026, 11, 15, 2, false);
// Off again for every game except GTA IV (game_quirks.cc): Need for Speed:
// Most Wanted and Assassin's Creed lost everything below the first strip.
UPDATE_from_bool(gpu_untile_predicated_tiling, 2026, 11, 15, 4, true);

DEFINE_bool(readback_resolve_uma_skip_cpu_written, true,
            "uma readback copies into guest RAM only the bytes whose newest "
            "data the GPU wrote: pages the CPU wrote since the resolve (memory "
            "reused for CPU data) keep the CPU's data instead of being reverted "
            "to the buffer's older copy (Assassin's Creed Rogue crash).",
            "GPU");

DEFINE_bool(readback_resolve_sync, true,
            "Stall the GPU after each readback_resolve copy so guest RAM is "
            "coherent in "
            "the same frame, instead of copying asynchronously.",
            "GPU");

DEFINE_bool(readback_resolve_uma_sync, false,
            "Diagnostic: in uma readback, drain the current resolve and copy "
            "it on every resolve of a range, instead of reusing the previous "
            "completed submission. uma normally reads the older resolve on "
            "later uses; a title that needs the current one (Assassin's Creed "
            "Rogue: a bitset built by the resolve) sees stale bits.",
            "GPU");

DEFINE_bool(readback_resolve_uma_provider, false,
            "In uma readback, later resolves of a range are not copied into "
            "guest RAM eagerly: the range is protected and the first CPU "
            "access copies the CURRENT resolve, waiting for the GPU only if "
            "its submission has not completed. Fixes CPU reads seeing the "
            "previous resolve (Assassin's Creed Rogue crash) and skips the "
            "copies of resolves the CPU never reads.",
            "GPU");
// Default true from q705 (16/11) for every game; off again in q745 (18/11) and
// on only for Assassin's Creed Rogue (game_quirks.cc): a CPU read of a resolve
// waits for the GPU, and Halo: Reach reads one every frame, which serialized
// the CPU and the GPU (30 -> 24 fps, measured q744 A/B).
UPDATE_from_bool(readback_resolve_uma_provider, 2026, 11, 18, 14, true);

DEFINE_bool(readback_resolve_uma_readwatch, false,
            "In uma readback, once the CPU has read a resolve destination, "
            "stop deferring that range and copy the current resolve (draining "
            "the GPU) on every later resolve of it. Ranges the CPU never reads "
            "keep the cheap deferred path. General fix for CPU-read resolves "
            "seeing the previous resolve's bytes (Assassin's Creed Rogue "
            "crash); not a per-title quirk.",
            "GPU");

DEFINE_bool(gpu_resolve_watch_fastpath, true,
            "Use a locked bounded region-prefix check before QueryRegionInfo "
            "in IsResolveDestinationResident. Falls back on any miss. "
            "A/B without a rebuild.",
            "CPU");

DEFINE_bool(gpu_3d_to_2d_texture, true,
            "Handle shaders that sample 3D textures as 2D by creating a 2D "
            "texture from slice 0 of the guest memory.",
            "GPU");

DEFINE_int32(anisotropic_override, -1,
             "Forces anisotropic filtering (AF) for eligible textures.\n"
             "Higher values keep textures sharper at oblique angles at the "
             "cost of GPU bandwidth, though most GPUs handle up to 16x fine.\n"
             "In rare cases, forcing AF can introduce visual artifacts.\n"
             " -1 = No override\n"
             "  0 = Disable anisotropic filtering\n"
             "  1 = Force 1x anisotropic filtering\n"
             "  2 = Force 2x anisotropic filtering\n"
             "  3 = Force 4x anisotropic filtering\n"
             "  4 = Force 8x anisotropic filtering\n"
             "  5 = Force 16x anisotropic filtering",
             "GPU");

DEFINE_int32(anisotropic_cap, 3,
             "Upper limit of the anisotropic filtering games ask for, in the "
             "units of anisotropic_override (2 = 2x, 3 = 4x, 4 = 8x, 5 = 16x "
             "or more: no limit). Every doubling doubles the worst-case "
             "texture samples and memory traffic of oblique surfaces; on a "
             "phone screen the difference above 4x is hard to see. Does not "
             "raise what a game asks for, and anisotropic_override wins over "
             "it. Read when a sampler is selected.",
             "GPU");

DEFINE_bool(use_fuzzy_alpha_epsilon, false,
            "Use approximate compare for alpha values to prevent flickering on "
            "NVIDIA graphics cards",
            "GPU");

DEFINE_bool(
    texture_gradient_exp_bias, false,
    "Apply the per-axis gradient exponent biases (LodBiasH/V, word 4 of the "
    "fetch constant) when sampling with computed gradients. The biases are zero "
    "in most games, and honoring them costs a handful of integer ops plus two "
    "multiplies in every gradient texture fetch, which is measurable where "
    "fragment shading is the bottleneck.",
    "GPU");
