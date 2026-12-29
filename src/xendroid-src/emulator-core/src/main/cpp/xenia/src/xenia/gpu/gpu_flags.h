/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_GPU_FLAGS_H_
#define XENIA_GPU_GPU_FLAGS_H_
#include "xenia/base/cvar.h"

DECLARE_path(trace_gpu_prefix);
DECLARE_bool(trace_gpu_stream);
DECLARE_path(trace_gpu_frame_request);
DECLARE_uint32(trace_replay_log_every);
DECLARE_bool(trace_gpu_texture_ram_always);

DECLARE_path(dump_shaders);

DECLARE_bool(guest_display_refresh_cap);
DECLARE_uint32(cp_wait_reg_mem_poll_us);

DECLARE_uint32(framerate_limit);
DECLARE_bool(framerate_limit_adaptive);
DECLARE_uint32(framerate_limit_adaptive_mid);

void SetGuestDisplayRefreshCap(bool value);
void SetFramerateLimit(uint32_t value);

DECLARE_bool(gpu_allow_invalid_fetch_constants);

DECLARE_bool(shared_memory_zero_copy);

DECLARE_bool(memexport_await_fences);
DECLARE_bool(memexport_bound_ranges);
DECLARE_uint32(gpu_rptr_writeback_interval_dwords);
DECLARE_bool(log_cp_frame_breakdown);

DECLARE_bool(non_seamless_cube_map);

DECLARE_bool(half_pixel_offset);

DECLARE_string(occlusion_query);

DECLARE_int32(occlusion_query_fake_lower_threshold);

DECLARE_int32(occlusion_query_fake_upper_threshold);

DECLARE_bool(occlusion_query_log);

DECLARE_int32(occlusion_query_querybatch_range);

DECLARE_double(occlusion_query_saturation);

// Returns the guest vblank rate in Hz (50 for PAL, 60 for NTSC).
// Based on use_50Hz_mode cvar.
uint32_t GetGuestVblankRateHz();

DECLARE_int32(anisotropic_override);
DECLARE_int32(anisotropic_cap);

DECLARE_bool(disassemble_pm4);

DECLARE_bool(gpu_debug_markers);

// Returns true if GPU debug markers should be enabled.
// Checks the CVAR and also detects if RenderDoc is attached.
// Result is cached after first call for efficiency.
bool IsGpuDebugMarkersEnabled();

DECLARE_string(render_target_path);

DECLARE_bool(no_discard_stencil_in_transfer_pipelines);

DECLARE_bool(submit_on_primary_buffer_end);

DECLARE_bool(async_shader_compilation);
DECLARE_bool(async_shader_vs_interpreter);
DECLARE_bool(async_shader_vs_interpreter_debug_color);
DECLARE_bool(async_shader_skip_draws);

DECLARE_bool(shader_profiling);

DECLARE_bool(readback_resolve_half_pixel_offset);
DECLARE_bool(readback_resolve_sync);
DECLARE_bool(readback_resolve_uma_sync);
DECLARE_bool(readback_resolve_uma_readwatch);
DECLARE_bool(readback_resolve_uma_provider);
DECLARE_bool(readback_resolve_uma_skip_cpu_written);
DECLARE_bool(gpu_untile_predicated_tiling);
DECLARE_bool(gpu_resolve_watch_fastpath);

DECLARE_bool(gpu_3d_to_2d_texture);

DECLARE_bool(use_fuzzy_alpha_epsilon);

DECLARE_bool(texture_gradient_exp_bias);

#define XE_GPU_FINE_GRAINED_DRAW_SCOPES 1

#endif  // XENIA_GPU_GPU_FLAGS_H_
