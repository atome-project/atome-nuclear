// SPDX-License-Identifier: MIT

//! # Live-GPU wave-front reactor ray-tracer (`--features cuda`)
//!
//! Compiles and dispatches `kernels/reactor_rt.cu` (`reactor_init_rays`,
//! `reactor_trace_rays`, `reactor_accumulate_chunk`) on NVIDIA GPUs via
//! `atome_mc_cuda::driver::GpuLaunch`. Strictly `#![forbid(unsafe_code)]`.

use crate::scene::{ReactorConfig, build_camera};
use crate::trace::FrameBuffer;
use crate::tracks::{TrackletBuffer, generate_tracklets};
use atome_mc_cuda::driver::{
    CudaFunction, CudaModule, CudaRuntime, CudaStream, GpuLaunch, PtxDiskCache,
};
use atome_mc_cuda::launch::{BlockRule, GridRule, KernelDescriptor, ParamKind};
use atome_mc_kernel::error::McError;
use std::sync::Arc;

use ParamKind::{ConstF64, ConstU32, F64, MutF64, MutU32, MutU64, U32, U64};

// - kernel descriptor section                                                        - //

/// Embedded header-free CUDA C++20 source for `reactor_rt.cu`.
pub const REACTOR_RT_SRC: &str = include_str!("../kernels/reactor_rt.cu");

/// Static [`KernelDescriptor`] matching `reactor_init_rays` (32 parameters).
#[rustfmt::skip]
pub const REACTOR_INIT_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "reactor_rt",
    name: "reactor_init_rays",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        U32, U32, U32, U32, U32, U32, U32,
        U64, U64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64, F64,
        F64, F64,
        MutF64, MutF64, MutF64,
        MutF64, MutF64, MutF64,
        MutU64, MutU64, MutU32,
    ],
};

/// Static [`KernelDescriptor`] matching `reactor_trace_rays` (21 parameters).
#[rustfmt::skip]
pub const REACTOR_TRACE_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "reactor_rt",
    name: "reactor_trace_rays",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstF64, ConstF64, ConstF64,
        ConstU32, ConstF64,
        U32, U32, F64, U32,
        MutF64, MutF64, MutF64,
    ],
};

/// Static [`KernelDescriptor`] matching `reactor_accumulate_chunk` (8 parameters).
#[rustfmt::skip]
pub const REACTOR_ACCUM_DESCRIPTOR: KernelDescriptor = KernelDescriptor {
    module: "reactor_rt",
    name: "reactor_accumulate_chunk",
    block_rule: BlockRule::Exact(256),
    grid_rule: GridRule::Any,
    static_shared_bytes: 0,
    params: &[
        ConstF64, ConstF64, ConstF64,
        MutF64, MutF64, MutF64,
        U32, U32,
    ],
};

const DEFAULT_BLOCK_DIM: u32 = 256;

// - renderer section                                                                 - //

/// Cached CUDA kernels and default stream for repeated frame/tile rendering.
pub struct GpuReactorRenderer {
    _module: Arc<CudaModule>,
    init_fn: CudaFunction,
    trace_fn: CudaFunction,
    accum_fn: CudaFunction,
    stream: Arc<CudaStream>,
}

impl GpuReactorRenderer {
    /// Compiles/loads `reactor_rt.cu` via NVRTC with `--fmad=false` precision flags.
    ///
    /// # Errors
    /// Returns [`McError`] if NVRTC compilation or function lookup fails.
    pub fn new(rt: &CudaRuntime, cache: &PtxDiskCache) -> Result<Self, McError> {
        let module =
            rt.compile_and_load_module(cache, "reactor_rt", REACTOR_RT_SRC, &[])?;
        let init_fn = CudaRuntime::load_function(&module, "reactor_init_rays")?;
        let trace_fn = CudaRuntime::load_function(&module, "reactor_trace_rays")?;
        let accum_fn = CudaRuntime::load_function(&module, "reactor_accumulate_chunk")?;
        let stream = rt.default_stream();
        Ok(Self {
            _module: module,
            init_fn,
            trace_fn,
            accum_fn,
            stream,
        })
    }

    /// Renders a horizontal tile `[row_start .. row_start + tile_height)` on GPU.
    ///
    /// # Errors
    /// Returns [`McError`] on invalid bounds, allocation failure, or launch failure.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates checked HtoD track upload, chunked ray trace, and DtoH readback"
    )]
    pub fn render_tile(
        &self,
        rt: &CudaRuntime,
        cfg: &ReactorConfig,
        tracks: &TrackletBuffer,
        row_start: usize,
        tile_height: usize,
    ) -> Result<FrameBuffer, McError> {
        if cfg.width == 0
            || cfg.height == 0
            || tile_height == 0
            || row_start + tile_height > cfg.height
        {
            return Err(McError::Launch(
                "invalid GPU reactor tile bounds".to_owned(),
            ));
        }
        let n_pixels = cfg.width * tile_height;
        let total_spp = cfg.spp.max(1);
        let chunk_spp = total_spp.min(8);
        let max_chunk_rays =
            n_pixels.saturating_mul(usize::try_from(chunk_spp).unwrap_or(1));
        let cam = build_camera(cfg);
        let n_tr = tracks.len();
        let n_tr_u32 = u32::try_from(n_tr)
            .map_err(|_| McError::Launch("track count overflows u32".into()))?;
        let n_pix_u32 = u32::try_from(n_pixels)
            .map_err(|_| McError::Launch("n_pixels overflows u32".into()))?;
        let w_u32 = u32::try_from(cfg.width)
            .map_err(|_| McError::Launch("width overflows u32".into()))?;
        let h_u32 = u32::try_from(cfg.height)
            .map_err(|_| McError::Launch("height overflows u32".into()))?;
        let rs_u32 = u32::try_from(row_start)
            .map_err(|_| McError::Launch("row_start overflows u32".into()))?;
        let th_u32 = u32::try_from(tile_height)
            .map_err(|_| McError::Launch("tile_height overflows u32".into()))?;

        let s = &self.stream;
        let d_tr_x0 = rt.htod(s, &tracks.x0)?;
        let d_tr_y0 = rt.htod(s, &tracks.y0)?;
        let d_tr_z0 = rt.htod(s, &tracks.z0)?;
        let d_tr_x1 = rt.htod(s, &tracks.x1)?;
        let d_tr_y1 = rt.htod(s, &tracks.y1)?;
        let d_tr_z1 = rt.htod(s, &tracks.z1)?;
        let d_tr_kind = rt.htod(s, &tracks.kind)?;
        let d_tr_int = rt.htod(s, &tracks.intensity)?;

        let mut d_ox = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_oy = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_oz = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_dx = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_dy = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_dz = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_ro = rt.alloc_zeros::<u64>(s, max_chunk_rays)?;
        let mut d_rc = rt.alloc_zeros::<u64>(s, max_chunk_rays)?;
        let mut d_err = rt.alloc_zeros::<u32>(s, max_chunk_rays)?;
        let mut d_rr = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_rg = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_rb = rt.alloc_zeros::<f64>(s, max_chunk_rays)?;
        let mut d_ar = rt.alloc_zeros::<f64>(s, n_pixels)?;
        let mut d_ag = rt.alloc_zeros::<f64>(s, n_pixels)?;
        let mut d_ab = rt.alloc_zeros::<f64>(s, n_pixels)?;

        let scene_id = cfg.scene.id();
        let mut offset = 0_u32;
        while offset < total_spp {
            let cur_spp = (total_spp - offset).min(chunk_spp);
            let cur_rays = n_pixels.saturating_mul(usize::try_from(cur_spp).unwrap_or(1));
            let cur_rays_u32 = u32::try_from(cur_rays)
                .map_err(|_| McError::Launch("chunk_rays overflows u32".into()))?;
            let grid_rays = cur_rays_u32.div_ceil(DEFAULT_BLOCK_DIM);
            let grid_pix = n_pix_u32.div_ceil(DEFAULT_BLOCK_DIM);

            GpuLaunch::new(s, &self.init_fn, &REACTOR_INIT_DESCRIPTOR)
                .u32(&w_u32)
                .u32(&h_u32)
                .u32(&rs_u32)
                .u32(&th_u32)
                .u32(&total_spp)
                .u32(&offset)
                .u32(&cur_spp)
                .u64(&cfg.seed)
                .u64(&cfg.frame_index)
                .f64(&cam.eye[0])
                .f64(&cam.eye[1])
                .f64(&cam.eye[2])
                .f64(&cam.fwd[0])
                .f64(&cam.fwd[1])
                .f64(&cam.fwd[2])
                .f64(&cam.right[0])
                .f64(&cam.right[1])
                .f64(&cam.right[2])
                .f64(&cam.up[0])
                .f64(&cam.up[1])
                .f64(&cam.up[2])
                .f64(&cam.half_w)
                .f64(&cam.half_h)
                .mut_f64(&mut d_ox, max_chunk_rays)
                .mut_f64(&mut d_oy, max_chunk_rays)
                .mut_f64(&mut d_oz, max_chunk_rays)
                .mut_f64(&mut d_dx, max_chunk_rays)
                .mut_f64(&mut d_dy, max_chunk_rays)
                .mut_f64(&mut d_dz, max_chunk_rays)
                .mut_u64(&mut d_ro, max_chunk_rays)
                .mut_u64(&mut d_rc, max_chunk_rays)
                .mut_u32(&mut d_err, max_chunk_rays)
                .launch_1d(grid_rays, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(s, &self.trace_fn, &REACTOR_TRACE_DESCRIPTOR)
                .const_f64(&d_ox, max_chunk_rays)
                .const_f64(&d_oy, max_chunk_rays)
                .const_f64(&d_oz, max_chunk_rays)
                .const_f64(&d_dx, max_chunk_rays)
                .const_f64(&d_dy, max_chunk_rays)
                .const_f64(&d_dz, max_chunk_rays)
                .const_f64(&d_tr_x0, n_tr)
                .const_f64(&d_tr_y0, n_tr)
                .const_f64(&d_tr_z0, n_tr)
                .const_f64(&d_tr_x1, n_tr)
                .const_f64(&d_tr_y1, n_tr)
                .const_f64(&d_tr_z1, n_tr)
                .const_u32(&d_tr_kind, n_tr)
                .const_f64(&d_tr_int, n_tr)
                .u32(&n_tr_u32)
                .u32(&scene_id)
                .f64(&cfg.rod_insertion)
                .u32(&cur_rays_u32)
                .mut_f64(&mut d_rr, max_chunk_rays)
                .mut_f64(&mut d_rg, max_chunk_rays)
                .mut_f64(&mut d_rb, max_chunk_rays)
                .launch_1d(grid_rays, DEFAULT_BLOCK_DIM)?;

            GpuLaunch::new(s, &self.accum_fn, &REACTOR_ACCUM_DESCRIPTOR)
                .const_f64(&d_rr, max_chunk_rays)
                .const_f64(&d_rg, max_chunk_rays)
                .const_f64(&d_rb, max_chunk_rays)
                .mut_f64(&mut d_ar, n_pixels)
                .mut_f64(&mut d_ag, n_pixels)
                .mut_f64(&mut d_ab, n_pixels)
                .u32(&n_pix_u32)
                .u32(&cur_spp)
                .launch_1d(grid_pix, DEFAULT_BLOCK_DIM)?;

            offset += cur_spp;
        }

        let ar = rt.dtoh(s, &d_ar)?;
        let ag = rt.dtoh(s, &d_ag)?;
        let ab = rt.dtoh(s, &d_ab)?;
        let inv_spp = 1.0 / f64::from(total_spp);
        let mut rgb = Vec::with_capacity(n_pixels);
        for i in 0..n_pixels {
            let r = ar.get(i).copied().unwrap_or(0.0) * inv_spp;
            let g = ag.get(i).copied().unwrap_or(0.0) * inv_spp;
            let b = ab.get(i).copied().unwrap_or(0.0) * inv_spp;
            rgb.push([r, g, b]);
        }
        Ok(FrameBuffer {
            width: cfg.width,
            height: tile_height,
            rgb,
        })
    }

    /// Renders a full frame in bounded horizontal strips of `tile_height` rows.
    ///
    /// # Errors
    /// Returns [`McError`] if track generation or any tile launch fails.
    pub fn render_frame_tiled(
        &self,
        rt: &CudaRuntime,
        cfg: &ReactorConfig,
        tile_height: usize,
    ) -> Result<FrameBuffer, McError> {
        let tracks =
            generate_tracklets(cfg.scene, cfg.seed, cfg.time_phase, cfg.rod_insertion)?;
        let step = tile_height.max(1).min(cfg.height);
        let mut rgb = Vec::with_capacity(cfg.width * cfg.height);
        let mut y0 = 0_usize;
        while y0 < cfg.height {
            let th = step.min(cfg.height - y0);
            let tile = self.render_tile(rt, cfg, &tracks, y0, th)?;
            rgb.extend_from_slice(&tile.rgb);
            y0 += th;
        }
        Ok(FrameBuffer {
            width: cfg.width,
            height: cfg.height,
            rgb,
        })
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::SceneKind;
    use crate::trace::{compare_frames, render_frame_cpu};
    use atome_mc_cuda::driver::cuda_libraries_present;

    #[test]
    #[allow(
        clippy::print_stderr,
        reason = "GPU parity test logs graceful skip and ULP metrics"
    )]
    fn gpu_reactor_rt_matches_cpu_parity() -> Result<(), McError> {
        let require = std::env::var("ATOME_REQUIRE_GPU").is_ok_and(|v| v.trim() == "1");
        if !cuda_libraries_present() {
            assert!(!require, "gpu_reactor_rt_matches_cpu_parity: GPU required");
            eprintln!("[gpu-test] gpu_reactor_rt_matches_cpu_parity: skipped");
            return Ok(());
        }
        let rt = match CudaRuntime::try_init(0) {
            Ok(rt) => rt,
            Err(e) => {
                assert!(
                    !require,
                    "gpu_reactor_rt_matches_cpu_parity: init failed: {e}"
                );
                eprintln!("[gpu-test] gpu_reactor_rt_matches_cpu_parity: skipped");
                return Ok(());
            }
        };
        let cache = PtxDiskCache::from_env_or_temp("atome_reactor_rt_gpu_tests");
        let renderer = GpuReactorRenderer::new(&rt, &cache)?;
        for scene in [SceneKind::Spx, SceneKind::Pwr] {
            let cfg = ReactorConfig::parity_default(scene);
            let cpu = render_frame_cpu(&cfg)?;
            let gpu_a = renderer.render_frame_tiled(&rt, &cfg, 9)?;
            let gpu_b = renderer.render_frame_tiled(&rt, &cfg, cfg.height)?;
            let det = compare_frames(&gpu_a, &gpu_b)?;
            assert_eq!(det.max_ulp_diff, 0);
            let cmp = compare_frames(&cpu, &gpu_a)?;
            eprintln!(
                "REACTOR_GPU_PARITY scene={} max_ulp={} max_abs_diff={:.3e}",
                scene.slug(),
                cmp.max_ulp_diff,
                cmp.max_abs_diff
            );
            assert!(cmp.max_abs_diff <= 1.0e-9);
        }
        Ok(())
    }
}
