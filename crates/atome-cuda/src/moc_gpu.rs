// SPDX-License-Identifier: MIT

//! Host launch metadata, pure-Rust bit-parity CPU reference mirror, and CUDA launch
//! helper for `moc_2d_kernels.cu` (`moc_sweep_ray_batch_f64`).
//!
//! ## Determinism & Layout Invariants
//!
//! - **Flat CSR ray segments:** `ray_offsets` (`len == n_rays + 1`, endpoints `[0, n_segs]`)
//!   partitions `seg_fsr_ids` and `seg_lengths` into contiguous per-ray spans so each CUDA
//!   thread writes strictly disjoint `psi_out[r]` and `seg_flux_delta[start..end]`.
//! - **Non-contracted IEEE-754 parity:** `moc_2d_kernels.cu` is compiled with `--fmad=false`
//!   and verified structurally by `opgraph` (`opgraph_moc_2d_sweep_matches_unmodified_cu`);
//!   [`moc_sweep_ray_batch_cpu_ref`] mirrors the exact arithmetic parenthesization and
//!   `tau > 0.0` void-segment guard.
//!
//! # Examples
//!
//! ```
//! use atome_cuda::{MocGpuConfig, moc_sweep_ray_batch_cpu_ref};
//!
//! let cfg = MocGpuConfig::default();
//! cfg.validate()?;
//! let out = moc_sweep_ray_batch_cpu_ref(
//!     &[0, 1],
//!     &[0],
//!     &[0.5],
//!     &[0.1],
//!     &[0.4],
//!     &[1.0],
//!     1.0,
//!     &[2.0],
//! )?;
//! assert!(out.psi_out[0] < 2.0 && out.psi_out[0] > 1.0);
//! # Ok::<(), atome_cuda::CudaError>(())
//! ```

use crate::CudaError;
use atome_kernel::cast::u32_to_usize;

// - constants section                                                                - //

/// Default 1D CUDA block size for `moc_sweep_ray_batch_f64` (matches `__launch_bounds__`).
pub const MOC_SWEEP_BLOCK_SIZE: u32 = 128;

/// Exact `extern "C"` kernel symbol name inside `moc_2d_kernels.cu`.
pub const MOC_SWEEP_KERNEL_NAME: &str = "moc_sweep_ray_batch_f64";

// - structures section                                                               - //

/// Launch configuration and validation metadata for 2D MOC ray-batch GPU sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MocGpuConfig {
    /// CUDA threads per block (must be in `1..=1024`, default `128`).
    pub block_size: u32,
    /// Inverse polar sine `1.0 / sin(theta_p)` (`> 0.0`, finite).
    pub inv_sin_theta: f64,
}

impl Default for MocGpuConfig {
    fn default() -> Self {
        Self {
            block_size: MOC_SWEEP_BLOCK_SIZE,
            inv_sin_theta: 1.0,
        }
    }
}

impl MocGpuConfig {
    // functions
    /// Validates block size and polar angle factor.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on invalid configuration parameters.
    #[inline]
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.block_size == 0 || self.block_size > 1024 {
            return Err(CudaError::InvalidInput(format!(
                "MocGpuConfig block_size={} must be in 1..=1024",
                self.block_size
            )));
        }
        if !self.inv_sin_theta.is_finite() || self.inv_sin_theta <= 0.0 {
            return Err(CudaError::InvalidInput(
                "MocGpuConfig inv_sin_theta must be finite and > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// CPU-parity output of [`moc_sweep_ray_batch_cpu_ref`].
#[derive(Clone, Debug, PartialEq)]
pub struct MocSweepBatchOutput {
    /// Outgoing angular flux per ray (`len == n_rays`).
    pub psi_out: Vec<f64>,
    /// Per-segment scalar-flux streaming increment (`len == n_segs`).
    pub seg_flux_delta: Vec<f64>,
}

// - functions section                                                                - //

/// Pure-Rust CPU mirror of `moc_sweep_ray_batch_f64` using identical non-contracted
/// IEEE-754 operation order (`--fmad=false`).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on array length mismatches, out-of-bounds offsets
/// or FSR indices, or non-finite inputs.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact moc_sweep_ray_batch_f64 CUDA kernel parameter list"
)]
pub fn moc_sweep_ray_batch_cpu_ref(
    ray_offsets: &[u32],
    seg_fsr_ids: &[u32],
    seg_lengths: &[f64],
    ray_weights: &[f64],
    fsr_sig_t: &[f64],
    fsr_q_bar: &[f64],
    inv_sin_theta: f64,
    psi_in: &[f64],
) -> Result<MocSweepBatchOutput, CudaError> {
    if ray_offsets.is_empty() {
        return Err(CudaError::InvalidInput(
            "moc_sweep_ray_batch_cpu_ref: ray_offsets must be non-empty".to_owned(),
        ));
    }
    let n_rays = ray_offsets.len() - 1;
    let n_segs = seg_fsr_ids.len();
    if seg_lengths.len() != n_segs
        || ray_weights.len() != n_rays
        || psi_in.len() != n_rays
        || fsr_sig_t.len() != fsr_q_bar.len()
    {
        return Err(CudaError::InvalidInput(
            "moc_sweep_ray_batch_cpu_ref: input slice length mismatch".to_owned(),
        ));
    }
    if !inv_sin_theta.is_finite() || inv_sin_theta <= 0.0 {
        return Err(CudaError::InvalidInput(
            "moc_sweep_ray_batch_cpu_ref: inv_sin_theta must be finite and > 0"
                .to_owned(),
        ));
    }
    if u32_to_usize(ray_offsets[0]) != 0 || u32_to_usize(ray_offsets[n_rays]) != n_segs {
        return Err(CudaError::InvalidInput(
            "moc_sweep_ray_batch_cpu_ref: ray_offsets endpoints must be [0, n_segs]"
                .to_owned(),
        ));
    }

    let n_fsr = fsr_sig_t.len();
    let mut psi_out = vec![0.0_f64; n_rays];
    let mut seg_flux_delta = vec![0.0_f64; n_segs];

    for r in 0..n_rays {
        let start = u32_to_usize(ray_offsets[r]);
        let end = u32_to_usize(ray_offsets[r + 1]);
        if start > end || end > n_segs {
            return Err(CudaError::InvalidInput(format!(
                "moc_sweep_ray_batch_cpu_ref: invalid ray_offsets[{r}] = [{start}, {end})"
            )));
        }
        let weight = ray_weights[r];
        let mut psi = psi_in[r];
        for k in start..end {
            let fsr = u32_to_usize(seg_fsr_ids[k]);
            if fsr >= n_fsr {
                return Err(CudaError::InvalidInput(format!(
                    "moc_sweep_ray_batch_cpu_ref: fsr id {fsr} >= {n_fsr}"
                )));
            }
            let seg_len = seg_lengths[k];
            let sig_t = fsr_sig_t[fsr];
            let q_bar = fsr_q_bar[fsr];
            // Exact left-associated product matching `moc_sweep_ray_batch_f64` (`--fmad=false`).
            let tau = (sig_t * seg_len) * inv_sin_theta;
            if tau > 0.0 {
                let one_minus_exp = 1.0 - (-tau).exp();
                let delta = psi - q_bar;
                let delta_psi = delta * one_minus_exp;
                psi -= delta_psi;
                seg_flux_delta[k] = (delta_psi * weight) / sig_t;
            } else {
                // Void / zero-optical-thickness segment leaves angular flux unchanged.
                seg_flux_delta[k] = 0.0;
            }
        }
        psi_out[r] = psi;
    }

    Ok(MocSweepBatchOutput {
        psi_out,
        seg_flux_delta,
    })
}

/// Device-side launcher for `moc_sweep_ray_batch_f64` (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuMoc2dEngine<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

#[cfg(feature = "cuda")]
impl<'a> GpuMoc2dEngine<'a> {
    // constructors
    /// Binds the MOC sweep engine to an active CUDA runtime and kernel library.
    #[must_use]
    pub const fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    // functions
    /// Executes `moc_sweep_ray_batch_f64` on GPU for a batch of cyclic rays and returns
    /// outgoing angular fluxes and per-segment scalar-flux streaming increments.
    ///
    /// # Errors
    /// Returns [`CudaError`] on invalid inputs, grid overflow, or CUDA runtime errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches exact moc_sweep_ray_batch_f64 CUDA kernel parameter list"
    )]
    pub fn sweep_ray_batch_f64(
        &self,
        ray_offsets: &[u32],
        seg_fsr_ids: &[u32],
        seg_lengths: &[f64],
        ray_weights: &[f64],
        fsr_sig_t: &[f64],
        fsr_q_bar: &[f64],
        psi_in: &[f64],
        cfg: MocGpuConfig,
    ) -> Result<MocSweepBatchOutput, CudaError> {
        cfg.validate()?;
        if ray_offsets.is_empty() {
            return Err(CudaError::InvalidInput(
                "GpuMoc2dEngine: ray_offsets must be non-empty".to_owned(),
            ));
        }
        let n_rays = ray_offsets.len() - 1;
        let n_segs = seg_fsr_ids.len();
        let n_fsr = fsr_sig_t.len();
        if n_rays == 0 {
            return Ok(MocSweepBatchOutput {
                psi_out: Vec::new(),
                seg_flux_delta: Vec::new(),
            });
        }
        let n_rays_i32 = i32::try_from(n_rays).map_err(|_| {
            CudaError::InvalidInput(format!("n_rays={n_rays} overflows i32"))
        })?;
        let ray_off_i32: Vec<i32> = ray_offsets
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                CudaError::InvalidInput("ray_offsets overflows i32".to_owned())
            })?;
        let seg_fsr_i32: Vec<i32> = seg_fsr_ids
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                CudaError::InvalidInput("seg_fsr_ids overflows i32".to_owned())
            })?;

        let grid = crate::kernels::checked_grid_1d(n_rays, cfg.block_size)?;
        let stream = self.rt.context().default_stream();
        let d_off = stream
            .clone_htod(&ray_off_i32)
            .map_err(|e| CudaError::Device(format!("htod ray_offsets: {e:?}")))?;
        let d_fsr = stream
            .clone_htod(&seg_fsr_i32)
            .map_err(|e| CudaError::Device(format!("htod seg_fsr_ids: {e:?}")))?;
        let d_len = stream
            .clone_htod(seg_lengths)
            .map_err(|e| CudaError::Device(format!("htod seg_lengths: {e:?}")))?;
        let d_w = stream
            .clone_htod(ray_weights)
            .map_err(|e| CudaError::Device(format!("htod ray_weights: {e:?}")))?;
        let d_st = stream
            .clone_htod(fsr_sig_t)
            .map_err(|e| CudaError::Device(format!("htod fsr_sig_t: {e:?}")))?;
        let d_q = stream
            .clone_htod(fsr_q_bar)
            .map_err(|e| CudaError::Device(format!("htod fsr_q_bar: {e:?}")))?;
        let d_psi_in = stream
            .clone_htod(psi_in)
            .map_err(|e| CudaError::Device(format!("htod psi_in: {e:?}")))?;
        let mut d_psi_out = stream
            .alloc_zeros::<f64>(n_rays)
            .map_err(|e| CudaError::Device(format!("alloc psi_out: {e:?}")))?;
        let mut d_delta = stream
            .alloc_zeros::<f64>(n_segs.max(1))
            .map_err(|e| CudaError::Device(format!("alloc seg_flux_delta: {e:?}")))?;

        crate::launch::CheckedLaunch::new(
            &stream,
            &self.lib.moc_sweep_ray_batch_f64,
            MOC_SWEEP_KERNEL_NAME,
        )?
        .int(&n_rays_i32)
        .src_i32(&d_off, n_rays + 1)
        .src_i32(&d_fsr, n_segs)
        .src_f64(&d_len, n_segs)
        .src_f64(&d_w, n_rays)
        .src_f64(&d_st, n_fsr)
        .src_f64(&d_q, n_fsr)
        .real(&cfg.inv_sin_theta)
        .src_f64(&d_psi_in, n_rays)
        .dst_f64(&mut d_psi_out, n_rays)
        .dst_f64(&mut d_delta, n_segs)
        .launch(grid, cfg.block_size)?;

        let psi_out = stream
            .clone_dtoh(&d_psi_out)
            .map_err(|e| CudaError::Device(format!("dtoh psi_out: {e:?}")))?;
        let mut seg_flux_delta = stream
            .clone_dtoh(&d_delta)
            .map_err(|e| CudaError::Device(format!("dtoh seg_flux_delta: {e:?}")))?;
        seg_flux_delta.truncate(n_segs);
        Ok(MocSweepBatchOutput {
            psi_out,
            seg_flux_delta,
        })
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests verify MOC GPU config validation and CPU parity mirror"
)]
mod tests {
    use super::*;

    #[test]
    fn moc_cpu_ref_handles_attenuating_and_void_segments() {
        let cfg = MocGpuConfig::default();
        cfg.validate().expect("default config valid");
        let out = moc_sweep_ray_batch_cpu_ref(
            &[0, 2, 3],
            &[0, 1, 1],
            &[0.5, 0.25, 0.4],
            &[0.05, 0.08],
            &[0.4, 0.0],
            &[1.2, 0.5],
            1.0 / 0.537_707,
            &[2.0, 1.5],
        )
        .expect("cpu ref sweep");

        assert_eq!(out.psi_out.len(), 2);
        assert_eq!(out.seg_flux_delta.len(), 3);
        // Ray 0 seg 0 attenuates toward q_bar = 1.2; seg 1 (tau == 0) leaves psi unchanged.
        assert!(out.psi_out[0] < 2.0 && out.psi_out[0] > 1.2);
        assert!((out.seg_flux_delta[1]).abs() < 1.0e-15);
        // Ray 1 only crosses void FSR 1 (tau == 0).
        assert!((out.psi_out[1] - 1.5).abs() < 1.0e-15);
        assert!((out.seg_flux_delta[2]).abs() < 1.0e-15);
    }
}
