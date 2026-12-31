// SPDX-License-Identifier: MIT

//! Creusot-verified Method of Characteristics (MOC) ray-tracing contracts (`C53` & `C54`).
//!
//! - `C53`: Azimuthal angle count (`>= 2`, even), reflective/cyclic angle-pairing involution,
//!   pitch-covering track count (`>= 1`), and cyclic ray-spacing adjustment.
//! - `C54`: CSR ray-to-segment table bounds (`ray_offsets` monotone, every `fsr_id < n_fsr`),
//!   cancellation-free optical attenuation factor `1 - exp(-tau) in [0, 1]`, and strictly positive
//!   volume renormalization scale `v_geom / v_track`.
//!
//! # Examples
//!
//! ```
//! use atome_nuclear_kernel::moc_rays::{
//!     moc_angle_index_partner, moc_attenuation_factor, moc_azimuthal_count,
//!     validate_moc_segment_table,
//! };
//!
//! let n_azim = moc_azimuthal_count(8).ok_or("invalid half count")?;
//! assert_eq!(moc_angle_index_partner(0, n_azim), Some(n_azim - 1));
//! assert!(validate_moc_segment_table(3, &[0, 2, 4], &[0, 1, 2, 0]));
//! assert!(moc_attenuation_factor(1.0)? > 0.6);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use std::sync::OnceLock;

#[cfg(not(creusot))]
use atome_kernel::units::SolverErr;

// - constants section                                                                - //

/// Largest supported half-circle azimuthal quadrature count (`n_azim = 2 * n_half`).
pub const MOC_MAX_N_HALF: usize = 1_000_000;

/// Number of uniformly spaced optical-thickness bins in [`MocExpLut`] (`2400 * 8 B = 19.2 KiB`).
#[cfg(not(creusot))]
pub const MOC_EXP_LUT_BINS: usize = 2400;

/// Bin width `h = 2^-6 = 0.015625` (exact in IEEE-754 binary64) for [`MocExpLut`].
#[cfg(not(creusot))]
const MOC_EXP_LUT_H: f64 = 0.015_625;

/// Inverse bin width `1 / h = 64.0` (exact in IEEE-754 binary64) for [`MocExpLut`].
#[cfg(not(creusot))]
pub const MOC_EXP_LUT_INV_H: f64 = 64.0;

/// Cutoff optical thickness `tau_max = 2400 / 64 = 37.5` (`exp(-37.5) < f64::EPSILON / 2`).
#[cfg(not(creusot))]
pub const MOC_EXP_LUT_TAU_MAX: f64 = 37.5;

/// Pre-scaled cutoff `tau_max * 64.0 = 2400.0` for [`MocExpLut::eval_scaled`].
#[cfg(not(creusot))]
const MOC_EXP_LUT_SCALED_MAX: f64 = 2400.0;

/// Taylor coefficients of `1 - exp(-u * h)` for `u in [0, 1)` with `h = 1/64`.
#[cfg(not(creusot))]
const MOC_LUT_C1: f64 = MOC_EXP_LUT_H;
#[cfg(not(creusot))]
const MOC_LUT_C2: f64 = -0.5 * MOC_LUT_C1 * MOC_LUT_C1;
#[cfg(not(creusot))]
const MOC_LUT_C3: f64 = (1.0 / 6.0) * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1;
#[cfg(not(creusot))]
const MOC_LUT_C4: f64 = -(1.0 / 24.0) * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1;
#[cfg(not(creusot))]
const MOC_LUT_C5: f64 =
    (1.0 / 120.0) * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1 * MOC_LUT_C1;
#[cfg(not(creusot))]
const MOC_LUT_C6: f64 = -(1.0 / 720.0)
    * MOC_LUT_C1
    * MOC_LUT_C1
    * MOC_LUT_C1
    * MOC_LUT_C1
    * MOC_LUT_C1
    * MOC_LUT_C1;

// - structures section                                                               - //

/// Opaque zero-`#[trusted]` bridge converting a scaled optical thickness (`tau * 64.0`)
/// into a candidate lookup-table bin index (`C54`).
///
/// No postcondition is assumed on [`Self::scaled_to_bin`]; callers pass the returned
/// index through [`moc_lut_bin_clamped`] to enforce `k < n_bins` in safe verified Rust.
pub trait MocLutIndexOps {
    /// Converts a scaled optical thickness into a raw candidate lookup-table bin index.
    fn scaled_to_bin(scaled: f64) -> usize;
}

/// Native IEEE-754 bin-index conversion for [`MocExpLut::eval_scaled`].
#[cfg(not(creusot))]
struct NativeMocLutIndex;

#[cfg(not(creusot))]
impl MocLutIndexOps for NativeMocLutIndex {
    #[inline(always)]
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "hot MOC inner-sweep conversion; caller clamps scaled to [0.0, 2400.0] and floors it"
    )]
    fn scaled_to_bin(scaled: f64) -> usize {
        scaled.floor() as usize
    }
}

/// Bounds-guards the candidate LUT bin produced by [`MocLutIndexOps::scaled_to_bin`],
/// guaranteeing `k < n_bins` whenever `Some(k)` is returned (`C54`).
#[ensures(match result {
    Some(k) => k@ < n_bins@,
    None => true,
})]
#[must_use]
pub fn moc_lut_bin_clamped<I: MocLutIndexOps>(
    scaled: f64,
    n_bins: usize,
) -> Option<usize> {
    let k = I::scaled_to_bin(scaled);
    if k < n_bins { Some(k) } else { None }
}

/// L1-resident (`19.2 KiB` fixed) lookup table for machine-precision `1 - exp(-tau)`.
///
/// Stores `exp(-k * h)` for `k in 0..2400` with exact binary64 step `h = 1/64 = 2^-6`
/// covering `[0, 37.5)`. Inside each bin, `dt = tau - k * h in [0, 2^-6)` is evaluated
/// via a degree-5 Horner polynomial for `(1 - exp(-dt)) / dt`, avoiding both `exp()` calls
/// and catastrophic cancellation near `tau = 0`.
#[cfg(not(creusot))]
#[derive(Debug)]
pub struct MocExpLut {
    /// Precomputed `exp(-k * h)` entries (`len == MOC_EXP_LUT_BINS`).
    exp_neg: Box<[f64]>,
}

#[cfg(not(creusot))]
impl MocExpLut {
    /// Builds the `2400`-entry L1-resident optical attenuation lookup table.
    #[must_use]
    fn build() -> Self {
        let mut exp_neg = Vec::with_capacity(MOC_EXP_LUT_BINS);
        for k in 0..MOC_EXP_LUT_BINS {
            #[allow(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "k < 2400 fits exactly in IEEE-754 f64 mantissa"
            )]
            let tau_k = (k as f64) * MOC_EXP_LUT_H;
            exp_neg.push((-tau_k).exp());
        }
        Self {
            exp_neg: exp_neg.into_boxed_slice(),
        }
    }

    /// Returns the fixed heap footprint of the lookup table in bytes (`19_200` B).
    #[inline]
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.exp_neg.len() * core::mem::size_of::<f64>()
    }

    /// Evaluates `1 - exp(-tau)` in `[0.0, 1.0]` for finite non-negative `tau`.
    ///
    /// Returns `0.0` for `tau <= 0.0` and `1.0` for `tau >= 37.5`.
    #[inline]
    #[must_use]
    pub fn eval_nonneg(&self, tau: f64) -> f64 {
        self.eval_scaled(tau * MOC_EXP_LUT_INV_H)
    }

    /// Evaluates `1 - exp(-scaled / 64.0)` in `[0.0, 1.0]` for pre-scaled `scaled = tau * 64.0`.
    ///
    /// Uses `floor()` instead of an integer-to-float round-trip and absorbs the bin width
    /// `h = 2^-6` into the degree-5 Estrin polynomial coefficients so inner MOC sweeps can
    /// fold `64.0 / sin(theta_p)` into the polar weights.
    #[inline]
    #[must_use]
    pub fn eval_scaled(&self, scaled: f64) -> f64 {
        let sc = scaled.clamp(0.0, MOC_EXP_LUT_SCALED_MAX);
        let kf = sc.floor();
        let Some(k) = moc_lut_bin_clamped::<NativeMocLutIndex>(kf, self.exp_neg.len())
        else {
            return 1.0;
        };
        let Some(&e_k) = self.exp_neg.get(k) else {
            return 1.0;
        };
        let u = sc - kf;
        let u2 = u * u;
        let p = (MOC_LUT_C1 + MOC_LUT_C2 * u)
            + u2 * ((MOC_LUT_C3 + MOC_LUT_C4 * u) + u2 * (MOC_LUT_C5 + MOC_LUT_C6 * u));
        (1.0 - e_k) + e_k * (u * p)
    }
}

/// Returns the process-wide `OnceLock`-cached L1-resident [`MocExpLut`] (`19.2 KiB`).
#[cfg(not(creusot))]
#[inline]
#[must_use]
pub fn global_moc_exp_lut() -> &'static MocExpLut {
    static LUT: OnceLock<MocExpLut> = OnceLock::new();
    LUT.get_or_init(MocExpLut::build)
}

/// Checked wrapper around [`MocExpLut::eval_nonneg`] rejecting non-finite or negative `tau`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `tau` is non-finite or `< 0.0`.
#[cfg(not(creusot))]
#[inline]
pub fn moc_attenuation_lut(tau: f64) -> Result<f64, SolverErr> {
    if !tau.is_finite() || tau < 0.0 {
        return Err(SolverErr::InvalidInput(
            "MOC optical thickness tau must be finite and >= 0".to_string(),
        ));
    }
    Ok(global_moc_exp_lut().eval_nonneg(tau))
}

// - functions section                                                                - //

// - c53 azimuthal quadrature, pairing involution, and track counts                   - //

/// Computes the full-circle azimuthal angle count `2 * n_half` (`>= 2`, even), returning `None`
/// if `n_half == 0` or `n_half > MOC_MAX_N_HALF` (`C53`).
#[ensures(match result {
    Some(n_azim) => 1 <= n_half@ && n_half@ <= MOC_MAX_N_HALF@
        && n_azim@ == 2 * n_half@
        && n_azim@ >= 2
        && n_azim@ % 2 == 0,
    None => n_half@ == 0 || n_half@ > MOC_MAX_N_HALF@,
})]
#[must_use]
pub fn moc_azimuthal_count(n_half: usize) -> Option<usize> {
    if n_half == 0 || n_half > MOC_MAX_N_HALF {
        return None;
    }
    Some(2 * n_half)
}

/// Returns the reflective/cyclic partner angle index `n_azim - 1 - i` for an even azimuthal count
/// `n_azim >= 2` and `i < n_azim` (`C53`). Guarantees no fixed points and exact involution.
#[ensures(match result {
    Some(p) => n_azim@ >= 2 && n_azim@ % 2 == 0 && i@ < n_azim@
        && p@ < n_azim@
        && p@ != i@
        && n_azim@ - 1 - p@ == i@,
    None => n_azim@ < 2 || n_azim@ % 2 != 0 || i@ >= n_azim@,
})]
#[must_use]
pub fn moc_angle_index_partner(i: usize, n_azim: usize) -> Option<usize> {
    if n_azim < 2 || !n_azim.is_multiple_of(2) || i >= n_azim {
        return None;
    }
    Some(n_azim - 1 - i)
}

/// Ghost theorem: [`moc_angle_index_partner`] is an involution with no fixed points.
#[logic]
#[requires(n_azim >= 2 && n_azim % 2 == 0 && 0 <= i && i < n_azim)]
#[ensures({
    let p = n_azim - 1 - i;
    0 <= p && p < n_azim && p != i && (n_azim - 1 - p) == i
})]
pub fn moc_angle_partner_involution(i: Int, n_azim: Int) {}

/// Computes the minimum integer track count `ceil(pitch_um / spacing_um) >= 1` covering
/// `pitch_um` (`C53`). Returns `None` if either input is zero or the count overflows `usize`.
#[ensures(match result {
    Some(n) => pitch_um@ > 0 && spacing_um@ > 0
        && n@ >= 1
        && n@ * spacing_um@ >= pitch_um@
        && (n@ - 1) * spacing_um@ < pitch_um@,
    None => pitch_um@ == 0 || spacing_um@ == 0
        || 1 + (pitch_um@ - 1) / spacing_um@ > usize::MAX@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot verifies explicit usize::MAX guard before narrowing u64 to usize"
)]
pub fn moc_track_count_for_pitch(pitch_um: u64, spacing_um: u64) -> Option<usize> {
    if pitch_um == 0 || spacing_um == 0 {
        return None;
    }
    let q = (pitch_um - 1) / spacing_um;
    let n_u64 = q + 1;
    if n_u64 > (usize::MAX as u64) {
        return None;
    }
    Some(n_u64 as usize)
}

/// Adjusts ray spacing and azimuthal angle on a rectangular lattice `[0, lx] x [0, ly]` to enforce
/// cyclic track closure (`C53`).
///
/// Returns `(n_x, n_y, theta_eff, delta_eff)` with `n_x, n_y >= 1`, `theta_eff in (0, pi/2)`, and
/// `0 < delta_eff <= delta_req * (1 + 1e-12)`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if dimensions/spacing are non-positive or non-finite, or
/// if `theta_rad` lies outside `(0, pi/2)`. Returns [`SolverErr::NonConverged`] if track counts
/// overflow `usize` or adjusted quantities are non-finite.
#[cfg(not(creusot))]
pub fn adjust_cyclic_ray_spacing(
    lx: f64,
    ly: f64,
    theta_rad: f64,
    delta_req: f64,
) -> Result<(usize, usize, f64, f64), SolverErr> {
    let half_pi = core::f64::consts::FRAC_PI_2;
    if !lx.is_finite()
        || lx <= 0.0
        || !ly.is_finite()
        || ly <= 0.0
        || !delta_req.is_finite()
        || delta_req <= 0.0
        || !theta_rad.is_finite()
        || theta_rad <= 0.0
        || theta_rad >= half_pi
    {
        return Err(SolverErr::InvalidInput(
            "invalid cyclic MOC ray-spacing inputs".to_string(),
        ));
    }
    let nx_f = (lx * theta_rad.sin() / delta_req).ceil().max(1.0);
    let ny_f = (ly * theta_rad.cos() / delta_req).ceil().max(1.0);
    if !nx_f.is_finite() || !ny_f.is_finite() || nx_f > 1.0e9 || ny_f > 1.0e9 {
        return Err(SolverErr::NonConverged(
            "cyclic MOC track count exceeds supported bound".to_string(),
        ));
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "nx_f and ny_f are verified finite integers in [1.0, 1.0e9]"
    )]
    let (nx, ny) = (nx_f as usize, ny_f as usize);
    let dx = lx / nx_f;
    let dy = ly / ny_f;
    let theta_eff = dy.atan2(dx);
    let delta_eff = dx * theta_eff.sin();
    if !theta_eff.is_finite()
        || theta_eff <= 0.0
        || theta_eff >= half_pi
        || !delta_eff.is_finite()
        || delta_eff <= 0.0
    {
        return Err(SolverErr::NonConverged(
            "adjusted cyclic MOC angle/spacing non-finite or degenerate".to_string(),
        ));
    }
    Ok((nx, ny, theta_eff, delta_eff))
}

// - c54 csr ray-segment table, attenuation, and volume renormalization               - //

/// Logic predicate for a valid CSR MOC ray-to-segment table (`C54`).
#[logic(open)]
pub fn moc_segment_table_valid(
    n_fsr: Int,
    ray_offsets: Seq<u32>,
    seg_fsr_ids: Seq<u32>,
) -> bool {
    pearlite! {
        n_fsr > 0
            && ray_offsets.len() >= 1
            && ray_offsets[0]@ == 0
            && ray_offsets[ray_offsets.len() - 1]@ == seg_fsr_ids.len()
            && (forall<r: Int> 0 <= r && r + 1 < ray_offsets.len() ==>
                ray_offsets[r]@ <= ray_offsets[r + 1]@)
            && (forall<k: Int> 0 <= k && k < seg_fsr_ids.len() ==>
                seg_fsr_ids[k]@ < n_fsr)
    }
}

/// Validates a CSR MOC ray-to-segment table (`C54`): non-empty `ray_offsets` starting at `0`,
/// ending at `seg_fsr_ids.len()`, monotonically non-decreasing, and every `fsr_id < n_fsr`.
#[requires(n_fsr@ <= u32::MAX@)]
#[ensures(result == moc_segment_table_valid(n_fsr@, ray_offsets@, seg_fsr_ids@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_moc_segment_table(
    n_fsr: usize,
    ray_offsets: &[u32],
    seg_fsr_ids: &[u32],
) -> bool {
    if n_fsr == 0 || ray_offsets.is_empty() {
        return false;
    }
    if (ray_offsets[0] as usize) != 0 {
        return false;
    }
    let last_idx = ray_offsets.len() - 1;
    if (ray_offsets[last_idx] as usize) != seg_fsr_ids.len() {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= last_idx@)]
    #[invariant(forall<j: Int> 0 <= j && j < r@ ==> ray_offsets@[j]@ <= ray_offsets@[j + 1]@)]
    #[variant(last_idx@ - r@)]
    while r < last_idx {
        if ray_offsets[r] > ray_offsets[r + 1] {
            return false;
        }
        r += 1;
    }
    let mut k: usize = 0;
    let n_seg = seg_fsr_ids.len();
    #[invariant(k@ <= n_seg@)]
    #[invariant(forall<j: Int> 0 <= j && j < k@ ==> seg_fsr_ids@[j]@ < n_fsr@)]
    #[variant(n_seg@ - k@)]
    while k < n_seg {
        if (seg_fsr_ids[k] as usize) >= n_fsr {
            return false;
        }
        k += 1;
    }
    true
}

/// Evaluates the cancellation-free MOC attenuation factor `1 - exp(-tau)` via `-(-tau).exp_m1()`,
/// guaranteed finite and inside `[0.0, 1.0]` for all finite `tau >= 0.0` (`C54`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `tau` is non-finite or negative.
#[cfg(not(creusot))]
#[inline]
pub fn moc_attenuation_factor(tau: f64) -> Result<f64, SolverErr> {
    if !tau.is_finite() || tau < 0.0 {
        return Err(SolverErr::InvalidInput(
            "MOC optical thickness tau must be finite and >= 0".to_string(),
        ));
    }
    let atten = -(-tau).exp_m1();
    Ok(atten.clamp(0.0, 1.0))
}

/// Computes the strictly positive finite MOC FSR volume renormalization scale `v_geom / v_track`
/// (`C54`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if either volume is non-finite or `<= 0`, or
/// [`SolverErr::NonConverged`] if the ratio overflows or underflows to `0.0`.
#[cfg(not(creusot))]
#[inline]
pub fn moc_volume_scale_factor(v_geom: f64, v_track: f64) -> Result<f64, SolverErr> {
    if !v_geom.is_finite() || v_geom <= 0.0 || !v_track.is_finite() || v_track <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "MOC volumes must be finite and > 0".to_string(),
        ));
    }
    let scale = v_geom / v_track;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SolverErr::NonConverged(
            "MOC volume scale factor non-finite or <= 0".to_string(),
        ));
    }
    Ok(scale)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn moc_angles_tracks_and_cyclic_spacing() {
        assert_eq!(moc_azimuthal_count(0), None);
        assert_eq!(moc_azimuthal_count(16), Some(32));
        assert_eq!(moc_azimuthal_count(MOC_MAX_N_HALF + 1), None);

        for i in 0..32 {
            let p = moc_angle_index_partner(i, 32).unwrap();
            assert_ne!(p, i);
            assert_eq!(moc_angle_index_partner(p, 32), Some(i));
        }
        assert_eq!(moc_angle_index_partner(0, 3), None);
        assert_eq!(moc_angle_index_partner(4, 4), None);

        assert_eq!(moc_track_count_for_pitch(0, 10), None);
        assert_eq!(moc_track_count_for_pitch(100, 0), None);
        assert_eq!(moc_track_count_for_pitch(100, 25), Some(4));
        assert_eq!(moc_track_count_for_pitch(101, 25), Some(5));

        let (nx, ny, theta_eff, delta_eff) =
            adjust_cyclic_ray_spacing(1.26, 1.26, core::f64::consts::FRAC_PI_4, 0.05)
                .unwrap();
        assert!(nx >= 1 && ny >= 1);
        assert!(theta_eff > 0.0 && theta_eff < core::f64::consts::FRAC_PI_2);
        assert!(delta_eff > 0.0 && delta_eff <= 0.05 * (1.0 + 1.0e-12));
    }

    #[test]
    fn moc_segment_table_attenuation_and_volume() {
        assert!(validate_moc_segment_table(3, &[0, 2, 4], &[0, 1, 2, 0]));
        assert!(!validate_moc_segment_table(0, &[0], &[]));
        assert!(!validate_moc_segment_table(3, &[1, 2], &[0, 1]));
        assert!(!validate_moc_segment_table(3, &[0, 3, 2], &[0, 1]));
        assert!(!validate_moc_segment_table(3, &[0, 2], &[0, 3]));

        assert!(moc_attenuation_factor(0.0).unwrap().abs() < 1e-15);
        assert!((moc_attenuation_factor(1.0e-12).unwrap() - 1.0e-12).abs() < 1e-23);
        assert!((moc_attenuation_factor(100.0).unwrap() - 1.0).abs() < 1e-15);
        assert!(moc_attenuation_factor(-1.0e-6).is_err());

        let s = moc_volume_scale_factor(1.25, 1.0).unwrap();
        assert!((s - 1.25).abs() < 1e-15);
        assert!(moc_volume_scale_factor(0.0, 1.0).is_err());
        assert!(moc_volume_scale_factor(1.0, -1.0).is_err());
    }

    #[test]
    fn moc_exp_lut_accuracy_monotonicity_and_bounds() {
        let lut = global_moc_exp_lut();
        assert_eq!(
            lut.table_bytes(),
            MOC_EXP_LUT_BINS * core::mem::size_of::<f64>()
        );
        assert_eq!(lut.table_bytes(), 19_200);

        assert!(moc_attenuation_lut(-1.0e-9).is_err());
        assert!(moc_attenuation_lut(f64::NAN).is_err());
        assert!(moc_attenuation_lut(f64::INFINITY).is_err());
        assert!((lut.eval_nonneg(0.0) - 0.0).abs() <= f64::EPSILON);
        assert!((lut.eval_nonneg(MOC_EXP_LUT_TAU_MAX) - 1.0).abs() <= f64::EPSILON);

        let n_pts: usize = 100_000;
        let mut pts = Vec::with_capacity(n_pts);
        pts.push(0.0_f64);
        // 50,000 log-spaced samples across [1e-15, 100.0].
        let log_lo = 1.0e-15_f64.ln();
        let log_hi = 100.0_f64.ln();
        for i in 0..50_000_usize {
            let t = f64::from(u32::try_from(i).unwrap()) / 49_999.0;
            pts.push((log_lo + t * (log_hi - log_lo)).exp());
        }
        // Remaining linear-spaced samples spanning [0.0, 40.0] (dense across bin edges).
        let rem = n_pts - pts.len();
        let rem_denom = f64::from(u32::try_from(rem - 1).unwrap());
        for i in 0..rem {
            let t = f64::from(u32::try_from(i).unwrap()) / rem_denom;
            pts.push(t * 40.0);
        }
        pts.sort_by(f64::total_cmp);
        assert_eq!(pts.len(), n_pts);

        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut prev = 0.0_f64;
        for &tau in &pts {
            let approx = lut.eval_nonneg(tau);
            let exact = moc_attenuation_factor(tau).unwrap();
            assert!((0.0..=1.0).contains(&approx), "out of bounds at tau={tau}");
            assert!(
                approx + 1.0e-15 >= prev,
                "non-monotone at tau={tau}: {approx} < {prev}"
            );
            prev = approx;
            let abs_err = (approx - exact).abs();
            max_abs = max_abs.max(abs_err);
            if exact > 0.0 {
                max_rel = max_rel.max(abs_err / exact);
            }
        }
        assert!(
            max_abs < 1.0e-13,
            "MocExpLut max absolute error {max_abs:.3e} >= 1e-13"
        );
        assert!(
            max_rel < 1.0e-13,
            "MocExpLut max relative error {max_rel:.3e} >= 1e-13"
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn check_moc_attenuation_and_volume() {
        // Kani/CBMC does not support foreign C `expm1`, so prove the domain guard
        // rejects all negative/non-finite optical thicknesses before calling `exp_m1`.
        let tau_bad: f64 = kani::any();
        kani::assume(!tau_bad.is_finite() || tau_bad < 0.0);
        assert!(moc_attenuation_factor(tau_bad).is_err());

        let vg: f64 = kani::any();
        let vt: f64 = kani::any();
        kani::assume(vg.is_finite() && (1.0e-6..=1.0e6).contains(&vg));
        kani::assume(vt.is_finite() && (1.0e-6..=1.0e6).contains(&vt));
        let Ok(scale) = moc_volume_scale_factor(vg, vt) else {
            kani::assert(false, "bounded positive volumes must return Ok");
            return;
        };
        assert!(scale.is_finite() && scale > 0.0);
    }

    #[kani::proof]
    fn check_moc_partner_involution() {
        let n_half: usize = kani::any();
        let i: usize = kani::any();
        kani::assume((1..=64).contains(&n_half));
        let n_azim = moc_azimuthal_count(n_half).expect("valid n_half");
        kani::assume(i < n_azim);
        let p = moc_angle_index_partner(i, n_azim).expect("valid index");
        assert!(p < n_azim && p != i);
        assert!(moc_angle_index_partner(p, n_azim) == Some(i));
    }
}
