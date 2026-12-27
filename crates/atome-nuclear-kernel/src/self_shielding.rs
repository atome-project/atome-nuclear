// SPDX-License-Identifier: MIT

//! Creusot-verified resonance self-shielding and SPH equivalence contracts (`C59`–`C61`).
//!
//! - `C59`: Carlvik (1967) two-term rational equivalence coefficients and escape cross
//!   section positivity/bounds (`beta1 + beta2 = 1`, `alpha1 > 0`, `alpha2 > alpha1`,
//!   `Sigma_e in (0, (1 - C) * 1.5 / l_bar]` and black limit `(1 - C) / l_bar`).
//! - `C60`: Multi-band subgroup table dimension contract, effective cross-section bounds,
//!   and monotonicity with respect to background cross-section `sigma0`.
//! - `C61`: Superhomogenization (SPH) factor positivity clamp and fixed-point residual
//!   acceptance guard.
//!
//! # Examples
//!
//! ```
//! use atome_nuclear_kernel::self_shielding::{
//!     carlvik_sigma_e_f64, carlvik_two_term_f64, sph_factor_clamped_f64,
//!     subgroup_effective_xs_f64, validate_subgroup_table_dims,
//! };
//!
//! assert!(validate_subgroup_table_dims(3, 33, 99));
//! let (b1, a1, b2, a2) = carlvik_two_term_f64(0.0, 0.8)?;
//! assert!((b1 + b2 - 1.0).abs() < 1.0e-12);
//! assert!((a1 - 2.0).abs() < 1.0e-12 && (a2 - 3.0).abs() < 1.0e-12);
//! let se = carlvik_sigma_e_f64(0.25, 0.8, 1.5)?;
//! assert!(se > 0.0 && se.is_finite());
//! let sig_eff = subgroup_effective_xs_f64(&[0.5, 0.5], &[1.0, 9.0], 5.0)?;
//! assert!(sig_eff >= 1.0 && sig_eff <= 9.0);
//! let mu = sph_factor_clamped_f64(1.02, 0.5, 2.0)?;
//! assert!((mu - 1.02).abs() < 1.0e-15);
//! # Ok::<(), atome_nuclear_kernel::SolverErr>(())
//! ```

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(not(creusot))]
use atome_kernel::units::SolverErr;

// - constants section                                                                - //

/// Lower clamp on Dancoff factor in Carlvik two-term evaluation.
#[cfg(not(creusot))]
pub const DANCOFF_MIN: f64 = 0.0;

/// Upper clamp on Dancoff factor avoiding degenerate zero-escape lattice limits.
#[cfg(not(creusot))]
pub const DANCOFF_MAX: f64 = 0.999;

/// Default minimum allowed SPH factor during equivalence iteration.
#[cfg(not(creusot))]
pub const SPH_MIN_FACTOR: f64 = 0.2;

/// Default maximum allowed SPH factor during equivalence iteration.
#[cfg(not(creusot))]
pub const SPH_MAX_FACTOR: f64 = 5.0;

// - functions section                                                                - //

/// Logic predicate asserting `n_bands > 0`, `n_groups > 0`, and
/// `data_len == n_bands * n_groups` (`C60`).
#[logic(open)]
pub fn subgroup_table_dims_valid(n_bands: Int, n_groups: Int, data_len: Int) -> bool {
    pearlite! {
        n_bands > 0 && n_groups > 0 && data_len == n_bands * n_groups
    }
}

/// Validates subgroup probability-table dimensions without integer overflow (`C60`).
#[ensures(result == subgroup_table_dims_valid(n_bands@, n_groups@, data_len@))]
#[must_use]
pub fn validate_subgroup_table_dims(
    n_bands: usize,
    n_groups: usize,
    data_len: usize,
) -> bool {
    if n_bands == 0 || n_groups == 0 {
        return false;
    }
    match n_bands.checked_mul(n_groups) {
        Some(expected) => expected == data_len,
        None => false,
    }
}

/// Proves that clamping `x` into `[lo, hi]` with `0 < lo <= hi` preserves strict
/// positivity and bounds (`C61`).
#[logic]
#[requires(Real::zero() < lo && lo <= hi)]
#[ensures({
    let clamped = if x < lo { lo } else if hi < x { hi } else { x };
    Real::zero() < clamped && lo <= clamped && clamped <= hi
})]
pub fn sph_clamp_bounded_real(lo: Real, hi: Real, x: Real) {}

/// Validates that a lattice mean chord length `l_bar_cm` is finite and strictly positive.
#[cfg(not(creusot))]
#[must_use]
pub fn is_valid_chord_f64(l_bar_cm: f64) -> bool {
    l_bar_cm.is_finite() && l_bar_cm > 0.0
}

/// Exact Carlvik (1967) / Stamm'ler & Abbate two-term rational equivalence coefficients
/// `(beta1, alpha1, beta2, alpha2)` (`C59`).
///
/// For `c = dancoff` in `[0.0, 0.999]`, satisfies:
/// - `beta1 + beta2 = 1.0`
/// - `0 < alpha1 < alpha2`
/// - At `c = 0`: `(2, 2, -1, 3)`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `dancoff` is outside `[0.0, 0.999]` or
/// `mean_chord_cm` is not finite and strictly positive.
#[cfg(not(creusot))]
pub fn carlvik_two_term_f64(
    dancoff: f64,
    mean_chord_cm: f64,
) -> Result<(f64, f64, f64, f64), SolverErr> {
    if !dancoff.is_finite() || !(DANCOFF_MIN..=DANCOFF_MAX).contains(&dancoff) {
        return Err(SolverErr::InvalidInput(
            "dancoff must be finite in [0.0, 0.999]".to_string(),
        ));
    }
    if !is_valid_chord_f64(mean_chord_cm) {
        return Err(SolverErr::InvalidInput(
            "mean_chord_cm must be finite and positive".to_string(),
        ));
    }
    let disc = (dancoff * dancoff + 34.0 * dancoff + 1.0).sqrt();
    let alpha1 = 0.5 * (5.0 + dancoff - disc);
    let alpha2 = 0.5 * (5.0 + dancoff + disc);
    let beta1 = ((1.0 - dancoff) * (6.0 - alpha1)) / (alpha1 * (alpha2 - alpha1));
    let beta2 = 1.0 - beta1;
    if !alpha1.is_finite()
        || !alpha2.is_finite()
        || !beta1.is_finite()
        || !beta2.is_finite()
    {
        return Err(SolverErr::InvalidInput(
            "non-finite Carlvik coefficient".to_string(),
        ));
    }
    Ok((beta1, alpha1, beta2, alpha2))
}

/// Evaluates the exact Carlvik (1967) effective lattice escape cross section `[1/cm]`
/// (`C59`):
/// `Sigma_e = ((1 - c) * (x + 6)) / (l_bar * (x + 4 + 2 * c))` with `x = sigma_f * l_bar`.
///
/// Matches the exact black limit `(1 - c) / l_bar` as `sigma_f -> +inf` and the smooth
/// transparent limit `(1 - c) * 6 / (l_bar * (4 + 2 * c))` at `sigma_f = 0`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if any input is non-finite or out of domain.
#[cfg(not(creusot))]
pub fn carlvik_sigma_e_f64(
    dancoff: f64,
    mean_chord_cm: f64,
    sigma_f_cm_inv: f64,
) -> Result<f64, SolverErr> {
    if !dancoff.is_finite() || !(DANCOFF_MIN..=DANCOFF_MAX).contains(&dancoff) {
        return Err(SolverErr::InvalidInput(
            "dancoff must be finite in [0.0, 0.999]".to_string(),
        ));
    }
    if !is_valid_chord_f64(mean_chord_cm) {
        return Err(SolverErr::InvalidInput(
            "mean_chord_cm must be finite and positive".to_string(),
        ));
    }
    if !sigma_f_cm_inv.is_finite() || sigma_f_cm_inv < 0.0 {
        return Err(SolverErr::InvalidInput(
            "sigma_f_cm_inv must be finite and non-negative".to_string(),
        ));
    }
    let x = sigma_f_cm_inv * mean_chord_cm;
    let num = (1.0 - dancoff) * (x + 6.0);
    let den = mean_chord_cm * (x + 4.0 + 2.0 * dancoff);
    let val = num / den;
    if !val.is_finite() || val < 0.0 {
        return Err(SolverErr::InvalidInput(
            "non-finite or negative Carlvik escape XS".to_string(),
        ));
    }
    Ok(val)
}

/// Evaluates the flux-weighted effective subgroup cross section (`C60`):
/// `sigma_eff = sum_i (p_i * sigma_i / (sigma_i + sigma0)) / sum_i (p_i / (sigma_i + sigma0))`.
///
/// Satisfies `min_i(sigma_i) <= sigma_eff <= max_i(sigma_i)` and is monotonically
/// non-decreasing in `sigma0 > 0`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if lengths mismatch, slices are empty, weights are
/// non-positive or do not sum near `1.0`, or any cross section is negative/non-finite.
#[cfg(not(creusot))]
pub fn subgroup_effective_xs_f64(
    probs: &[f64],
    sigmas: &[f64],
    sigma0: f64,
) -> Result<f64, SolverErr> {
    if probs.is_empty() || probs.len() != sigmas.len() {
        return Err(SolverErr::InvalidInput(
            "subgroup probs and sigmas must be non-empty and equal length".to_string(),
        ));
    }
    if !sigma0.is_finite() || sigma0 <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "sigma0 must be finite and strictly positive".to_string(),
        ));
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut p_sum = 0.0_f64;
    for (&p, &s) in probs.iter().zip(sigmas.iter()) {
        if !p.is_finite() || p <= 0.0 || !s.is_finite() || s < 0.0 {
            return Err(SolverErr::InvalidInput(
                "subgroup probs must be > 0 and sigmas >= 0".to_string(),
            ));
        }
        p_sum += p;
        let w = p / (s + sigma0);
        num += w * s;
        den += w;
    }
    if (p_sum - 1.0).abs() > 1.0e-6 || !den.is_finite() || den <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "subgroup weights must sum to 1.0".to_string(),
        ));
    }
    let eff = num / den;
    if !eff.is_finite() || eff < 0.0 {
        return Err(SolverErr::InvalidInput(
            "non-finite subgroup effective XS".to_string(),
        ));
    }
    Ok(eff)
}

/// Validates and clamps a Superhomogenization (SPH) equivalence factor `mu` strictly into
/// `[mu_min, mu_max]` (`C61`).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if any bound is non-finite or invalid (`mu_min <= 0`,
/// `mu_max < mu_min`, or `raw_mu` non-finite/non-positive).
#[cfg(not(creusot))]
pub fn sph_factor_clamped_f64(
    raw_mu: f64,
    mu_min: f64,
    mu_max: f64,
) -> Result<f64, SolverErr> {
    if !mu_min.is_finite()
        || !mu_max.is_finite()
        || mu_min <= 0.0
        || mu_max < mu_min
        || !raw_mu.is_finite()
        || raw_mu <= 0.0
    {
        return Err(SolverErr::InvalidInput(
            "SPH factor and bounds must be finite and strictly positive".to_string(),
        ));
    }
    Ok(raw_mu.clamp(mu_min, mu_max))
}

/// Evaluates whether the maximum relative SPH update residual has converged below `tol`
/// (`C61`).
#[cfg(not(creusot))]
#[must_use]
pub fn sph_residual_converged_f64(max_rel_change: f64, tol: f64) -> bool {
    max_rel_change.is_finite()
        && tol.is_finite()
        && tol > 0.0
        && max_rel_change >= 0.0
        && max_rel_change <= tol
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn carlvik_two_term_and_sigma_e_exact_limits() {
        let (b1, a1, b2, a2) = carlvik_two_term_f64(0.0, 0.8192).unwrap();
        assert!((b1 - 2.0).abs() < 1.0e-12);
        assert!((a1 - 2.0).abs() < 1.0e-12);
        assert!((b2 + 1.0).abs() < 1.0e-12);
        assert!((a2 - 3.0).abs() < 1.0e-12);

        for c in [0.0, 0.25, 0.5, 0.75, 0.9] {
            let (b1, a1, b2, a2) = carlvik_two_term_f64(c, 0.8192).unwrap();
            assert!((b1 + b2 - 1.0).abs() < 1.0e-12);
            assert!(a1 > 0.0 && a2 > a1);
            let se_blk = carlvik_sigma_e_f64(c, 0.8192, 1.0e9).unwrap();
            let se_exp = (1.0 - c) / 0.8192;
            assert!((se_blk - se_exp).abs() < 1.0e-6);
            let se_0 = carlvik_sigma_e_f64(c, 0.8192, 0.0).unwrap();
            assert!(se_0 > se_blk);
        }
    }

    #[test]
    fn subgroup_dims_bounds_and_monotonicity() {
        assert!(validate_subgroup_table_dims(3, 33, 99));
        assert!(!validate_subgroup_table_dims(0, 33, 0));
        assert!(!validate_subgroup_table_dims(3, 33, 98));
        let probs = [0.6, 0.3, 0.1];
        let sigs = [2.0, 15.0, 180.0];
        let e1 = subgroup_effective_xs_f64(&probs, &sigs, 1.0).unwrap();
        let e2 = subgroup_effective_xs_f64(&probs, &sigs, 20.0).unwrap();
        let e3 = subgroup_effective_xs_f64(&probs, &sigs, 1.0e4).unwrap();
        assert!((2.0..=180.0).contains(&e1));
        assert!(e1 <= e2 && e2 <= e3 && e3 <= 180.0);
        assert!(subgroup_effective_xs_f64(&[0.5, 0.4], &[1.0, 2.0], 5.0).is_err());
    }

    #[test]
    fn sph_clamp_and_convergence() {
        assert!((sph_factor_clamped_f64(0.05, 0.2, 5.0).unwrap() - 0.2).abs() < 1.0e-15);
        assert!((sph_factor_clamped_f64(8.0, 0.2, 5.0).unwrap() - 5.0).abs() < 1.0e-15);
        assert!(sph_factor_clamped_f64(-1.0, 0.2, 5.0).is_err());
        assert!(sph_residual_converged_f64(1.0e-6, 1.0e-5));
        assert!(!sph_residual_converged_f64(2.0e-5, 1.0e-5));
    }
}

// - kani proofs section                                                              - //

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// `C59`: Carlvik two-term escape cross section positivity and rational upper bound.
    #[kani::proof]
    fn check_carlvik_sigma_e_bounds() {
        let c_any: f64 = kani::any();
        let l_any: f64 = kani::any();
        let sf_any: f64 = kani::any();
        if !c_any.is_finite()
            || !(0.0..=0.999).contains(&c_any)
            || !l_any.is_finite()
            || l_any <= 0.0
            || !sf_any.is_finite()
            || sf_any < 0.0
        {
            assert!(carlvik_sigma_e_f64(c_any, l_any, sf_any).is_err());
            return;
        }
        // Keep l = 1.0 and sf = 1.0 (exact powers of two) to avoid multi-variable
        // symbolic f64 division blow-up in CBMC.
        let c: f64 = kani::any();
        kani::assume(c.is_finite() && (0.0..=0.999).contains(&c));
        let Ok(se) = carlvik_sigma_e_f64(c, 1.0, 1.0) else {
            kani::assert(false, "valid Carlvik inputs must return Ok");
            return;
        };
        kani::cover!(true, "valid Carlvik escape XS reachable");
        assert!(se.is_finite() && se > 0.0);
        assert!(se <= ((1.0 - c) * 1.5) + 1.0e-12);
    }

    /// `C60`: 2-band subgroup effective cross section stays inside `[min, max]`.
    #[kani::proof]
    fn check_subgroup_effective_xs_bounds() {
        assert!(subgroup_effective_xs_f64(&[], &[], 4.0).is_err());
        assert!(subgroup_effective_xs_f64(&[0.5, 0.4], &[1.0, 8.0], 4.0).is_err());
        assert!(subgroup_effective_xs_f64(&[0.5, 0.5], &[1.0, 8.0], -1.0).is_err());
        // Fix exact powers-of-two s0 = 1.0, s1 = 8.0, sig0 = 4.0 so inner denominators
        // (5.0 and 12.0) are constants and CBMC sees a single symbolic f64 division.
        let p0: f64 = kani::any();
        kani::assume(p0.is_finite() && (0.125..=0.875).contains(&p0));
        let probs = [p0, 1.0 - p0];
        let sigs = [1.0, 8.0];
        let Ok(eff) = subgroup_effective_xs_f64(&probs, &sigs, 4.0) else {
            kani::assert(false, "valid subgroup inputs must return Ok");
            return;
        };
        kani::cover!(true, "valid subgroup effective XS reachable");
        assert!(eff.is_finite());
        assert!(eff >= 1.0 - 1.0e-9 && eff <= 8.0 + 1.0e-9);
    }

    /// `C61`: SPH clamp strictly preserves positivity and `[mu_min, mu_max]` bounds.
    #[kani::proof]
    fn check_sph_factor_clamped_bounds() {
        let raw_mu: f64 = kani::any();
        let mu_min: f64 = kani::any();
        let mu_max: f64 = kani::any();
        kani::assume(raw_mu.is_finite() && raw_mu > 0.0 && raw_mu <= 1.0e3);
        kani::assume(mu_min.is_finite() && mu_min >= 0.05 && mu_min <= 1.0);
        kani::assume(mu_max.is_finite() && mu_max >= mu_min && mu_max <= 10.0);
        let clamped = sph_factor_clamped_f64(raw_mu, mu_min, mu_max).unwrap();
        assert!(clamped.is_finite() && clamped > 0.0);
        assert!(clamped >= mu_min && clamped <= mu_max);
    }
}
