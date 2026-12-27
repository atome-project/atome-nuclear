// SPDX-License-Identifier: MIT

//! Creusot-verified assembly discontinuity factor (ADF) and critical-boron bisection
//! contracts (`C51` & `C52`).
//!
//! - `C51`: Validates ADF table dimensions `(n_faces, n_groups, data_len)` without overflow and
//!   bounds surface ADF ratios inside `[f_min / f_max, f_max / f_min]`.
//! - `C52`: Proves finite termination iteration bounds for critical-boron bisection and validates
//!   monotone sign-change brackets `[cb_lo, cb_hi] <= cb_max`.
//!
//! # Examples
//!
//! ```
//! use atome_nuclear_kernel::m20_contracts::{
//!     adf_surface_ratio_f64, boron_bisection_max_iters, validate_adf_table_dims,
//!     validate_boron_bracket_f64,
//! };
//!
//! assert!(validate_adf_table_dims(4, 2, 8));
//! let ratio = adf_surface_ratio_f64(1.2, 0.8, 0.5, 2.0)?;
//! assert!((ratio - 1.5).abs() < 1.0e-15);
//! assert_eq!(boron_bisection_max_iters(1024, 1), Some(10));
//! validate_boron_bracket_f64(0.0, 2000.0, 3000.0, 1.08, 0.92)?;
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

// - functions section                                                                - //

// - c51 adf table dimensions and surface ratio bounds                                - //

/// Logic predicate asserting `n_faces > 0`, `n_groups > 0`, and `data_len == n_faces * n_groups`.
#[logic(open)]
pub fn adf_table_dims_valid(n_faces: Int, n_groups: Int, data_len: Int) -> bool {
    pearlite! {
        n_faces > 0 && n_groups > 0 && data_len == n_faces * n_groups
    }
}

/// Validates ADF table dimensions without integer overflow (`C51`).
#[ensures(result == adf_table_dims_valid(n_faces@, n_groups@, data_len@))]
#[must_use]
pub fn validate_adf_table_dims(n_faces: usize, n_groups: usize, data_len: usize) -> bool {
    if n_faces == 0 || n_groups == 0 {
        return false;
    }
    match n_faces.checked_mul(n_groups) {
        Some(expected) => expected == data_len,
        None => false,
    }
}

/// Proves that surface ADF ratios stay strictly positive and bounded inside
/// `[f_min / f_max, f_max / f_min]` when `0 < f_min <= f_left, f_right <= f_max` (`C51`).
#[logic]
#[requires(Real::zero() < f_min && f_min <= f_max)]
#[requires(f_min <= f_left && f_left <= f_max)]
#[requires(f_min <= f_right && f_right <= f_max)]
#[ensures({
    let ratio = f_left / f_right;
    let lo = f_min / f_max;
    let hi = f_max / f_min;
    Real::zero() < lo && lo <= ratio && ratio <= hi
})]
pub fn adf_ratio_bounded_real(f_left: Real, f_right: Real, f_min: Real, f_max: Real) {}

/// Checks that an ADF value `f` is finite and lies inside `[f_min, f_max]` with `0 < f_min <= f_max`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite, non-positive, or out-of-bounds values.
#[cfg(not(creusot))]
#[inline]
pub fn validate_adf_bounds_f64(f: f64, f_min: f64, f_max: f64) -> Result<f64, SolverErr> {
    if !f_min.is_finite()
        || f_min <= 0.0
        || !f_max.is_finite()
        || f_max < f_min
        || !f.is_finite()
        || !(f_min..=f_max).contains(&f)
    {
        return Err(SolverErr::InvalidInput(
            "ADF value or bounds outside 0 < f_min <= f <= f_max".to_string(),
        ));
    }
    Ok(f)
}

/// Computes the bounded surface ADF ratio `f_left / f_right` guaranteed inside
/// `[f_min / f_max, f_max / f_min]` (`C51`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if either factor or bound violates `0 < f_min <= f <= f_max`,
/// or [`SolverErr::NonConverged`] if the ratio overflows IEEE-754 `f64`.
#[cfg(not(creusot))]
#[inline]
pub fn adf_surface_ratio_f64(
    f_left: f64,
    f_right: f64,
    f_min: f64,
    f_max: f64,
) -> Result<f64, SolverErr> {
    let fl = validate_adf_bounds_f64(f_left, f_min, f_max)?;
    let fr = validate_adf_bounds_f64(f_right, f_min, f_max)?;
    let ratio = fl / fr;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(SolverErr::NonConverged(
            "ADF surface ratio overflowed or became non-positive".to_string(),
        ));
    }
    Ok(ratio)
}

// - c52 critical boron bisection termination and bracket validation                  - //

/// Exact integer power of two `2^n` for `n >= 0` in ghost `Int` arithmetic.
#[logic(open)]
#[variant(n)]
pub fn pow2(n: Int) -> Int {
    pearlite! {
        if n <= 0 { 1 } else { 2 * pow2(n - 1) }
    }
}

/// Proves `pow2(n) >= 1` for all `n >= 0`.
#[logic]
#[ensures(pow2(n) >= 1)]
#[variant(n)]
pub fn pow2_pos(n: Int) {
    if n > 0 {
        pow2_pos(n - 1);
    }
}

/// Computes the smallest iteration count `k <= 64` such that `width_scaled <= tol_scaled * 2^k`
/// (`C52`), guaranteeing finite termination of bisection on `[0, width_scaled]` to tolerance
/// `tol_scaled`. Returns `None` iff `tol_scaled == 0`.
#[ensures(match result {
    Some(iters) => tol_scaled@ > 0
        && iters@ <= 64
        && width_scaled@ <= tol_scaled@ * pow2(iters@)
        && (iters@ == 0 || width_scaled@ > tol_scaled@ * pow2(iters@ - 1)),
    None => tol_scaled@ == 0,
})]
#[must_use]
pub fn boron_bisection_max_iters(width_scaled: u64, tol_scaled: u64) -> Option<usize> {
    if tol_scaled == 0 {
        return None;
    }
    if width_scaled <= tol_scaled {
        return Some(0);
    }
    let mut cap: u64 = tol_scaled;
    let mut iters: usize = 0;
    #[invariant(iters@ <= 64)]
    #[invariant(cap@ == tol_scaled@ * pow2(iters@))]
    #[invariant(cap@ < width_scaled@)]
    #[invariant(iters@ < 64)]
    #[variant(64 - iters@)]
    while cap < width_scaled {
        if cap > width_scaled / 2 {
            // Next doubling strictly exceeds width_scaled (and may exceed u64::MAX).
            return Some(iters + 1);
        }
        cap *= 2;
        iters += 1;
        if cap >= width_scaled {
            return Some(iters);
        }
    }
    Some(iters)
}

/// Validates a critical-boron bisection bracket `[cb_lo, cb_hi] <= cb_max` with reactivity
/// endpoints `(k_lo, k_hi)` (`C52`):
/// - finite inputs with `0 <= cb_lo < cb_hi <= cb_max`;
/// - monotonicity `k_lo >= k_hi` (boron addition lowers `k_eff`);
/// - valid sign change around criticality (`k_lo >= 1.0 && k_hi <= 1.0`, implying
///   `(k_lo - 1.0) * (k_hi - 1.0) <= 0.0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if any bracket precondition fails.
#[cfg(not(creusot))]
pub fn validate_boron_bracket_f64(
    cb_lo: f64,
    cb_hi: f64,
    cb_max: f64,
    k_lo: f64,
    k_hi: f64,
) -> Result<(), SolverErr> {
    if !cb_lo.is_finite()
        || !cb_hi.is_finite()
        || !cb_max.is_finite()
        || !k_lo.is_finite()
        || !k_hi.is_finite()
    {
        return Err(SolverErr::InvalidInput(
            "boron bracket inputs must be finite".to_string(),
        ));
    }
    if cb_lo < 0.0 || cb_lo >= cb_hi || cb_hi > cb_max {
        return Err(SolverErr::InvalidInput(
            "boron bracket must satisfy 0 <= cb_lo < cb_hi <= cb_max".to_string(),
        ));
    }
    if k_lo < k_hi {
        return Err(SolverErr::InvalidInput(
            "boron bracket violates monotonicity k_lo >= k_hi".to_string(),
        ));
    }
    if k_lo < 1.0 || k_hi > 1.0 {
        return Err(SolverErr::InvalidInput(
            "boron bracket does not straddle criticality k = 1".to_string(),
        ));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn adf_dims_and_ratio_bounds() {
        assert!(validate_adf_table_dims(4, 2, 8));
        assert!(!validate_adf_table_dims(0, 2, 0));
        assert!(!validate_adf_table_dims(4, 2, 7));
        assert!(!validate_adf_table_dims(usize::MAX, 2, 0));

        assert!((validate_adf_bounds_f64(1.05, 0.5, 2.0).unwrap() - 1.05).abs() < 1e-15);
        assert!(validate_adf_bounds_f64(0.4, 0.5, 2.0).is_err());
        assert!(validate_adf_bounds_f64(1.0, 0.0, 2.0).is_err());
        let ratio = adf_surface_ratio_f64(1.2, 0.8, 0.5, 2.0).unwrap();
        assert!((ratio - 1.5).abs() < 1e-15);
        assert!((0.25..=4.0).contains(&ratio));
    }

    #[test]
    fn boron_bisection_iters_and_bracket() {
        assert_eq!(boron_bisection_max_iters(100, 0), None);
        assert_eq!(boron_bisection_max_iters(100, 100), Some(0));
        assert_eq!(boron_bisection_max_iters(100, 101), Some(0));
        assert_eq!(boron_bisection_max_iters(1024, 1), Some(10));
        assert_eq!(boron_bisection_max_iters(1025, 1), Some(11));
        assert_eq!(boron_bisection_max_iters(u64::MAX, 1), Some(64));

        assert!(validate_boron_bracket_f64(0.0, 2000.0, 3000.0, 1.08, 0.92).is_ok());
        assert!(validate_boron_bracket_f64(500.0, 500.0, 3000.0, 1.0, 1.0).is_err());
        assert!(validate_boron_bracket_f64(0.0, 2000.0, 3000.0, 0.95, 1.05).is_err());
        assert!(validate_boron_bracket_f64(0.0, 2000.0, 3000.0, 1.10, 1.02).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn check_adf_surface_ratio_f64() {
        let f_min: f64 = kani::any();
        let f_max: f64 = kani::any();
        let fl: f64 = kani::any();
        let fr: f64 = kani::any();
        // Reject out-of-domain bounds and values.
        if !f_min.is_finite() || f_min <= 0.0 || !f_max.is_finite() || f_max < f_min {
            assert!(adf_surface_ratio_f64(fl, fr, f_min, f_max).is_err());
            return;
        }
        // Check symbolic in-domain ratio with fixed powers-of-two bounds to avoid
        // triple symbolic f64 division blow-up in CBMC.
        let fl_in: f64 = kani::any();
        let fr_in: f64 = kani::any();
        kani::assume(fl_in.is_finite() && (0.5..=2.0).contains(&fl_in));
        kani::assume(fr_in.is_finite() && (0.5..=2.0).contains(&fr_in));
        let Ok(ratio) = adf_surface_ratio_f64(fl_in, fr_in, 0.5, 2.0) else {
            kani::assert(false, "valid ADF inputs must return Ok");
            return;
        };
        assert!(ratio.is_finite() && (0.25..=4.0).contains(&ratio));
    }

    #[kani::proof]
    fn check_boron_bracket_f64() {
        let cb_lo: f64 = kani::any();
        let cb_hi: f64 = kani::any();
        let cb_max: f64 = kani::any();
        let k_lo: f64 = kani::any();
        let k_hi: f64 = kani::any();
        match validate_boron_bracket_f64(cb_lo, cb_hi, cb_max, k_lo, k_hi) {
            Ok(()) => {
                kani::cover!(true, "valid boron bracket reachable");
                assert!(cb_lo >= 0.0 && cb_lo < cb_hi && cb_hi <= cb_max);
                assert!(k_lo >= 1.0 && k_hi <= 1.0 && k_lo >= k_hi);
            }
            Err(_) => {
                kani::cover!(true, "invalid boron bracket rejected");
            }
        }
    }
}
