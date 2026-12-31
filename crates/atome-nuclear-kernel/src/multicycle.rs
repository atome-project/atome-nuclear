// SPDX-License-Identifier: MIT

//! Creusot-verified multi-cycle fuel shuffle and isotope mass-balance contracts (`C55` & `C56`).
//!
//! - `C55`: Validates core shuffle maps ensuring every destination slot loads either fresh fuel
//!   ([`FRESH_FUEL_SLOT`]) or a unique prior assembly index `< n_assemblies` (zero duplicate source
//!   reads, zero out-of-bounds reads).
//! - `C56`: Validates isotope chain nucleon mass numbers (`1 <= A_i <= 300`) and checks nucleon
//!   conservation relative error `<= tol_rel` across non-negative finite density vectors.
//!
//! # Examples
//!
//! ```
//! use atome_nuclear_kernel::multicycle::{
//!     FRESH_FUEL_SLOT, check_isotope_mass_balance_f64, validate_isotope_chain_dims,
//!     validate_shuffle_map,
//! };
//!
//! assert!(validate_shuffle_map(3, &[1, FRESH_FUEL_SLOT, 0]));
//! assert!(validate_isotope_chain_dims(3, &[235, 140, 95]));
//! let err = check_isotope_mass_balance_f64(
//!     &[1.0e20, 0.0, 0.0],
//!     &[0.0, 1.0e20, 1.0e20],
//!     &[235, 140, 95],
//!     1.0e-12,
//! )?;
//! assert!(err < 1.0e-15);
//! # Ok::<(), atome_nuclear_kernel::SolverErr>(())
//! ```

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use atome_kernel::units::SolverErr;

// - constants section                                                                - //

/// Sentinel source slot indicating fresh fuel loaded into a destination core location (`C55`).
pub const FRESH_FUEL_SLOT: u32 = u32::MAX;

/// Maximum accepted nucleon mass number `A_i` for isotope chains (`C56`).
pub const MAX_MASS_NUMBER: u16 = 300;

// - functions section                                                                - //

// - c55 multi-cycle shuffle map validation                                           - //

/// Logic predicate asserting `source_slots` has length `n_assemblies`, every entry is either
/// [`FRESH_FUEL_SLOT`] or `< n_assemblies`, and non-fresh entries are pairwise distinct (`C55`).
#[logic(open)]
pub fn shuffle_map_valid(n_assemblies: Int, source_slots: Seq<u32>) -> bool {
    pearlite! {
        source_slots.len() == n_assemblies
            && (forall<d: Int> 0 <= d && d < n_assemblies ==>
                source_slots[d] == FRESH_FUEL_SLOT || source_slots[d]@ < n_assemblies)
            && (forall<i: Int, j: Int>
                0 <= i && i < j && j < n_assemblies && source_slots[i] != FRESH_FUEL_SLOT ==>
                    source_slots[i] != source_slots[j])
    }
}

/// Validates a multi-cycle fuel shuffle map without heap allocation (`C55`).
#[requires(n_assemblies@ < u32::MAX@)]
#[ensures(result == shuffle_map_valid(n_assemblies@, source_slots@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_shuffle_map(n_assemblies: usize, source_slots: &[u32]) -> bool {
    if source_slots.len() != n_assemblies {
        return false;
    }
    let mut dst: usize = 0;
    #[invariant(dst@ <= n_assemblies@)]
    #[invariant(forall<d: Int> 0 <= d && d < dst@ ==>
        source_slots@[d] == FRESH_FUEL_SLOT || source_slots@[d]@ < n_assemblies@)]
    #[invariant(forall<i: Int, j: Int>
        0 <= i && i < j && j < dst@ && source_slots@[i] != FRESH_FUEL_SLOT ==>
            source_slots@[i] != source_slots@[j])]
    #[variant(n_assemblies@ - dst@)]
    while dst < n_assemblies {
        let src = source_slots[dst];
        if src != FRESH_FUEL_SLOT {
            if (src as usize) >= n_assemblies {
                return false;
            }
            let mut prev: usize = 0;
            #[invariant(prev@ <= dst@)]
            #[invariant(forall<p: Int> 0 <= p && p < prev@ ==> source_slots@[p] != src)]
            #[variant(dst@ - prev@)]
            while prev < dst {
                if source_slots[prev] == src {
                    return false;
                }
                prev += 1;
            }
        }
        dst += 1;
    }
    true
}

// - c56 isotope chain mass numbers and nucleon conservation                          - //

/// Logic predicate asserting `n_nuclides > 0`, `mass_numbers.len() == n_nuclides`, and every
/// nucleon mass number lies in `[1, MAX_MASS_NUMBER]` (`C56`).
#[logic(open)]
pub fn isotope_chain_dims_valid(n_nuclides: Int, mass_numbers: Seq<u16>) -> bool {
    pearlite! {
        n_nuclides > 0
            && mass_numbers.len() == n_nuclides
            && forall<k: Int> 0 <= k && k < n_nuclides ==>
                0 < mass_numbers[k]@ && mass_numbers[k]@ <= MAX_MASS_NUMBER@
    }
}

/// Validates isotope chain dimensions and nucleon mass numbers `1 <= A_i <= 300` (`C56`).
#[ensures(result == isotope_chain_dims_valid(n_nuclides@, mass_numbers@))]
#[must_use]
pub fn validate_isotope_chain_dims(n_nuclides: usize, mass_numbers: &[u16]) -> bool {
    if n_nuclides == 0 || mass_numbers.len() != n_nuclides {
        return false;
    }
    let mut k: usize = 0;
    #[invariant(k@ <= n_nuclides@)]
    #[invariant(forall<j: Int> 0 <= j && j < k@ ==>
        0 < mass_numbers@[j]@ && mass_numbers@[j]@ <= MAX_MASS_NUMBER@)]
    #[variant(n_nuclides@ - k@)]
    while k < n_nuclides {
        if mass_numbers[k] == 0 || mass_numbers[k] > MAX_MASS_NUMBER {
            return false;
        }
        k += 1;
    }
    true
}

/// Checks nucleon mass conservation across a depletion/shuffle step (`C56`), returning the
/// relative conservation error `|M_after - M_before| / M_before` when `<= tol_rel`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on invalid chain dimensions, mismatched slice lengths,
/// negative/non-finite tolerance, or negative/non-finite nuclide densities. Returns
/// [`SolverErr::NonConverged`] if mass totals overflow or the relative error exceeds `tol_rel`.
#[cfg(not(creusot))]
pub fn check_isotope_mass_balance_f64(
    n_before: &[f64],
    n_after: &[f64],
    mass_numbers: &[u16],
    tol_rel: f64,
) -> Result<f64, SolverErr> {
    if !validate_isotope_chain_dims(n_before.len(), mass_numbers)
        || n_after.len() != n_before.len()
    {
        return Err(SolverErr::InvalidInput(
            "invalid isotope chain dimensions or mass numbers".to_string(),
        ));
    }
    if !tol_rel.is_finite() || tol_rel < 0.0 {
        return Err(SolverErr::InvalidInput(
            "relative mass-balance tolerance must be finite and >= 0".to_string(),
        ));
    }
    let mut m_before = 0.0_f64;
    let mut m_after = 0.0_f64;
    for i in 0..n_before.len() {
        let nb = n_before[i];
        let na = n_after[i];
        if !nb.is_finite() || nb < 0.0 || !na.is_finite() || na < 0.0 {
            return Err(SolverErr::InvalidInput(
                "nuclide densities must be finite and >= 0".to_string(),
            ));
        }
        let a_i = f64::from(mass_numbers[i]);
        m_before += a_i * nb;
        m_after += a_i * na;
    }
    if !m_before.is_finite() || !m_after.is_finite() {
        return Err(SolverErr::NonConverged(
            "nucleon mass sum overflowed IEEE-754 f64".to_string(),
        ));
    }
    let rel_err = if m_before > 0.0 {
        (m_after - m_before).abs() / m_before
    } else if m_after > 0.0 {
        return Err(SolverErr::NonConverged(
            "nucleon mass created from zero initial inventory".to_string(),
        ));
    } else {
        0.0
    };
    if !rel_err.is_finite() || rel_err > tol_rel {
        return Err(SolverErr::NonConverged(
            "nucleon mass conservation error exceeded tolerance".to_string(),
        ));
    }
    Ok(rel_err)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn shuffle_map_validation() {
        assert!(validate_shuffle_map(4, &[2, FRESH_FUEL_SLOT, 0, 1]));
        assert!(!validate_shuffle_map(4, &[2, 2, 0, 1]));
        assert!(!validate_shuffle_map(4, &[4, 0, 1, 2]));
        assert!(!validate_shuffle_map(3, &[0, 1]));
        assert!(validate_shuffle_map(0, &[]));
    }

    #[test]
    fn isotope_chain_and_mass_balance() {
        assert!(validate_isotope_chain_dims(2, &[235, 238]));
        assert!(!validate_isotope_chain_dims(0, &[]));
        assert!(!validate_isotope_chain_dims(2, &[0, 238]));
        assert!(!validate_isotope_chain_dims(2, &[235, 301]));

        let a = [235_u16, 140, 95];
        let before = [1.0e20, 0.0, 0.0];
        let after = [0.0, 1.0e20, 1.0e20];
        let err = check_isotope_mass_balance_f64(&before, &after, &a, 1.0e-12).unwrap();
        assert!(err < 1.0e-15);

        let bad_after = [0.0, 1.0e20, 1.05e20];
        assert!(check_isotope_mass_balance_f64(&before, &bad_after, &a, 1.0e-6).is_err());
        assert!(
            check_isotope_mass_balance_f64(&[-1.0, 0.0, 0.0], &after, &a, 1.0).is_err()
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn check_shuffle_map_distinctness() {
        let s0: u32 = kani::any();
        let s1: u32 = kani::any();
        let s2: u32 = kani::any();
        let slots = [s0, s1, s2];
        if validate_shuffle_map(3, &slots) {
            kani::cover!(true, "valid shuffle map reachable");
            for i in 0..3 {
                assert!(slots[i] == FRESH_FUEL_SLOT || slots[i] < 3);
                for j in (i + 1)..3 {
                    if slots[i] != FRESH_FUEL_SLOT {
                        assert!(slots[i] != slots[j]);
                    }
                }
            }
        } else {
            kani::cover!(true, "invalid shuffle map rejected");
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn check_isotope_mass_balance_f64_bounded() {
        let a0: u16 = kani::any();
        let a1: u16 = kani::any();
        let nb0: f64 = kani::any();
        let nb1: f64 = kani::any();
        let na0: f64 = kani::any();
        let na1: f64 = kani::any();
        let tol: f64 = kani::any();
        kani::assume(tol.is_finite() && (0.0..=1.0).contains(&tol));
        match check_isotope_mass_balance_f64(&[nb0, nb1], &[na0, na1], &[a0, a1], tol) {
            Ok(err) => {
                kani::cover!(true, "mass balance Ok reachable");
                assert!(a0 >= 1 && a0 <= MAX_MASS_NUMBER);
                assert!(a1 >= 1 && a1 <= MAX_MASS_NUMBER);
                assert!(err.is_finite() && err >= 0.0 && err <= tol);
            }
            Err(_) => {
                kani::cover!(true, "mass balance Err reachable");
            }
        }
    }
}
