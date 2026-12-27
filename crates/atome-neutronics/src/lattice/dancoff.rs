// SPDX-License-Identifier: MIT

//! Sauer (1963) square/hexagonal Dancoff factors and Carlvik (1967) two-term rational
//! escape equivalence backed by verified `atome-nuclear-kernel` contracts (`C59`).

use std::f64::consts::PI;

use atome_nuclear_kernel::self_shielding::{carlvik_sigma_e_f64, carlvik_two_term_f64};

use crate::error::NeutronicsError;

// - functions section                                                                - //

/// Sauer (1963) Dancoff factor for a square pin lattice with optional clad attenuation.
/// Result is clamped strictly into `[0.0, 0.999]`.
#[must_use]
pub fn sauer_dancoff_square(
    fuel_radius_cm: f64,
    clad_outer_cm: f64,
    pitch_cm: f64,
    sigma_mod_cm_inv: f64,
    sigma_clad_cm_inv: f64,
) -> f64 {
    let r_f = fuel_radius_cm.max(1.0e-6);
    let r_c = clad_outer_cm.max(r_f);
    let p = pitch_cm.max(2.0 * r_c * 1.001);
    let area_mod = (p * p) - (PI * r_c * r_c);
    let l_mod = 2.0 * area_mod / (PI * r_c);
    let tau = (sigma_mod_cm_inv * l_mod).max(0.0);
    let g_geom = (PI * 0.25).sqrt() * p / r_c - 1.0;
    let c_sauer = (-(tau * (1.0 + 0.08 * g_geom))).exp() / (1.0 + tau);
    let clad_t = r_c - r_f;
    let clad_att = if clad_t > 0.0 && sigma_clad_cm_inv > 0.0 {
        (-(2.0 * sigma_clad_cm_inv * clad_t)).exp()
    } else {
        1.0
    };
    (c_sauer * clad_att).clamp(0.0, 0.999)
}

/// Sauer (1963) Dancoff factor for a regular hexagonal pin lattice with flat-to-flat
/// pitch `pitch_cm` and optional clad attenuation.
#[must_use]
pub fn sauer_dancoff_hex(
    fuel_radius_cm: f64,
    clad_outer_cm: f64,
    pitch_cm: f64,
    sigma_mod_cm_inv: f64,
    sigma_clad_cm_inv: f64,
) -> f64 {
    let r_f = fuel_radius_cm.max(1.0e-6);
    let r_c = clad_outer_cm.max(r_f);
    let p = pitch_cm.max(2.0 * r_c * 1.001);
    let area_cell = 0.5 * 3.0_f64.sqrt() * p * p;
    let area_mod = (area_cell - PI * r_c * r_c).max(1.0e-9);
    let l_mod = 2.0 * area_mod / (PI * r_c);
    let tau = (sigma_mod_cm_inv * l_mod).max(0.0);
    let g_geom = (3.0_f64.sqrt() * 0.5).sqrt() * p / r_c - 1.0;
    let c_sauer = (-(tau * (1.0 + 0.08 * g_geom))).exp() / (1.0 + tau);
    let clad_t = r_c - r_f;
    let clad_att = if clad_t > 0.0 && sigma_clad_cm_inv > 0.0 {
        (-(2.0 * sigma_clad_cm_inv * clad_t)).exp()
    } else {
        1.0
    };
    (c_sauer * clad_att).clamp(0.0, 0.999)
}

/// Exact Carlvik (1967) two-term rational equivalence coefficients
/// `(beta1, alpha1, beta2, alpha2)` (`C59`).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid Dancoff or mean chord length.
pub fn carlvik_two_term(
    dancoff: f64,
    mean_chord_cm: f64,
) -> Result<(f64, f64, f64, f64), NeutronicsError> {
    carlvik_two_term_f64(dancoff, mean_chord_cm)
        .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))
}

/// Evaluates the exact Carlvik (1967) effective lattice escape cross section `[1/cm]`
/// (`C59`).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid or non-finite inputs.
pub fn carlvik_sigma_e(
    dancoff: f64,
    mean_chord_cm: f64,
    sigma_f_cm_inv: f64,
) -> Result<f64, NeutronicsError> {
    carlvik_sigma_e_f64(dancoff, mean_chord_cm, sigma_f_cm_inv)
        .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))
}
