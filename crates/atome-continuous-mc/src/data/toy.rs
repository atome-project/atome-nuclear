// SPDX-License-Identifier: MIT

//! # Toy — FICTITIOUS test data (NOT nuclear data)
//!
//! Constant-cross-section toy nuclides (absorber, scatterer, and fissile with
//! MT 18/102 + constant `nu`) for analytic verification tests and offline CLI
//! demos. Every value here is invented for verification purposes: a pure
//! absorber gives the closed-form leakage `exp(-Sigma_a * L)`, and the
//! fissile medium gives the closed-form one-group infinite-medium
//! `k_inf = nu * Sigma_f / Sigma_a`. Real continuous-energy data arrives
//! through the [`crate::data::bundle`] (HDF5) and [`crate::data::ace`] ingestion paths.

use crate::data::error::McDataError;
use crate::data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
use crate::data::xs::Material;

// - constants section                                                                - //

/// Toy absorber capture cross-section (barns), constant over the grid.
pub const TOY_ABSORBER_SIGMA_A: f64 = 0.5;

/// Toy absorber atom density (atoms/(barn·cm)).
///
/// With [`TOY_ABSORBER_SIGMA_A`] this gives `Sigma_a` = 0.025 /cm.
pub const TOY_ABSORBER_DENSITY: f64 = 0.05;

/// Toy slab thickness (cm): analytic leakage = exp(-0.025 * 100).
pub const TOY_SLAB_THICKNESS: f64 = 100.0;

/// Mono-energetic toy source energy (eV), inside the toy grid.
pub const TOY_SOURCE_ENERGY: f64 = 1.0e6;

/// Toy scatterer elastic cross-section (barns), constant over the grid.
pub const TOY_SCATTERER_SIGMA_S: f64 = 1.0;

/// Toy scatterer atom density (atoms/(barn·cm)): `Sigma_s` = 0.1 /cm.
pub const TOY_SCATTERER_DENSITY: f64 = 0.1;

// - absorber and scatterer builders section                                          - //

/// Toy energy grid (eV): three points bracketing [`TOY_SOURCE_ENERGY`].
fn toy_grid() -> Vec<f64> {
    vec![1.0e5, 1.0e6, 1.0e7]
}

/// Builds the toy pure absorber: MT 1 = MT 102 = 0.5 barns, no
/// scattering, no fission.
///
/// # Errors
///
/// Returns [`McDataError::Schema`] if schema validation fails (it
/// cannot for these constants; the `Result` keeps the constructor
/// honest).
pub fn absorber_table() -> Result<TemperatureTable, McDataError> {
    let values = vec![TOY_ABSORBER_SIGMA_A; 3];
    TemperatureTable::new(
        DOPPLER_MIN_K,
        toy_grid(),
        vec![
            ReactionChannel {
                mt: 1,
                values: values.clone(),
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values,
                secondary: None,
            },
        ],
        vec![],
    )
}

/// Builds the toy pure scatterer: MT 1 = MT 2 = 1.0 barn, no
/// absorption (infinite-mass elastic scattering in the MVP transport).
///
/// # Errors
///
/// Returns [`McDataError::Schema`] if schema validation fails.
pub fn scatterer_table() -> Result<TemperatureTable, McDataError> {
    let values = vec![TOY_SCATTERER_SIGMA_S; 3];
    TemperatureTable::new(
        DOPPLER_MIN_K,
        toy_grid(),
        vec![
            ReactionChannel {
                mt: 1,
                values: values.clone(),
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values,
                secondary: None,
            },
        ],
        vec![],
    )
}

/// Builds the toy slab material: one nuclide (table index 0) at
/// [`TOY_ABSORBER_DENSITY`].
#[must_use]
pub fn slab_material() -> Material {
    Material {
        id: 0,
        nuclides: vec![(0, TOY_ABSORBER_DENSITY)],
    }
}

/// Builds the toy scatterer material: one nuclide (table index 0) at
/// [`TOY_SCATTERER_DENSITY`].
#[must_use]
pub fn scatterer_material() -> Material {
    Material {
        id: 0,
        nuclides: vec![(0, TOY_SCATTERER_DENSITY)],
    }
}

// - fissile toy constants and builders section                                       - //

/// Toy fissile total cross-section (barns), constant over the grid.
pub const TOY_FISSILE_SIGMA_T: f64 = 1.0;

/// Toy fissile elastic scatter cross-section (barns).
pub const TOY_FISSILE_SIGMA_S: f64 = 0.6;

/// Toy fissile fission cross-section (barns, MT 18).
pub const TOY_FISSILE_SIGMA_F: f64 = 0.3;

/// Toy fissile radiative capture cross-section (barns, MT 102).
pub const TOY_FISSILE_SIGMA_C: f64 = 0.1;

/// Toy fissile atom density (atoms/(barn·cm)).
///
/// Gives `Sigma_t` = 0.02 /cm, `Sigma_f` = 0.006 /cm,
/// `Sigma_a` = 0.008 /cm, `Sigma_s` = 0.012 /cm.
pub const TOY_FISSILE_DENSITY: f64 = 0.02;

/// Toy constant fission neutron yield (ν) for the one-group
/// infinite-medium eigenvalue MVP.
pub const TOY_FISSILE_NU: f64 = 2.5;

/// Analytic infinite-medium one-group multiplication factor of the
/// toy fissile medium: `k_inf = ν * Sigma_f / Sigma_a`
/// = 2.5 * 0.006 / 0.008 = 1.875.
pub const TOY_K_INF: f64 = 1.875;

/// Builds the toy fissile nuclide: MT 1 = 1.0 (total), MT 2 = 0.6
/// (elastic), MT 18 = 0.3 (fission), MT 102 = 0.1 (capture), all
/// constant over the toy grid. Absorption (0.4) <= total (1.0), so
/// the schema invariants hold.
///
/// # Errors
///
/// Returns [`McDataError::Schema`] if schema validation fails (it
/// cannot for these constants; the `Result` keeps the constructor
/// honest).
pub fn fissile_table() -> Result<TemperatureTable, McDataError> {
    let channel = |mt: u32, value: f64| ReactionChannel {
        mt,
        values: vec![value; 3],
        secondary: None,
    };
    TemperatureTable::new(
        DOPPLER_MIN_K,
        toy_grid(),
        vec![
            channel(1, TOY_FISSILE_SIGMA_T),
            channel(2, TOY_FISSILE_SIGMA_S),
            channel(18, TOY_FISSILE_SIGMA_F),
            channel(102, TOY_FISSILE_SIGMA_C),
        ],
        vec![],
    )
}

/// Builds the toy fissile material: one nuclide (table index 0) at
/// [`TOY_FISSILE_DENSITY`].
#[must_use]
pub fn fissile_material() -> Material {
    Material {
        id: 0,
        nuclides: vec![(0, TOY_FISSILE_DENSITY)],
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::data::xs::{TableLookup, XsLookup};

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn absorber_macro_xs_matches_analytic() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![absorber_table()?];
        let macro_xs = lookup.macro_xs(&slab_material(), &tables, TOY_SOURCE_ENERGY)?;
        assert!(approx(macro_xs.total, 0.025));
        assert!(approx(macro_xs.absorption, 0.025));
        Ok(())
    }

    #[test]
    fn scatterer_has_no_absorption() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![scatterer_table()?];
        let macro_xs =
            lookup.macro_xs(&scatterer_material(), &tables, TOY_SOURCE_ENERGY)?;
        assert!(approx(macro_xs.total, 0.1));
        assert!(approx(macro_xs.absorption, 0.0));
        Ok(())
    }

    #[test]
    fn analytic_leakage_reference_value() {
        // exp(-Sigma_a * L) = exp(-2.5) — the MVP slab test target.
        let leakage = (-0.025 * TOY_SLAB_THICKNESS).exp();
        assert!((leakage - 0.082_085).abs() < 1e-6);
    }

    #[test]
    fn fissile_macro_xs_and_k_inf_match_analytic() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![fissile_table()?];
        let macro_xs =
            lookup.macro_xs(&fissile_material(), &tables, TOY_SOURCE_ENERGY)?;
        assert!(approx(macro_xs.total, 0.02));
        assert!(approx(macro_xs.absorption, 0.008));
        assert!(approx(macro_xs.fission.unwrap_or(f64::NAN), 0.006));
        // k_inf = nu * Sigma_f / Sigma_a, with Sigma_a = Sigma_f + Sigma_c.
        let sigma_f = TOY_FISSILE_DENSITY * TOY_FISSILE_SIGMA_F;
        let sigma_a = TOY_FISSILE_DENSITY * (TOY_FISSILE_SIGMA_F + TOY_FISSILE_SIGMA_C);
        let k_inf = TOY_FISSILE_NU * sigma_f / sigma_a;
        assert!((k_inf - TOY_K_INF).abs() < 1e-12);
        Ok(())
    }
}
