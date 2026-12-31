// SPDX-License-Identifier: MIT

//! Real-gas helium HTGR thermal-hydraulics re-exports and TRISO safety-margin evaluators.

use atome_data::{Kelvin, Pascal};
pub use atome_th::{CoolantEos, HeliumEos};

use crate::error::{HtgrError, Result};
use crate::model::TRISO_MAX_TEMP_K;

// - structures section                                                               - //

/// Design safety limits for prismatic and block High-Temperature Gas-cooled Reactors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtgrSafetyLimits {
    /// Maximum allowed TRISO fuel kernel/`SiC` temperature `[K]` (`1873.15 K` / `1600 °C`).
    pub max_triso_fuel_temp_k: f64,
    /// Maximum allowed core-outlet helium temperature `[K]`.
    pub max_outlet_helium_temp_k: f64,
    /// Maximum allowed reactor pressure vessel temperature `[K]`.
    pub max_vessel_temp_k: f64,
}

impl HtgrSafetyLimits {
    // constructors
    /// Default nominal limits for prismatic HTGRs (`1873.15 K` / `1600 °C` TRISO limit,
    /// `1223.15 K` / `950 °C` outlet helium ceiling, `773.15 K` / `500 °C` steel vessel limit).
    #[must_use]
    pub const fn default_prismatic_htgr() -> Self {
        Self {
            max_triso_fuel_temp_k: TRISO_MAX_TEMP_K,
            max_outlet_helium_temp_k: 1_223.15,
            max_vessel_temp_k: 773.15,
        }
    }
}

impl Default for HtgrSafetyLimits {
    // required functions
    fn default() -> Self {
        Self::default_prismatic_htgr()
    }
}

/// Computed HTGR safety margins relative to an [`HtgrSafetyLimits`] envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtgrSafetyMargins {
    /// Helium gas mass density `[kg/m^3]` at `(outlet_helium_k, pressure_pa)`.
    pub helium_density_kg_m3: f64,
    /// Helium isobaric specific heat `[J/(kg*K)]` at `(outlet_helium_k, pressure_pa)`.
    pub helium_cp_j_kgk: f64,
    /// Remaining TRISO fuel margin `limits.max_triso_fuel_temp_k - peak_fuel_k` `[K]`.
    pub triso_fuel_margin_k: f64,
    /// Remaining outlet helium margin `limits.max_outlet_helium_temp_k - outlet_helium_k` `[K]`.
    pub outlet_helium_margin_k: f64,
    /// Remaining vessel margin `limits.max_vessel_temp_k - peak_vessel_k` `[K]`.
    pub vessel_margin_k: f64,
    /// `true` iff TRISO, outlet helium, and vessel margins are all non-negative.
    pub all_within_limits: bool,
}

// - functions section                                                                - //

/// Evaluates HTGR safety margins using [`HeliumEos`] and the `1600 °C` (`1873.15 K`)
/// TRISO retention limit.
///
/// # Examples
///
/// ```
/// use atome_htgr::{HtgrSafetyLimits, evaluate_htgr_safety_margins};
///
/// let limits = HtgrSafetyLimits::default_prismatic_htgr();
/// let margins = evaluate_htgr_safety_margins(7.0e6, 1123.15, 1500.0, 650.0, limits)?;
/// assert!(margins.all_within_limits);
/// assert!((margins.triso_fuel_margin_k - 373.15).abs() < 1.0e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// Returns [`HtgrError::InvalidSpec`] on non-finite inputs or [`HtgrError::Th`] if the
/// helium state falls outside the EOS validity range.
pub fn evaluate_htgr_safety_margins(
    pressure_pa: f64,
    outlet_helium_k: f64,
    peak_fuel_k: f64,
    peak_vessel_k: f64,
    limits: HtgrSafetyLimits,
) -> Result<HtgrSafetyMargins> {
    let inputs = [
        pressure_pa,
        outlet_helium_k,
        peak_fuel_k,
        peak_vessel_k,
        limits.max_triso_fuel_temp_k,
        limits.max_outlet_helium_temp_k,
        limits.max_vessel_temp_k,
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(HtgrError::InvalidSpec(
            "HTGR safety margin inputs and limits must all be finite".to_string(),
        ));
    }
    let eos = HeliumEos;
    let p = Pascal::new(pressure_pa);
    let t_out = Kelvin::new(outlet_helium_k);
    let helium_density_kg_m3 = eos.density(t_out, p)?;
    let helium_cp_j_kgk = eos.specific_heat(t_out, p)?;

    let triso_fuel_margin_k = limits.max_triso_fuel_temp_k - peak_fuel_k;
    let outlet_helium_margin_k = limits.max_outlet_helium_temp_k - outlet_helium_k;
    let vessel_margin_k = limits.max_vessel_temp_k - peak_vessel_k;
    let all_within_limits = triso_fuel_margin_k >= 0.0
        && outlet_helium_margin_k >= 0.0
        && vessel_margin_k >= 0.0;

    Ok(HtgrSafetyMargins {
        helium_density_kg_m3,
        helium_cp_j_kgk,
        triso_fuel_margin_k,
        outlet_helium_margin_k,
        vessel_margin_k,
        all_within_limits,
    })
}
