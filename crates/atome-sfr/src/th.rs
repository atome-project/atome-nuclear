// SPDX-License-Identifier: MIT

//! Liquid-sodium SFR thermal-hydraulics re-exports and safety margin evaluators.

pub use atome_th::{
    AxialExpansionMode, BundleGeometry, CLAD_316TI_SOLIDUS_K, Clad316TiSpec,
    CoreZoneChannelMap, GapModel, MoxFuelSpec, MultiChannelThModel, NA_T_CRIT_K,
    NA_T_MELT_K, NusseltModel, OrificeSchedule, PinGeometry, SodiumFinkLeibowitz,
    SubchannelAssemblySpec, SubchannelGraph, SubchannelThModel, ThModelConfig,
    ThermalExpansionParams, ZoneChannelSpec, build_core_channels,
};

use crate::error::{Result, SfrError};

// - structures section                                                               - //

/// Design safety limits for oxide-fueled Sodium-cooled Fast Reactors (SFRs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfrSafetyLimits {
    /// Minimum allowed coolant boiling margin `[K]`.
    pub min_boiling_margin_k: f64,
    /// Maximum allowed peak cladding temperature `[K]`.
    pub max_clad_temp_k: f64,
    /// Maximum allowed peak fuel centerline temperature `[K]`.
    pub max_fuel_temp_k: f64,
}

impl SfrSafetyLimits {
    // constructors
    /// Default nominal limits for oxide-fueled SFRs (`10 K` boiling margin,
    /// `973.15 K` cladding limit, `3,023.15 K` MOX solidus ceiling).
    #[must_use]
    pub const fn default_oxide_sfr() -> Self {
        Self {
            min_boiling_margin_k: 10.0,
            max_clad_temp_k: 973.15,
            max_fuel_temp_k: 3_023.15,
        }
    }
}

impl Default for SfrSafetyLimits {
    // required functions
    fn default() -> Self {
        Self::default_oxide_sfr()
    }
}

/// Computed safety margins relative to a [`SfrSafetyLimits`] envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfrSafetyMargins {
    /// Excess sodium boiling margin above `limits.min_boiling_margin_k` `[K]`.
    pub boiling_margin_k: f64,
    /// Remaining cladding margin `limits.max_clad_temp_k - peak_clad_k` `[K]`.
    pub clad_margin_k: f64,
    /// Remaining fuel margin `limits.max_fuel_temp_k - peak_fuel_k` `[K]`.
    pub fuel_margin_k: f64,
    /// `true` iff all three margins are non-negative.
    pub all_within_limits: bool,
}

// - functions section                                                                - //

/// Evaluates oxide-SFR thermal-hydraulic safety margins against `limits`.
///
/// # Examples
///
/// ```
/// use atome_sfr::{SfrSafetyLimits, evaluate_sfr_safety_margins};
///
/// let limits = SfrSafetyLimits::default_oxide_sfr();
/// let margins = evaluate_sfr_safety_margins(150.0, 900.0, 2200.0, limits)?;
/// assert!(margins.all_within_limits);
/// assert!((margins.boiling_margin_k - 140.0).abs() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// Returns [`SfrError::InvalidSpec`] if any input temperature or limit is non-finite.
pub fn evaluate_sfr_safety_margins(
    min_boil_margin_k: f64,
    peak_clad_k: f64,
    peak_fuel_k: f64,
    limits: SfrSafetyLimits,
) -> Result<SfrSafetyMargins> {
    let inputs = [
        min_boil_margin_k,
        peak_clad_k,
        peak_fuel_k,
        limits.min_boiling_margin_k,
        limits.max_clad_temp_k,
        limits.max_fuel_temp_k,
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(SfrError::InvalidSpec(
            "SFR safety margin inputs and limits must all be finite".to_string(),
        ));
    }
    let boiling_margin_k = min_boil_margin_k - limits.min_boiling_margin_k;
    let clad_margin_k = limits.max_clad_temp_k - peak_clad_k;
    let fuel_margin_k = limits.max_fuel_temp_k - peak_fuel_k;
    let all_within_limits =
        boiling_margin_k >= 0.0 && clad_margin_k >= 0.0 && fuel_margin_k >= 0.0;
    Ok(SfrSafetyMargins {
        boiling_margin_k,
        clad_margin_k,
        fuel_margin_k,
        all_within_limits,
    })
}
