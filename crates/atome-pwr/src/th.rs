// SPDX-License-Identifier: MIT

//! Light-water PWR thermal-hydraulics re-exports and subcooling / DNBR safety margins.

use atome_data::{Kelvin, Pascal};
pub use atome_th::{
    CoolantEos, W3ChfInput, WATER_MOLAR_MASS_KG_MOL, WaterEos, compute_dnbr, w3_chf_w_m2,
};

use crate::error::{PwrError, Result};

// - structures section                                                               - //

/// Design safety limits for oxide-fueled Pressurized Water Reactors (PWRs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PwrSafetyLimits {
    /// Minimum allowed subcooling margin `T_sat(P) - T_cool` `[K]`.
    pub min_subcooling_k: f64,
    /// Minimum allowed departure from nucleate boiling ratio (`DNBR`).
    pub min_dnbr: f64,
    /// Maximum allowed peak cladding temperature `[K]`.
    pub max_clad_temp_k: f64,
    /// Maximum allowed peak fuel centerline temperature `[K]`.
    pub max_fuel_temp_k: f64,
}

impl PwrSafetyLimits {
    // constructors
    /// Default nominal limits for `UO2`-fueled PWRs (`15 K` subcooling, `1.30` DNBR,
    /// `622 K` Zircaloy cladding surface ceiling, `2,850 K` `UO2` fuel ceiling).
    #[must_use]
    pub const fn default_uo2_pwr() -> Self {
        Self {
            min_subcooling_k: 15.0,
            min_dnbr: 1.30,
            max_clad_temp_k: 622.0,
            max_fuel_temp_k: 2_850.0,
        }
    }
}

impl Default for PwrSafetyLimits {
    // required functions
    fn default() -> Self {
        Self::default_uo2_pwr()
    }
}

/// Computed PWR thermal-hydraulic safety margins relative to a [`PwrSafetyLimits`] envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PwrSafetyMargins {
    /// Light-water saturation temperature `T_sat(P)` `[K]` from [`WaterEos`].
    pub saturation_temp_k: f64,
    /// Liquid-water mass density `[kg/m^3]` at `(peak_coolant_k, pressure_pa)`.
    pub coolant_density_kg_m3: f64,
    /// Local coolant subcooling `T_sat(P) - peak_coolant_k` `[K]`.
    pub subcooling_k: f64,
    /// Excess subcooling margin `subcooling_k - limits.min_subcooling_k` `[K]`.
    pub subcooling_margin_k: f64,
    /// Evaluated departure from nucleate boiling ratio `q''_chf / q''_local`.
    pub dnbr: f64,
    /// Excess DNBR margin `dnbr - limits.min_dnbr`.
    pub dnbr_margin: f64,
    /// Remaining cladding margin `limits.max_clad_temp_k - peak_clad_k` `[K]`.
    pub clad_margin_k: f64,
    /// Remaining fuel margin `limits.max_fuel_temp_k - peak_fuel_k` `[K]`.
    pub fuel_margin_k: f64,
    /// `true` iff subcooling, DNBR, cladding, and fuel margins are all non-negative.
    pub all_within_limits: bool,
}

// - functions section                                                                - //

/// Evaluates PWR thermal-hydraulic safety margins using [`WaterEos`] (`IAPWS-IF97`) and
/// [`compute_dnbr`].
///
/// # Examples
///
/// ```
/// use atome_pwr::{PwrSafetyLimits, evaluate_pwr_safety_margins};
///
/// let limits = PwrSafetyLimits::default_uo2_pwr();
/// let margins = evaluate_pwr_safety_margins(
///     15.5e6,
///     590.0,
///     2.2e6,
///     1.1e6,
///     610.0,
///     1900.0,
///     limits,
/// )?;
/// assert!(margins.all_within_limits);
/// assert!(margins.dnbr >= 1.99);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// Returns [`PwrError::InvalidSpec`] if any input is non-finite or [`PwrError::Th`] if the
/// water state or flux ratio violates correlation validity bounds.
pub fn evaluate_pwr_safety_margins(
    pressure_pa: f64,
    peak_coolant_k: f64,
    q_chf_w_m2: f64,
    q_local_w_m2: f64,
    peak_clad_k: f64,
    peak_fuel_k: f64,
    limits: PwrSafetyLimits,
) -> Result<PwrSafetyMargins> {
    let inputs = [
        pressure_pa,
        peak_coolant_k,
        q_chf_w_m2,
        q_local_w_m2,
        peak_clad_k,
        peak_fuel_k,
        limits.min_subcooling_k,
        limits.min_dnbr,
        limits.max_clad_temp_k,
        limits.max_fuel_temp_k,
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(PwrError::InvalidSpec(
            "PWR safety margin inputs and limits must all be finite".to_string(),
        ));
    }
    let eos = WaterEos;
    let p = Pascal::new(pressure_pa);
    let t_cool = Kelvin::new(peak_coolant_k);
    let saturation_temp_k = eos.saturation_temp(p)?.get();
    let coolant_density_kg_m3 = eos.density(t_cool, p)?;
    let dnbr = compute_dnbr(q_chf_w_m2, q_local_w_m2)?;

    let subcooling_k = saturation_temp_k - peak_coolant_k;
    let subcooling_margin_k = subcooling_k - limits.min_subcooling_k;
    let dnbr_margin = dnbr - limits.min_dnbr;
    let clad_margin_k = limits.max_clad_temp_k - peak_clad_k;
    let fuel_margin_k = limits.max_fuel_temp_k - peak_fuel_k;
    let all_within_limits = subcooling_margin_k >= 0.0
        && dnbr_margin >= 0.0
        && clad_margin_k >= 0.0
        && fuel_margin_k >= 0.0;

    Ok(PwrSafetyMargins {
        saturation_temp_k,
        coolant_density_kg_m3,
        subcooling_k,
        subcooling_margin_k,
        dnbr,
        dnbr_margin,
        clad_margin_k,
        fuel_margin_k,
        all_within_limits,
    })
}

/// Evaluates PWR safety margins directly from a Westinghouse `W-3` CHF input bundle
/// ([`W3ChfInput`]), [`WaterEos`], and [`compute_dnbr`].
///
/// # Errors
/// Returns [`PwrError`] if the `W-3` CHF correlation, water EOS, or margin limits fail.
pub fn evaluate_pwr_w3_margins(
    w3_input: &W3ChfInput,
    peak_coolant_k: f64,
    q_local_w_m2: f64,
    peak_clad_k: f64,
    peak_fuel_k: f64,
    limits: PwrSafetyLimits,
) -> Result<PwrSafetyMargins> {
    let q_chf_w_m2 = w3_chf_w_m2(w3_input)?;
    evaluate_pwr_safety_margins(
        w3_input.p_pa,
        peak_coolant_k,
        q_chf_w_m2,
        q_local_w_m2,
        peak_clad_k,
        peak_fuel_k,
        limits,
    )
}
