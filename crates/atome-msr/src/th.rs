// SPDX-License-Identifier: MIT

//! Molten fluoride salt MSR thermal-hydraulics re-exports, freezing/boiling/vessel
//! safety margins, and circulating-fuel effective delayed-neutron fraction (`beta_eff`).

use atome_data::{Kelvin, Pascal};
pub use atome_th::{
    CoolantEos, FLIBE_T_MAX_K, FLIBE_T_MIN_K, NAFZRF4_T_MAX_K, NAFZRF4_T_MIN_K,
    SaltComposition, SaltEos,
};

use crate::error::{MsrError, Result};
use crate::model::PrecursorDriftParams;

// - structures section                                                               - //

/// Design safety limits for liquid-fuel Molten Salt Reactors (MSRs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsrSafetyLimits {
    /// Minimum allowed margin above salt liquidus / freezing temperature `[K]`.
    pub min_freeze_margin_k: f64,
    /// Minimum allowed margin below salt boiling temperature `[K]`.
    pub min_boiling_margin_k: f64,
    /// Maximum allowed Hastelloy-N / structural vessel temperature `[K]`.
    pub max_vessel_temp_k: f64,
}

impl MsrSafetyLimits {
    // constructors
    /// Default nominal limits for `FLiBe` MSRs (`50 K` freeze margin, `200 K` boiling
    /// margin, `973.15 K` / `700 °C` Hastelloy-N vessel ceiling).
    #[must_use]
    pub const fn default_flibe_msr() -> Self {
        Self {
            min_freeze_margin_k: 50.0,
            min_boiling_margin_k: 200.0,
            max_vessel_temp_k: 973.15,
        }
    }

    /// Default nominal limits for `NaF-ZrF4` MSRs (`50 K` freeze margin, `200 K` boiling
    /// margin, `973.15 K` / `700 °C` vessel ceiling).
    #[must_use]
    pub const fn default_nafzrf4_msr() -> Self {
        Self::default_flibe_msr()
    }
}

impl Default for MsrSafetyLimits {
    // required functions
    fn default() -> Self {
        Self::default_flibe_msr()
    }
}

/// Computed MSR safety margins relative to an [`MsrSafetyLimits`] envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsrSafetyMargins {
    /// Molten salt composition evaluated.
    pub salt_composition: SaltComposition,
    /// Salt density `[kg/m^3]` at the midpoint temperature `0.5 * (min_salt_k + max_salt_k)`.
    pub salt_density_kg_m3: f64,
    /// Salt atmospheric boiling temperature `[K]` from [`SaltEos`].
    pub salt_boiling_temp_k: f64,
    /// Excess freezing margin `(min_salt_k - t_freeze_k) - limits.min_freeze_margin_k` `[K]`.
    pub freeze_margin_k: f64,
    /// Excess boiling margin `(t_boil_k - max_salt_k) - limits.min_boiling_margin_k` `[K]`.
    pub boiling_margin_k: f64,
    /// Remaining vessel margin `limits.max_vessel_temp_k - peak_vessel_k` `[K]`.
    pub vessel_margin_k: f64,
    /// `true` iff freezing, boiling, and vessel margins are all non-negative.
    pub all_within_limits: bool,
}

/// Output of [`effective_beta_eff`] for circulating liquid-fuel delayed-neutron drift.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveBetaResult {
    /// Total static (zero-flow) delayed-neutron fraction `sum(beta_i)`.
    pub beta_static_total: f64,
    /// Total effective in-core delayed-neutron fraction `sum(beta_eff_i)`.
    pub beta_eff_total: f64,
    /// Group-wise effective delayed-neutron fractions `beta_eff_i`.
    pub beta_eff_per_group: Vec<f64>,
    /// Overall retained fraction `beta_eff_total / beta_static_total`.
    pub retention_fraction: f64,
    /// Reactivity equivalent lost to external-loop precursor decay `[pcm]`.
    pub lost_beta_pcm: f64,
}

// - functions section                                                                - //

/// Evaluates molten salt freezing, boiling, and vessel margins using [`SaltEos`].
///
/// # Examples
///
/// ```
/// use atome_msr::{MsrSafetyLimits, SaltComposition, evaluate_msr_safety_margins};
///
/// let limits = MsrSafetyLimits::default_flibe_msr();
/// let margins = evaluate_msr_safety_margins(
///     SaltComposition::Flibe,
///     1.0e5,
///     873.15,
///     973.15,
///     930.0,
///     limits,
/// )?;
/// assert!(margins.all_within_limits);
/// assert!(margins.salt_density_kg_m3 > 1800.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// Returns [`MsrError::InvalidSpec`] on non-finite or inverted temperatures, or
/// [`MsrError::Th`] if salt EOS bounds are violated.
pub fn evaluate_msr_safety_margins(
    composition: SaltComposition,
    pressure_pa: f64,
    min_salt_k: f64,
    max_salt_k: f64,
    peak_vessel_k: f64,
    limits: MsrSafetyLimits,
) -> Result<MsrSafetyMargins> {
    let inputs = [
        pressure_pa,
        min_salt_k,
        max_salt_k,
        peak_vessel_k,
        limits.min_freeze_margin_k,
        limits.min_boiling_margin_k,
        limits.max_vessel_temp_k,
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(MsrError::InvalidSpec(
            "MSR safety margin inputs and limits must all be finite".to_string(),
        ));
    }
    if max_salt_k < min_salt_k {
        return Err(MsrError::InvalidSpec(format!(
            "MSR max_salt_k ({max_salt_k}) must be >= min_salt_k ({min_salt_k})"
        )));
    }
    let eos = SaltEos::new(composition);
    let p = Pascal::new(pressure_pa);
    let (t_freeze_k, _t_max_k) = composition.temp_bounds_k();
    let t_mid = Kelvin::new(f64::midpoint(min_salt_k, max_salt_k));
    let salt_density_kg_m3 = eos.density(t_mid, p)?;
    let salt_boiling_temp_k = eos.saturation_temp(p)?.get();

    let freeze_margin_k = (min_salt_k - t_freeze_k) - limits.min_freeze_margin_k;
    let boiling_margin_k =
        (salt_boiling_temp_k - max_salt_k) - limits.min_boiling_margin_k;
    let vessel_margin_k = limits.max_vessel_temp_k - peak_vessel_k;
    let all_within_limits =
        freeze_margin_k >= 0.0 && boiling_margin_k >= 0.0 && vessel_margin_k >= 0.0;

    Ok(MsrSafetyMargins {
        salt_composition: composition,
        salt_density_kg_m3,
        salt_boiling_temp_k,
        freeze_margin_k,
        boiling_margin_k,
        vessel_margin_k,
        all_within_limits,
    })
}

/// Computes effective circulating-fuel delayed-neutron fraction `beta_eff` using the
/// well-mixed core / plug-flow external-loop precursor drift model:
///
/// ```text
/// f_i = 1 / (1 + (1 - exp(-lambda_i * tau_l)) / (lambda_i * tau_c))
/// beta_eff,i = beta_i * f_i
/// ```
///
/// # Examples
///
/// ```
/// use atome_msr::{PrecursorDriftParams, effective_beta_eff};
///
/// let static_p = PrecursorDriftParams::u235_six_group(10.0, 0.0)?;
/// let flowing_p = PrecursorDriftParams::u235_six_group(10.0, 12.0)?;
/// let b0 = effective_beta_eff(&static_p)?;
/// let bf = effective_beta_eff(&flowing_p)?;
/// assert!((b0.retention_fraction - 1.0).abs() < 1.0e-12);
/// assert!(bf.beta_eff_total < b0.beta_eff_total);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
/// Returns [`MsrError::InvalidSpec`] if `params` fails validation.
pub fn effective_beta_eff(params: &PrecursorDriftParams) -> Result<EffectiveBetaResult> {
    params.validate()?;
    let tau_c = params.core_residence_time_s;
    let tau_l = params.loop_transit_time_s;
    let mut beta_static_total = 0.0_f64;
    let mut beta_eff_total = 0.0_f64;
    let mut beta_eff_per_group = Vec::with_capacity(params.beta_i.len());

    for (&beta, &lambda) in params.beta_i.iter().zip(&params.lambda_i_s_inv) {
        let one_minus_exp = -(-lambda * tau_l).exp_m1();
        let retention = 1.0 / (1.0 + one_minus_exp / (lambda * tau_c));
        let b_eff = beta * retention;
        beta_static_total += beta;
        beta_eff_total += b_eff;
        beta_eff_per_group.push(b_eff);
    }

    let retention_fraction = if beta_static_total > 0.0 {
        beta_eff_total / beta_static_total
    } else {
        1.0
    };
    let lost_beta_pcm = (beta_static_total - beta_eff_total) * 1.0e5;

    Ok(EffectiveBetaResult {
        beta_static_total,
        beta_eff_total,
        beta_eff_per_group,
        retention_fraction,
        lost_beta_pcm,
    })
}
