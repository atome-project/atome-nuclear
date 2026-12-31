// SPDX-License-Identifier: MIT

//! Two-phase boiling thermal-hydraulics correlations.
//!
//! Implements fail-closed evaluators for:
//! - Thermodynamic equilibrium quality and Saha–Zuber subcooled boiling flow quality;
//! - Zuber–Findlay drift-flux void fraction;
//! - Homogeneous, Lockhart–Martinelli, and Friedel two-phase friction multipliers;
//! - Chen (1966) and Thom (1965) nucleate boiling heat transfer coefficients;
//! - Westinghouse W-3 critical heat flux (CHF) and departure from nucleate boiling ratio (DNBR).
//!
//! # Examples
//!
//! ```
//! use atome_th::{
//!     W3ChfInput, compute_dnbr, drift_flux_void_fraction, equilibrium_quality, w3_chf_w_m2,
//! };
//!
//! let x_eq = equilibrium_quality(1.5e6, 1.4e6, 1.0e6)?;
//! assert!((x_eq - 0.1).abs() < 1.0e-12);
//! let alpha = drift_flux_void_fraction(x_eq, 600.0, 100.0, 1.13, 0.2, 5.0)?;
//! assert!(alpha > 0.1 && alpha < 0.5);
//! let chf = w3_chf_w_m2(&W3ChfInput {
//!     p_pa: 15.5e6,
//!     mass_flux_kg_m2s: 3_500.0,
//!     x_eq: 0.05,
//!     d_e_m: 0.012,
//!     h_in_subcooling_j_kg: 2.0e5,
//!     axial_flux_factor: 1.0,
//! })?;
//! assert!(compute_dnbr(chf, 8.0e5)? > 1.3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::ThError;
use crate::channel::GRAVITY_G0;

// - constants section                                                                - //

/// Saha–Zuber Peclet number threshold separating thermally and hydrodynamically controlled NVG.
const SAHA_ZUBER_PE_CRIT: f64 = 70_000.0;
/// Saha–Zuber Nusselt number constant for `Pe <= 70_000`.
const SAHA_ZUBER_NU: f64 = 455.0;
/// Saha–Zuber Stanton number constant for `Pe > 70_000`.
const SAHA_ZUBER_ST: f64 = 0.0065;
/// Exact conversion factor `1 BTU/(h*ft^2)` to `W/m^2`.
const BTU_H_FT2_TO_W_M2: f64 = 3.154_590_75;
/// Exact conversion factor `1 kg/(m^2*s)` to `lbm/(h*ft^2)`.
const KG_M2S_TO_LBM_HFT2: f64 = 737.338_118;
/// Exact conversion factor `1 psia` to `Pa`.
const PSIA_TO_PA: f64 = 6_894.757_293_168;
/// Exact conversion factor `1 BTU/lbm` to `J/kg`.
const BTU_LB_TO_J_KG: f64 = 2_326.0;
/// Exact conversion factor `1 inch` to `m`.
const INCH_TO_M: f64 = 0.0254;

// - enumerations section                                                             - //

/// Two-phase frictional pressure-drop multiplier correlation selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoPhaseMultiplierModel {
    /// Homogeneous equilibrium model (HEM) with `McAdams` mixture viscosity.
    Homogeneous,
    /// Lockhart–Martinelli turbulent–turbulent Chisholm correlation (`C = 20`).
    LockhartMartinelli,
    /// Friedel (1979) correlation including Froude and Weber effects.
    Friedel,
}

// - structures section                                                               - //

/// Input bundle for Saha–Zuber subcooled boiling flow quality evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SahaZuberInput {
    /// Thermodynamic equilibrium quality `x_eq = (h - h_f) / h_fg`.
    pub x_eq: f64,
    /// Wall heat flux `q''` `[W/m^2]` (`>= 0`).
    pub q_flux_w_m2: f64,
    /// Hydraulic diameter `D_h` `[m]` (`> 0`).
    pub d_h_m: f64,
    /// Coolant mass flux `G` `[kg/(m^2*s)]` (`> 0`).
    pub mass_flux_kg_m2s: f64,
    /// Saturated liquid specific heat `c_{p,l}` `[J/(kg*K)]` (`> 0`).
    pub cp_l_j_kgk: f64,
    /// Saturated liquid thermal conductivity `k_l` `[W/(m*K)]` (`> 0`).
    pub k_l_w_mk: f64,
    /// Latent heat of vaporization `h_fg` `[J/kg]` (`> 0`).
    pub h_fg_j_kg: f64,
}

/// Input bundle for two-phase frictional pressure-drop multiplier evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoPhaseFrictionInput {
    /// Flow steam quality `x in [0, 1]`.
    pub x: f64,
    /// Saturated liquid density `rho_l` `[kg/m^3]` (`> 0`).
    pub rho_l: f64,
    /// Saturated vapor density `rho_v` `[kg/m^3]` (`> 0`).
    pub rho_v: f64,
    /// Saturated liquid dynamic viscosity `mu_l` `[Pa*s]` (`> 0`).
    pub mu_l: f64,
    /// Saturated vapor dynamic viscosity `mu_v` `[Pa*s]` (`> 0`).
    pub mu_v: f64,
    /// Total mass flux `G` `[kg/(m^2*s)]` (`> 0`).
    pub mass_flux_kg_m2s: f64,
    /// Hydraulic diameter `D_h` `[m]` (`> 0`).
    pub d_h_m: f64,
    /// Liquid–vapor surface tension `sigma` `[N/m]` (`> 0`).
    pub sigma_n_m: f64,
}

/// Input bundle for Chen (1966) saturated boiling heat transfer coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChenBoilingInput {
    /// Hydraulic diameter `D_h` `[m]` (`> 0`).
    pub d_h_m: f64,
    /// Total mass flux `G` `[kg/(m^2*s)]` (`> 0`).
    pub mass_flux_kg_m2s: f64,
    /// Flow quality `x in [0, 1]`.
    pub x: f64,
    /// Saturated liquid density `rho_l` `[kg/m^3]` (`> 0`).
    pub rho_l: f64,
    /// Saturated vapor density `rho_v` `[kg/m^3]` (`> 0`).
    pub rho_v: f64,
    /// Saturated liquid dynamic viscosity `mu_l` `[Pa*s]` (`> 0`).
    pub mu_l: f64,
    /// Saturated vapor dynamic viscosity `mu_v` `[Pa*s]` (`> 0`).
    pub mu_v: f64,
    /// Saturated liquid thermal conductivity `k_l` `[W/(m*K)]` (`> 0`).
    pub k_l: f64,
    /// Saturated liquid specific heat `c_{p,l}` `[J/(kg*K)]` (`> 0`).
    pub cp_l: f64,
    /// Surface tension `sigma` `[N/m]` (`> 0`).
    pub sigma_n_m: f64,
    /// Latent heat of vaporization `h_fg` `[J/kg]` (`> 0`).
    pub h_fg_j_kg: f64,
    /// Wall superheat `Delta T_sat = T_w - T_sat` `[K]` (`>= 0`).
    pub delta_t_sat_k: f64,
    /// Saturation pressure difference `Delta p_sat = p_sat(T_w) - p_sat(T_sat)` `[Pa]` (`>= 0`).
    pub delta_p_sat_pa: f64,
}

/// Input bundle for the Westinghouse W-3 critical heat flux correlation (Tong, 1967).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W3ChfInput {
    /// Local pressure `P` `[Pa]` (validated in `[5.0, 17.0] MPa`).
    pub p_pa: f64,
    /// Local mass flux `G` `[kg/(m^2*s)]` (`> 0`).
    pub mass_flux_kg_m2s: f64,
    /// Local thermodynamic equilibrium quality `x_eq` (validated in `[-0.35, 0.35]`).
    pub x_eq: f64,
    /// Equivalent heated/hydraulic diameter `D_e` `[m]` (`> 0`).
    pub d_e_m: f64,
    /// Inlet subcooling enthalpy `Delta h_in = h_f - h_in` `[J/kg]` (`>= 0`).
    pub h_in_subcooling_j_kg: f64,
    /// Non-uniform axial heat flux shape factor `F_c` (`1.0` for uniform flux, `> 0`).
    pub axial_flux_factor: f64,
}

// - functions section                                                                - //

/// Computes thermodynamic equilibrium quality `x_eq = (h - h_f) / h_fg`.
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite or `h_fg <= 0`.
#[inline]
pub fn equilibrium_quality(h: f64, h_f: f64, h_fg: f64) -> Result<f64, ThError> {
    if !h.is_finite() || !h_f.is_finite() || !h_fg.is_finite() || h_fg <= 0.0 {
        return Err(ThError::InvalidInput(
            "equilibrium_quality requires finite h, h_f, and h_fg > 0".to_string(),
        ));
    }
    let x_eq = (h - h_f) / h_fg;
    if !x_eq.is_finite() {
        return Err(ThError::InvalidInput(
            "equilibrium_quality produced non-finite value".to_string(),
        ));
    }
    Ok(x_eq)
}

/// Computes the Saha–Zuber equilibrium quality `x_d <= 0` at the onset of net vapor generation.
///
/// # Errors
/// Returns `ThError::InvalidInput` if inputs are non-finite or out of physical bounds.
pub fn saha_zuber_nvg_quality(
    q_flux_w_m2: f64,
    d_h_m: f64,
    mass_flux_kg_m2s: f64,
    cp_l_j_kgk: f64,
    k_l_w_mk: f64,
    h_fg_j_kg: f64,
) -> Result<f64, ThError> {
    require_non_neg("q_flux_w_m2", q_flux_w_m2)?;
    require_pos("d_h_m", d_h_m)?;
    require_pos("mass_flux_kg_m2s", mass_flux_kg_m2s)?;
    require_pos("cp_l_j_kgk", cp_l_j_kgk)?;
    require_pos("k_l_w_mk", k_l_w_mk)?;
    require_pos("h_fg_j_kg", h_fg_j_kg)?;

    let pe = mass_flux_kg_m2s * d_h_m * cp_l_j_kgk / k_l_w_mk;
    let delta_t_d = if pe <= SAHA_ZUBER_PE_CRIT {
        q_flux_w_m2 * d_h_m / (SAHA_ZUBER_NU * k_l_w_mk)
    } else {
        q_flux_w_m2 / (SAHA_ZUBER_ST * mass_flux_kg_m2s * cp_l_j_kgk)
    };
    let x_d = -cp_l_j_kgk * delta_t_d / h_fg_j_kg;
    if !x_d.is_finite() {
        return Err(ThError::InvalidInput(
            "saha_zuber_nvg_quality produced non-finite value".to_string(),
        ));
    }
    Ok(x_d)
}

/// Computes subcooled-boiling flow quality `x in [0, 1]` using the Saha–Zuber NVG criterion
/// paired with a normalized Levy exponential profile.
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite or outside physical bounds.
pub fn saha_zuber_subcooled_quality(input: &SahaZuberInput) -> Result<f64, ThError> {
    if !input.x_eq.is_finite() {
        return Err(ThError::InvalidInput(
            "saha_zuber_subcooled_quality requires finite x_eq".to_string(),
        ));
    }
    let x_d = saha_zuber_nvg_quality(
        input.q_flux_w_m2,
        input.d_h_m,
        input.mass_flux_kg_m2s,
        input.cp_l_j_kgk,
        input.k_l_w_mk,
        input.h_fg_j_kg,
    )?;
    if input.x_eq <= x_d {
        return Ok(0.0);
    }
    if x_d >= 0.0 || input.x_eq >= 1.0 {
        return Ok(input.x_eq.clamp(0.0, 1.0));
    }
    let num = input.x_eq - x_d * (input.x_eq / x_d - 1.0).exp();
    let den = 1.0 - x_d * (1.0 / x_d - 1.0).exp();
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return Err(ThError::InvalidInput(
            "saha_zuber_subcooled_quality encountered invalid profile denominator"
                .to_string(),
        ));
    }
    Ok((num / den).clamp(0.0, 1.0))
}

/// Computes Zuber–Findlay drift-flux void fraction `alpha = j_g / (C_0 * j + v_gj)`.
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite, densities/`c0` are non-positive,
/// `v_gj` or `j_total` is negative, `x` is outside `[0, 1]`, or the drift denominator is zero.
pub fn drift_flux_void_fraction(
    x: f64,
    rho_l: f64,
    rho_v: f64,
    c0: f64,
    v_gj: f64,
    j_total: f64,
) -> Result<f64, ThError> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(ThError::InvalidInput(format!(
            "drift_flux_void_fraction requires x in [0, 1], got {x}"
        )));
    }
    require_pos("rho_l", rho_l)?;
    require_pos("rho_v", rho_v)?;
    require_pos("c0", c0)?;
    require_non_neg("v_gj", v_gj)?;
    require_non_neg("j_total", j_total)?;

    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let denom = c0 * j_total + v_gj;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(ThError::InvalidInput(
            "drift_flux_void_fraction requires c0 * j_total + v_gj > 0".to_string(),
        ));
    }
    let v_spec_v = x / rho_v;
    let v_spec_mix = v_spec_v + (1.0 - x) / rho_l;
    let beta = v_spec_v / v_spec_mix;
    let j_g = beta * j_total;
    let alpha = j_g / denom;
    if !alpha.is_finite() {
        return Err(ThError::InvalidInput(
            "drift_flux_void_fraction produced non-finite void fraction".to_string(),
        ));
    }
    Ok(alpha.clamp(0.0, 1.0))
}

/// Evaluates the two-phase frictional pressure-drop multiplier `phi_lo^2`
/// (`(dp/dz)_{tp} / (dp/dz)_{lo}`).
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite, out of range, or produces a
/// non-finite/non-positive multiplier.
pub fn two_phase_friction_multiplier(
    model: TwoPhaseMultiplierModel,
    input: &TwoPhaseFrictionInput,
) -> Result<f64, ThError> {
    if !input.x.is_finite() || !(0.0..=1.0).contains(&input.x) {
        return Err(ThError::InvalidInput(format!(
            "two_phase_friction_multiplier requires x in [0, 1], got {}",
            input.x
        )));
    }
    require_pos("rho_l", input.rho_l)?;
    require_pos("rho_v", input.rho_v)?;
    require_pos("mu_l", input.mu_l)?;
    require_pos("mu_v", input.mu_v)?;
    require_pos("mass_flux_kg_m2s", input.mass_flux_kg_m2s)?;
    require_pos("d_h_m", input.d_h_m)?;
    require_pos("sigma_n_m", input.sigma_n_m)?;

    if input.x <= 0.0 {
        return Ok(1.0);
    }

    let phi_lo2 = match model {
        TwoPhaseMultiplierModel::Homogeneous => {
            let inv_mu_m = input.x / input.mu_v + (1.0 - input.x) / input.mu_l;
            let mu_ratio = 1.0 / (inv_mu_m * input.mu_l);
            (1.0 + input.x * (input.rho_l / input.rho_v - 1.0)) * mu_ratio.powf(0.25)
        }
        TwoPhaseMultiplierModel::LockhartMartinelli => {
            if input.x >= 1.0 {
                (input.rho_l / input.rho_v) * (input.mu_v / input.mu_l).powf(0.25)
            } else {
                let x_tt = ((1.0 - input.x) / input.x).powf(0.9)
                    * (input.rho_v / input.rho_l).sqrt()
                    * (input.mu_l / input.mu_v).powf(0.1);
                let phi_l2 = 1.0 + 20.0 / x_tt + 1.0 / (x_tt * x_tt);
                phi_l2 * (1.0 - input.x).powf(1.75)
            }
        }
        TwoPhaseMultiplierModel::Friedel => friedel_multiplier(input),
    };

    if !phi_lo2.is_finite() || phi_lo2 <= 0.0 {
        return Err(ThError::InvalidInput(
            "two_phase_friction_multiplier produced invalid result".to_string(),
        ));
    }
    Ok(phi_lo2)
}

/// Evaluates the Chen (1966) saturated nucleate + convective boiling heat transfer coefficient
/// `[W/(m^2*K)]`.
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite or out of physical bounds.
pub fn chen_boiling_htc(input: &ChenBoilingInput) -> Result<f64, ThError> {
    if !input.x.is_finite() || !(0.0..=1.0).contains(&input.x) {
        return Err(ThError::InvalidInput(format!(
            "chen_boiling_htc requires x in [0, 1], got {}",
            input.x
        )));
    }
    require_pos("d_h_m", input.d_h_m)?;
    require_pos("mass_flux_kg_m2s", input.mass_flux_kg_m2s)?;
    require_pos("rho_l", input.rho_l)?;
    require_pos("rho_v", input.rho_v)?;
    require_pos("mu_l", input.mu_l)?;
    require_pos("mu_v", input.mu_v)?;
    require_pos("k_l", input.k_l)?;
    require_pos("cp_l", input.cp_l)?;
    require_pos("sigma_n_m", input.sigma_n_m)?;
    require_pos("h_fg_j_kg", input.h_fg_j_kg)?;
    require_non_neg("delta_t_sat_k", input.delta_t_sat_k)?;
    require_non_neg("delta_p_sat_pa", input.delta_p_sat_pa)?;

    let re_l =
        input.mass_flux_kg_m2s * (1.0 - input.x).max(0.0) * input.d_h_m / input.mu_l;
    let pr_l = input.cp_l * input.mu_l / input.k_l;
    let h_l = if re_l > 0.0 {
        0.023 * re_l.powf(0.8) * pr_l.powf(0.4) * input.k_l / input.d_h_m
    } else {
        0.0
    };

    let f_factor = if input.x <= 0.0 || input.x >= 1.0 {
        1.0
    } else {
        let inv_x_tt = (input.x / (1.0 - input.x)).powf(0.9)
            * (input.rho_l / input.rho_v).sqrt()
            * (input.mu_v / input.mu_l).powf(0.1);
        if inv_x_tt <= 0.1 {
            1.0
        } else {
            2.35 * (0.213 + inv_x_tt).powf(0.736)
        }
    };

    let re_tp = re_l * f_factor.powf(1.25);
    let s_factor = 1.0 / (1.0 + 2.53e-6 * re_tp.powf(1.17));

    let h_nb = if input.delta_t_sat_k > 0.0 && input.delta_p_sat_pa > 0.0 {
        let num = input.k_l.powf(0.79)
            * input.cp_l.powf(0.45)
            * input.rho_l.powf(0.49)
            * input.delta_t_sat_k.powf(0.24)
            * input.delta_p_sat_pa.powf(0.75);
        let den = input.sigma_n_m.sqrt()
            * input.mu_l.powf(0.29)
            * input.h_fg_j_kg.powf(0.24)
            * input.rho_v.powf(0.24);
        0.001_22 * num / den
    } else {
        0.0
    };

    let h_tp = f_factor * h_l + s_factor * h_nb;
    if !h_tp.is_finite() || h_tp < 0.0 {
        return Err(ThError::InvalidInput(
            "chen_boiling_htc produced non-finite or negative HTC".to_string(),
        ));
    }
    Ok(h_tp)
}

/// Evaluates the Thom (1965) nucleate boiling heat transfer coefficient `[W/(m^2*K)]`
/// for subcooled/saturated pressurized water.
///
/// # Errors
/// Returns `ThError::InvalidInput` if `delta_t_sat_k` is negative/non-finite or `p_pa` is
/// outside `(0, 22.064 MPa]`.
#[inline]
pub fn thom_boiling_htc(delta_t_sat_k: f64, p_pa: f64) -> Result<f64, ThError> {
    require_non_neg("delta_t_sat_k", delta_t_sat_k)?;
    if !p_pa.is_finite() || p_pa <= 0.0 || p_pa > 22.064e6 {
        return Err(ThError::InvalidInput(format!(
            "thom_boiling_htc requires p_pa in (0, 22.064e6] Pa, got {p_pa}"
        )));
    }
    let p_mpa = 1.0e-6 * p_pa;
    let coeff = 1.0e6 / (22.65 * 22.65);
    let h = coeff * delta_t_sat_k * (2.0 * p_mpa / 8.7).exp();
    if !h.is_finite() || h < 0.0 {
        return Err(ThError::InvalidInput(
            "thom_boiling_htc produced invalid HTC".to_string(),
        ));
    }
    Ok(h)
}

/// Evaluates the Westinghouse W-3 critical heat flux correlation `[W/m^2]` (Tong, 1967).
///
/// # Errors
/// Returns `ThError::InvalidInput` if any input is non-finite, outside the W-3 correlation
/// validity envelope, or produces a non-positive CHF.
pub fn w3_chf_w_m2(input: &W3ChfInput) -> Result<f64, ThError> {
    if !input.p_pa.is_finite() || !(5.0e6..=17.0e6).contains(&input.p_pa) {
        return Err(ThError::InvalidInput(format!(
            "w3_chf_w_m2 requires p_pa in [5.0, 17.0] MPa, got {}",
            input.p_pa
        )));
    }
    require_pos("mass_flux_kg_m2s", input.mass_flux_kg_m2s)?;
    if !input.x_eq.is_finite() || !(-0.35..=0.35).contains(&input.x_eq) {
        return Err(ThError::InvalidInput(format!(
            "w3_chf_w_m2 requires x_eq in [-0.35, 0.35], got {}",
            input.x_eq
        )));
    }
    require_pos("d_e_m", input.d_e_m)?;
    require_non_neg("h_in_subcooling_j_kg", input.h_in_subcooling_j_kg)?;
    require_pos("axial_flux_factor", input.axial_flux_factor)?;

    let p_psia = input.p_pa / PSIA_TO_PA;
    let g_m = input.mass_flux_kg_m2s * KG_M2S_TO_LBM_HFT2 * 1.0e-6;
    let d_in = input.d_e_m / INCH_TO_M;
    let dh_in_btu_lb = input.h_in_subcooling_j_kg / BTU_LB_TO_J_KG;
    let x = input.x_eq;

    let t1 = (2.022 - 0.000_430_2 * p_psia)
        + (0.1722 - 0.000_098_4 * p_psia) * ((18.177 - 0.004_129 * p_psia) * x).exp();
    let t2 = (0.1484 - 1.596 * x + 0.1729 * x * x.abs()) * g_m + 1.037;
    let t3 = 1.157 - 0.869 * x;
    let t4 = 0.2664 + 0.8357 * (-3.151 * d_in).exp();
    let t5 = 0.8258 + 0.000_794 * dh_in_btu_lb;

    let q_btu_h_ft2 = 1.0e6 * t1 * t2 * t3 * t4 * t5 / input.axial_flux_factor;
    let q_w_m2 = q_btu_h_ft2 * BTU_H_FT2_TO_W_M2;
    if !q_w_m2.is_finite() || q_w_m2 <= 0.0 {
        return Err(ThError::InvalidInput(
            "w3_chf_w_m2 produced non-finite or non-positive CHF".to_string(),
        ));
    }
    Ok(q_w_m2)
}

/// Computes Departure from Nucleate Boiling Ratio `DNBR = q''_chf / q''_local`.
///
/// # Errors
/// Returns `ThError::InvalidInput` if either flux is non-finite or `<= 0`.
#[inline]
pub fn compute_dnbr(q_chf_w_m2: f64, q_local_w_m2: f64) -> Result<f64, ThError> {
    require_pos("q_chf_w_m2", q_chf_w_m2)?;
    require_pos("q_local_w_m2", q_local_w_m2)?;
    let dnbr = q_chf_w_m2 / q_local_w_m2;
    if !dnbr.is_finite() {
        return Err(ThError::InvalidInput(
            "compute_dnbr produced non-finite ratio".to_string(),
        ));
    }
    Ok(dnbr)
}

/// Internal Friedel (1979) multiplier evaluation.
fn friedel_multiplier(input: &TwoPhaseFrictionInput) -> f64 {
    let darcy_friction = |re: f64| {
        if re <= 2000.0 {
            64.0 / re
        } else {
            0.3164 / re.powf(0.25)
        }
    };
    let re_lo = input.mass_flux_kg_m2s * input.d_h_m / input.mu_l;
    let re_vo = input.mass_flux_kg_m2s * input.d_h_m / input.mu_v;
    let f_lo = darcy_friction(re_lo);
    let f_vo = darcy_friction(re_vo);

    let x = input.x;
    let e_term =
        (1.0 - x) * (1.0 - x) + x * x * (input.rho_l * f_vo) / (input.rho_v * f_lo);
    let f_term = x.powf(0.78) * (1.0 - x).powf(0.224);
    let mu_diff = (1.0 - input.mu_v / input.mu_l).max(0.0);
    let h_term = (input.rho_l / input.rho_v).powf(0.91)
        * (input.mu_v / input.mu_l).powf(0.19)
        * mu_diff.powf(0.7);
    let rho_h = 1.0 / (x / input.rho_v + (1.0 - x) / input.rho_l);
    let fr_h = (input.mass_flux_kg_m2s * input.mass_flux_kg_m2s)
        / (GRAVITY_G0 * input.d_h_m * rho_h * rho_h);
    let we_h = (input.mass_flux_kg_m2s * input.mass_flux_kg_m2s * input.d_h_m)
        / (input.sigma_n_m * rho_h);

    e_term + 3.24 * f_term * h_term / (fr_h.powf(0.045) * we_h.powf(0.035))
}

#[inline]
fn require_pos(name: &str, v: f64) -> Result<(), ThError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "{name} must be finite and > 0, got {v}"
        )));
    }
    Ok(())
}

#[inline]
fn require_non_neg(name: &str, v: f64) -> Result<(), ThError> {
    if !v.is_finite() || v < 0.0 {
        return Err(ThError::InvalidInput(format!(
            "{name} must be finite and >= 0, got {v}"
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_and_drift_flux_void_fraction() -> Result<(), ThError> {
        let x_eq = equilibrium_quality(1.5e6, 1.4e6, 1.0e6)?;
        assert!((x_eq - 0.1).abs() < 1.0e-12);
        assert!(equilibrium_quality(1.5e6, 1.4e6, 0.0).is_err());

        let mut sz = SahaZuberInput {
            x_eq: -0.05,
            q_flux_w_m2: 1.0e6,
            d_h_m: 0.012,
            mass_flux_kg_m2s: 3_500.0,
            cp_l_j_kgk: 5_400.0,
            k_l_w_mk: 0.55,
            h_fg_j_kg: 1.0e6,
        };
        let x_d = saha_zuber_nvg_quality(
            sz.q_flux_w_m2,
            sz.d_h_m,
            sz.mass_flux_kg_m2s,
            sz.cp_l_j_kgk,
            sz.k_l_w_mk,
            sz.h_fg_j_kg,
        )?;
        assert!(x_d < 0.0);
        sz.x_eq = x_d - 0.02;
        assert!(saha_zuber_subcooled_quality(&sz)?.abs() < 1.0e-15);
        sz.x_eq = 0.2;
        let x_flow = saha_zuber_subcooled_quality(&sz)?;
        assert!(x_flow > 0.2 && x_flow < 1.0, "x_flow={x_flow}");

        let alpha = drift_flux_void_fraction(0.1, 600.0, 100.0, 1.13, 0.2, 5.0)?;
        assert!(alpha > 0.1 && alpha < 0.5, "alpha={alpha}");
        assert!(
            drift_flux_void_fraction(0.0, 600.0, 100.0, 1.13, 0.2, 5.0)?.abs() < 1.0e-15
        );
        assert!(
            (drift_flux_void_fraction(1.0, 600.0, 100.0, 1.13, 0.2, 5.0)? - 1.0).abs()
                < 1.0e-15
        );
        Ok(())
    }

    #[test]
    fn multipliers_boiling_htc_and_w3_dnbr() -> Result<(), ThError> {
        let fric = TwoPhaseFrictionInput {
            x: 0.15,
            rho_l: 600.0,
            rho_v: 100.0,
            mu_l: 7.0e-5,
            mu_v: 2.0e-5,
            mass_flux_kg_m2s: 3_500.0,
            d_h_m: 0.012,
            sigma_n_m: 0.004,
        };
        for model in [
            TwoPhaseMultiplierModel::Homogeneous,
            TwoPhaseMultiplierModel::LockhartMartinelli,
            TwoPhaseMultiplierModel::Friedel,
        ] {
            let phi2 = two_phase_friction_multiplier(model, &fric)?;
            assert!(phi2 > 1.0 && phi2.is_finite(), "{model:?}: phi2={phi2}");
        }

        let chen = ChenBoilingInput {
            d_h_m: 0.012,
            mass_flux_kg_m2s: 3_500.0,
            x: 0.05,
            rho_l: 600.0,
            rho_v: 100.0,
            mu_l: 7.0e-5,
            mu_v: 2.0e-5,
            k_l: 0.55,
            cp_l: 5_400.0,
            sigma_n_m: 0.004,
            h_fg_j_kg: 1.0e6,
            delta_t_sat_k: 8.0,
            delta_p_sat_pa: 1.2e5,
        };
        let h_chen = chen_boiling_htc(&chen)?;
        assert!(h_chen > 1.0e4 && h_chen.is_finite(), "h_chen={h_chen}");
        let h_thom = thom_boiling_htc(8.0, 15.5e6)?;
        assert!(h_thom > 1.0e4 && h_thom.is_finite(), "h_thom={h_thom}");

        let w3 = W3ChfInput {
            p_pa: 15.5e6,
            mass_flux_kg_m2s: 3_500.0,
            x_eq: 0.05,
            d_e_m: 0.012,
            h_in_subcooling_j_kg: 2.0e5,
            axial_flux_factor: 1.0,
        };
        let chf = w3_chf_w_m2(&w3)?;
        assert!(chf > 1.0e6 && chf < 4.0e6, "chf={chf}");
        let dnbr = compute_dnbr(chf, 8.0e5)?;
        assert!(dnbr > 1.3, "dnbr={dnbr}");

        // Fail-closed validation checks
        assert!(drift_flux_void_fraction(1.2, 600.0, 100.0, 1.1, 0.2, 5.0).is_err());
        assert!(thom_boiling_htc(-1.0, 15.5e6).is_err());
        assert!(w3_chf_w_m2(&W3ChfInput { p_pa: 2.0e6, ..w3 }).is_err());
        assert!(compute_dnbr(chf, 0.0).is_err());
        Ok(())
    }
}
