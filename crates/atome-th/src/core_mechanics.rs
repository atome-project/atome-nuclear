// SPDX-License-Identifier: MIT

//! 3D core flowering, thermal-gradient assembly bowing with ACLP/TLP contact pads,
//! and CRDL differential expansion reactivity feedback.
//!
//! # Mechanics & Contact Model
//! - **Diagrid flowering:** uniform radial base expansion `alpha_diagrid * (T_in - T_ref)`
//!   shifts every assembly foot radially outward.
//! - **Cantilevered thermal bowing:** each wrapper duct bends under its transverse temperature
//!   gradient with curvature `kappa = alpha_duct * grad(T)` (`w_free(z) = -0.5 * kappa * z^2`),
//!   restrained radially at the above-core (ACLP) and top (TLP) load-pad elevations with
//!   proportional midplane coupling.
//! - **Verified load-pad contact:** Signorini normal penalty pressure, Coulomb tangential
//!   friction return-mapping, and solid + gas thermal contact conductance delegate directly to
//!   the Creusot-verified continuum primitives in `atome_kernel::continuum` (contract `C57`).
//! - **CRDL differential insertion:** compares hot upper-plenum driveline elongation against
//!   inlet-driven vessel elongation to compute net absorber insertion and reactivity feedback.

use crate::ThError;
use atome_kernel::cast::usize_to_f64;
use atome_kernel::continuum::{
    coulomb_friction_clamp, signorini_penalty_pressure, thermal_contact_conductance,
};

// - structures section                                                               - //

/// Structural, contact-pad, and reactivity configuration for 3D core mechanics.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMechanicsConfig {
    /// Reference isothermal core temperature `[K]`.
    pub t_ref_k: f64,
    /// Diagrid linear thermal expansion coefficient `[K^-1]`.
    pub alpha_diagrid_k_inv: f64,
    /// Hexagonal wrapper-duct linear thermal expansion coefficient `[K^-1]`.
    pub alpha_duct_k_inv: f64,
    /// Control-rod driveline (CRDL) linear thermal expansion coefficient `[K^-1]`.
    pub alpha_crdl_k_inv: f64,
    /// Reactor vessel vertical linear thermal expansion coefficient `[K^-1]`.
    pub alpha_vessel_k_inv: f64,
    /// Active core midplane elevation above diagrid `[m]`.
    pub l_active_mid_m: f64,
    /// Above-core load-pad (ACLP) elevation above diagrid `[m]`.
    pub l_aclp_m: f64,
    /// Top load-pad (TLP) elevation above diagrid `[m]`.
    pub l_tlp_m: f64,
    /// Control-rod driveline expansion length `[m]`.
    pub l_crdl_m: f64,
    /// Reactor vessel vertical expansion length `[m]`.
    pub l_vessel_m: f64,
    /// Wrapper-duct Young's modulus `E` `[Pa]` (`> 0`).
    pub duct_young_modulus_pa: f64,
    /// Wrapper-duct second moment of area `I` `[m^4]` (`> 0`).
    pub duct_second_moment_m4: f64,
    /// Normal Signorini penalty contact stiffness `k_normal` `[Pa/m]` (`> 0`).
    pub k_pad_normal_pa_m: f64,
    /// Load-pad contact face area `[m^2]` (`> 0`).
    pub pad_contact_area_m2: f64,
    /// Isotropic Coulomb friction coefficient `mu` (`>= 0`).
    pub pad_friction_mu: f64,
    /// Solid constriction heat-transfer coefficient slope `[W/(m^2*K*Pa)]` (`>= 0`).
    pub pad_h_solid_coeff: f64,
    /// Inter-wrapper fluid/gas thermal conductivity `[W/(m*K)]` (`>= 0`).
    pub pad_k_gas_w_mk: f64,
    /// Combined contact-surface RMS roughness `[m]` (`> 0`).
    pub pad_roughness_m: f64,
    /// Radial expansion reactivity coefficient `[pcm / unit strain]` (negative for SFR).
    pub radial_reactivity_coeff_pcm: f64,
    /// Control-rod differential worth `[pcm / cm]` (negative for downward insertion).
    pub crdl_reactivity_coeff_pcm_per_cm: f64,
}

impl CoreMechanicsConfig {
    // constructors
    /// Representative SFR core-mechanics and load-pad contact configuration.
    #[must_use]
    pub fn sfr_reference() -> Self {
        Self {
            t_ref_k: 668.15,
            alpha_diagrid_k_inv: 1.86e-5,
            alpha_duct_k_inv: 1.92e-5,
            alpha_crdl_k_inv: 1.92e-5,
            alpha_vessel_k_inv: 1.86e-5,
            l_active_mid_m: 1.5,
            l_aclp_m: 2.2,
            l_tlp_m: 3.6,
            l_crdl_m: 6.0,
            l_vessel_m: 8.0,
            duct_young_modulus_pa: 1.6e11,
            duct_second_moment_m4: 3.2e-5,
            k_pad_normal_pa_m: 1.0e11,
            pad_contact_area_m2: 3.0e-3,
            pad_friction_mu: 0.35,
            pad_h_solid_coeff: 2.5e-4,
            pad_k_gas_w_mk: 65.0,
            pad_roughness_m: 5.0e-6,
            radial_reactivity_coeff_pcm: -1.0e5,
            crdl_reactivity_coeff_pcm_per_cm: -15.0,
        }
    }

    // functions
    /// Validates geometry, stiffness, and contact parameters.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if any parameter is non-finite or outside physical bounds.
    pub fn validate(&self) -> Result<(), ThError> {
        let pos = [
            self.t_ref_k,
            self.l_active_mid_m,
            self.l_aclp_m,
            self.l_tlp_m,
            self.l_crdl_m,
            self.l_vessel_m,
            self.duct_young_modulus_pa,
            self.duct_second_moment_m4,
            self.k_pad_normal_pa_m,
            self.pad_contact_area_m2,
            self.pad_roughness_m,
        ];
        if pos.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(ThError::InvalidInput(
                "core mechanics lengths, stiffness, area, and roughness must be finite and > 0"
                    .to_string(),
            ));
        }
        let non_neg = [
            self.alpha_diagrid_k_inv,
            self.alpha_duct_k_inv,
            self.alpha_crdl_k_inv,
            self.alpha_vessel_k_inv,
            self.pad_friction_mu,
            self.pad_h_solid_coeff,
            self.pad_k_gas_w_mk,
        ];
        if non_neg.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(ThError::InvalidInput(
                "core mechanics thermal expansion and friction parameters must be finite and >= 0"
                    .to_string(),
            ));
        }
        if !self.radial_reactivity_coeff_pcm.is_finite()
            || !self.crdl_reactivity_coeff_pcm_per_cm.is_finite()
        {
            return Err(ThError::InvalidInput(
                "core mechanics reactivity coefficients must be finite".to_string(),
            ));
        }
        Ok(())
    }
}

/// Per-assembly thermal-gradient and load-pad input data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssemblyBowInput {
    /// Assembly identifier index.
    pub assembly_id: usize,
    /// Cold `(x, y)` coordinates relative to core centerline `[m]`.
    pub radial_pos_m: [f64; 2],
    /// Transverse duct temperature gradient `(dT/dx, dT/dy)` `[K/m]`.
    pub delta_t_grad_k_per_m: [f64; 2],
    /// Cold inter-assembly radial clearance at ACLP `[m]` (`>= 0`).
    pub aclp_initial_gap_m: f64,
    /// Cold inter-assembly radial clearance at TLP `[m]` (`>= 0`).
    pub tlp_initial_gap_m: f64,
    /// Trial tangential friction traction `(t_x, t_y)` `[Pa]` at contact pads.
    pub pad_trial_traction_pa: [f64; 2],
}

/// Contact-mechanics response at a single load-pad plane (ACLP or TLP).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadContactState {
    /// Signed radial gap `[m]` (`> 0` open, `< 0` penetration).
    pub gap_m: f64,
    /// Signorini normal penalty contact pressure `[Pa]`.
    pub normal_pressure_pa: f64,
    /// Normal contact force `p_normal * pad_contact_area` `[N]`.
    pub normal_force_n: f64,
    /// Coulomb-clamped tangential friction traction `[Pa]`.
    pub tangential_traction_pa: [f64; 2],
    /// `true` when the pad slips (`||t_trial|| > mu * p_normal`).
    pub is_sliding: bool,
    /// Combined solid + gas thermal contact conductance `[W/(m^2*K)]`.
    pub thermal_conductance_w_m2k: f64,
}

/// Computed bowing, flowering, and load-pad contact response for one fuel assembly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssemblyBowResult {
    /// Assembly identifier index.
    pub assembly_id: usize,
    /// Thermal bending curvature `alpha_duct * grad(T)` `[m^-1]`.
    pub bow_curvature_m_inv: [f64; 2],
    /// Radial base shift caused by diagrid thermal expansion `[m]`.
    pub diagrid_shift_m: [f64; 2],
    /// Unrestrained Euler–Bernoulli tip deflection at TLP `[m]`.
    pub free_tip_deflection_m: [f64; 2],
    /// Restrained deflection at active core midplane `[m]`.
    pub active_mid_deflection_m: [f64; 2],
    /// Restrained deflection at ACLP elevation `[m]`.
    pub aclp_deflection_m: [f64; 2],
    /// Restrained deflection at TLP elevation `[m]`.
    pub tlp_deflection_m: [f64; 2],
    /// ACLP contact-pad mechanics state.
    pub aclp_contact: PadContactState,
    /// TLP contact-pad mechanics state.
    pub tlp_contact: PadContactState,
}

/// Full-core mechanical state supplied to [`evaluate_core_mechanics`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMechanicsState {
    /// Diagrid and vessel driving inlet coolant temperature `[K]`.
    pub t_inlet_k: f64,
    /// Upper-plenum / CRDL driving outlet coolant temperature `[K]`.
    pub t_outlet_k: f64,
    /// Assembly thermal-gradient and gap definitions.
    pub assemblies: Vec<AssemblyBowInput>,
}

/// Integrated core-mechanics displacements, contact extrema, and reactivity feedback.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMechanicsFeedback {
    /// Uniform diagrid radial thermal strain `alpha_diagrid * (T_in - T_ref)`.
    pub diagrid_radial_strain: f64,
    /// Effective radial strain combining diagrid expansion and mean midplane bowing.
    pub effective_radial_strain: f64,
    /// Relative CRDL downward insertion shift `[cm]` (`> 0` inserts absorber downward).
    pub crdl_insertion_cm: f64,
    /// Reactivity feedback from radial flowering `[pcm]`.
    pub radial_reactivity_pcm: f64,
    /// Reactivity feedback from differential CRDL/vessel expansion `[pcm]`.
    pub crdl_reactivity_pcm: f64,
    /// Total mechanical reactivity feedback `[pcm]`.
    pub total_reactivity_pcm: f64,
    /// Maximum ACLP normal contact pressure across all assemblies `[Pa]`.
    pub max_aclp_pressure_pa: f64,
    /// Maximum TLP normal contact pressure across all assemblies `[Pa]`.
    pub max_tlp_pressure_pa: f64,
    /// Per-assembly bowing and load-pad contact results.
    pub assembly_results: Vec<AssemblyBowResult>,
}

// - functions section                                                                - //

/// Evaluates 3D diagrid flowering, Euler–Bernoulli thermal bowing with ACLP/TLP contact pads,
/// and differential CRDL reactivity feedback.
///
/// # Errors
/// Returns `ThError::InvalidInput` if any configuration or assembly input is non-finite or
/// violates `atome_kernel::continuum` contact primitive preconditions.
///
/// # Examples
///
/// ```
/// use atome_th::{
///     AssemblyBowInput, CoreMechanicsConfig, CoreMechanicsState, evaluate_core_mechanics,
/// };
///
/// let cfg = CoreMechanicsConfig::sfr_reference();
/// let state = CoreMechanicsState {
///     t_inlet_k: 688.15,
///     t_outlet_k: 848.15,
///     assemblies: vec![AssemblyBowInput {
///         assembly_id: 0,
///         radial_pos_m: [1.0, 0.0],
///         delta_t_grad_k_per_m: [-400.0, 0.0],
///         aclp_initial_gap_m: 1.0e-3,
///         tlp_initial_gap_m: 2.0e-3,
///         pad_trial_traction_pa: [5.0e5, 0.0],
///     }],
/// };
/// let fb = evaluate_core_mechanics(&cfg, &state)?;
/// assert!(fb.diagrid_radial_strain > 0.0);
/// assert!(fb.total_reactivity_pcm < 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate_core_mechanics(
    cfg: &CoreMechanicsConfig,
    state: &CoreMechanicsState,
) -> Result<CoreMechanicsFeedback, ThError> {
    cfg.validate()?;
    if !state.t_inlet_k.is_finite() || !state.t_outlet_k.is_finite() {
        return Err(ThError::InvalidInput(
            "core mechanics inlet and outlet temperatures must be finite".to_string(),
        ));
    }

    let dt_in = state.t_inlet_k - cfg.t_ref_k;
    let dt_out = state.t_outlet_k - cfg.t_ref_k;
    let diagrid_radial_strain = cfg.alpha_diagrid_k_inv * dt_in;

    let mut assembly_results = Vec::with_capacity(state.assemblies.len());
    let mut bow_strain_sum = 0.0_f64;
    let mut bow_strain_count = 0_usize;
    let mut max_aclp_pressure_pa = 0.0_f64;
    let mut max_tlp_pressure_pa = 0.0_f64;

    for asm in &state.assemblies {
        let res = evaluate_single_assembly(cfg, diagrid_radial_strain, asm)?;
        let r = asm.radial_pos_m[0].hypot(asm.radial_pos_m[1]);
        if r > 1.0e-9 {
            let ur = [asm.radial_pos_m[0] / r, asm.radial_pos_m[1] / r];
            let w_mid_r = res.active_mid_deflection_m[0] * ur[0]
                + res.active_mid_deflection_m[1] * ur[1];
            bow_strain_sum += w_mid_r / r;
            bow_strain_count += 1;
        }
        max_aclp_pressure_pa =
            max_aclp_pressure_pa.max(res.aclp_contact.normal_pressure_pa);
        max_tlp_pressure_pa = max_tlp_pressure_pa.max(res.tlp_contact.normal_pressure_pa);
        assembly_results.push(res);
    }

    let bow_radial_strain = if bow_strain_count > 0 {
        bow_strain_sum / usize_to_f64(bow_strain_count)
    } else {
        0.0
    };
    let effective_radial_strain = diagrid_radial_strain + bow_radial_strain;

    // Positive crdl_insertion_cm corresponds to downward rod insertion relative to vessel.
    let crdl_insertion_cm = 100.0
        * (cfg.l_crdl_m * cfg.alpha_crdl_k_inv * dt_out
            - cfg.l_vessel_m * cfg.alpha_vessel_k_inv * dt_in);

    let radial_reactivity_pcm = cfg.radial_reactivity_coeff_pcm * effective_radial_strain;
    let crdl_reactivity_pcm = cfg.crdl_reactivity_coeff_pcm_per_cm * crdl_insertion_cm;
    let total_reactivity_pcm = radial_reactivity_pcm + crdl_reactivity_pcm;

    Ok(CoreMechanicsFeedback {
        diagrid_radial_strain,
        effective_radial_strain,
        crdl_insertion_cm,
        radial_reactivity_pcm,
        crdl_reactivity_pcm,
        total_reactivity_pcm,
        max_aclp_pressure_pa,
        max_tlp_pressure_pa,
        assembly_results,
    })
}

/// Evaluates Euler–Bernoulli thermal bowing and ACLP/TLP pad contact for one assembly.
fn evaluate_single_assembly(
    cfg: &CoreMechanicsConfig,
    diagrid_radial_strain: f64,
    asm: &AssemblyBowInput,
) -> Result<AssemblyBowResult, ThError> {
    if asm.radial_pos_m.iter().any(|v| !v.is_finite())
        || asm.delta_t_grad_k_per_m.iter().any(|v| !v.is_finite())
        || asm.pad_trial_traction_pa.iter().any(|v| !v.is_finite())
        || !asm.aclp_initial_gap_m.is_finite()
        || asm.aclp_initial_gap_m < 0.0
        || !asm.tlp_initial_gap_m.is_finite()
        || asm.tlp_initial_gap_m < 0.0
    {
        return Err(ThError::InvalidInput(format!(
            "assembly {} has non-finite or negative bowing/gap input",
            asm.assembly_id
        )));
    }

    let kappa = [
        cfg.alpha_duct_k_inv * asm.delta_t_grad_k_per_m[0],
        cfg.alpha_duct_k_inv * asm.delta_t_grad_k_per_m[1],
    ];
    let diagrid_shift_m = [
        diagrid_radial_strain * asm.radial_pos_m[0],
        diagrid_radial_strain * asm.radial_pos_m[1],
    ];

    // Free cantilever deflection under uniform transverse temperature gradient: w'' = -kappa.
    let w_free = |z: f64| [-0.5 * kappa[0] * z * z, -0.5 * kappa[1] * z * z];
    let w_mid_free = w_free(cfg.l_active_mid_m);
    let w_aclp_free = w_free(cfg.l_aclp_m);
    let w_tlp_free = w_free(cfg.l_tlp_m);

    let r = asm.radial_pos_m[0].hypot(asm.radial_pos_m[1]);
    let u_r = if r > 1.0e-9 {
        [asm.radial_pos_m[0] / r, asm.radial_pos_m[1] / r]
    } else {
        // Center assembly: orient outward normal along its bowing direction.
        let tip_norm = w_tlp_free[0].hypot(w_tlp_free[1]);
        if tip_norm > 0.0 {
            [w_tlp_free[0] / tip_norm, w_tlp_free[1] / tip_norm]
        } else {
            [1.0, 0.0]
        }
    };

    let (aclp_deflection_m, aclp_contact) = resolve_pad_plane(
        cfg,
        cfg.l_aclp_m,
        w_aclp_free,
        u_r,
        asm.aclp_initial_gap_m,
        asm.pad_trial_traction_pa,
    )?;
    let (tlp_deflection_m, tlp_contact) = resolve_pad_plane(
        cfg,
        cfg.l_tlp_m,
        w_tlp_free,
        u_r,
        asm.tlp_initial_gap_m,
        asm.pad_trial_traction_pa,
    )?;

    // Account for inward restraint ratio at midplane proportional to ACLP constraint.
    let aclp_free_r = w_aclp_free[0] * u_r[0] + w_aclp_free[1] * u_r[1];
    let aclp_res_r = aclp_deflection_m[0] * u_r[0] + aclp_deflection_m[1] * u_r[1];
    let mid_correction = if aclp_free_r > 0.0 {
        (aclp_res_r - aclp_free_r) * (cfg.l_active_mid_m / cfg.l_aclp_m).powi(2)
    } else {
        0.0
    };
    let active_mid_deflection_m = [
        w_mid_free[0] + mid_correction * u_r[0],
        w_mid_free[1] + mid_correction * u_r[1],
    ];

    Ok(AssemblyBowResult {
        assembly_id: asm.assembly_id,
        bow_curvature_m_inv: kappa,
        diagrid_shift_m,
        free_tip_deflection_m: w_tlp_free,
        active_mid_deflection_m,
        aclp_deflection_m,
        tlp_deflection_m,
        aclp_contact,
        tlp_contact,
    })
}

/// Resolves exact beam-plus-penalty Signorini equilibrium, Coulomb clamp, and thermal conductance.
#[inline]
fn resolve_pad_plane(
    cfg: &CoreMechanicsConfig,
    z_pad_m: f64,
    w_free: [f64; 2],
    u_r: [f64; 2],
    initial_gap_m: f64,
    t_trial_pa: [f64; 2],
) -> Result<([f64; 2], PadContactState), ThError> {
    let w_free_r = w_free[0] * u_r[0] + w_free[1] * u_r[1];
    let k_beam =
        3.0 * cfg.duct_young_modulus_pa * cfg.duct_second_moment_m4 / z_pad_m.powi(3);
    let k_pen = cfg.k_pad_normal_pa_m * cfg.pad_contact_area_m2;

    let (w_r, gap_m) = if w_free_r > initial_gap_m {
        let penetration = (w_free_r - initial_gap_m) * (k_beam / (k_beam + k_pen));
        (initial_gap_m + penetration, -penetration)
    } else {
        (w_free_r, initial_gap_m - w_free_r)
    };

    let normal_pressure_pa = signorini_penalty_pressure(gap_m, cfg.k_pad_normal_pa_m)?;
    let (tangential_traction_pa, is_sliding) =
        coulomb_friction_clamp(t_trial_pa, cfg.pad_friction_mu, normal_pressure_pa)?;
    let thermal_conductance_w_m2k = thermal_contact_conductance(
        normal_pressure_pa,
        gap_m,
        cfg.pad_h_solid_coeff,
        cfg.pad_k_gas_w_mk,
        cfg.pad_roughness_m,
    )?;

    let dw_r = w_r - w_free_r;
    let deflection_m = [w_free[0] + dw_r * u_r[0], w_free[1] + dw_r * u_r[1]];

    Ok((
        deflection_m,
        PadContactState {
            gap_m,
            normal_pressure_pa,
            normal_force_n: normal_pressure_pa * cfg.pad_contact_area_m2,
            tangential_traction_pa,
            is_sliding,
            thermal_conductance_w_m2k,
        },
    ))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isothermal_zero_feedback_and_contact_flowering() -> Result<(), ThError> {
        let cfg = CoreMechanicsConfig::sfr_reference();
        let zero_state = CoreMechanicsState {
            t_inlet_k: cfg.t_ref_k,
            t_outlet_k: cfg.t_ref_k,
            assemblies: vec![AssemblyBowInput {
                assembly_id: 0,
                radial_pos_m: [1.0, 0.0],
                delta_t_grad_k_per_m: [0.0, 0.0],
                aclp_initial_gap_m: 1.0e-3,
                tlp_initial_gap_m: 2.0e-3,
                pad_trial_traction_pa: [1.0e5, 0.0],
            }],
        };
        let z = evaluate_core_mechanics(&cfg, &zero_state)?;
        assert!(z.diagrid_radial_strain.abs() < 1.0e-15);
        assert!(z.total_reactivity_pcm.abs() < 1.0e-15);
        assert!(z.max_aclp_pressure_pa.abs() < 1.0e-15);
        assert!(z.assembly_results[0].aclp_contact.is_sliding);

        // Hotter core center -> negative dT/dr -> outward flowering + load-pad contact.
        let hot_state = CoreMechanicsState {
            t_inlet_k: cfg.t_ref_k + 25.0,
            t_outlet_k: cfg.t_ref_k + 180.0,
            assemblies: vec![AssemblyBowInput {
                assembly_id: 1,
                radial_pos_m: [1.2, 0.0],
                delta_t_grad_k_per_m: [-2_000.0, 0.0],
                aclp_initial_gap_m: 5.0e-4,
                tlp_initial_gap_m: 1.0e-3,
                pad_trial_traction_pa: [1.0e8, 0.0],
            }],
        };
        let h = evaluate_core_mechanics(&cfg, &hot_state)?;
        assert!(h.diagrid_radial_strain > 0.0);
        assert!(h.effective_radial_strain > h.diagrid_radial_strain);
        assert!(h.crdl_insertion_cm > 0.0);
        assert!(h.radial_reactivity_pcm < 0.0);
        assert!(h.crdl_reactivity_pcm < 0.0);
        assert!(h.max_aclp_pressure_pa > 0.0);
        assert!(h.max_tlp_pressure_pa > 0.0);
        let pad = h.assembly_results[0].tlp_contact;
        assert!(pad.gap_m < 0.0);
        assert!(pad.normal_force_n > 0.0);
        assert!(pad.thermal_conductance_w_m2k > 0.0);
        let t_norm = pad.tangential_traction_pa[0].hypot(pad.tangential_traction_pa[1]);
        assert!(t_norm <= cfg.pad_friction_mu * pad.normal_pressure_pa * (1.0 + 1.0e-12));
        Ok(())
    }

    #[test]
    fn fail_closed_invalid_core_mechanics_inputs() {
        let cfg = CoreMechanicsConfig::sfr_reference();
        let bad_state = CoreMechanicsState {
            t_inlet_k: f64::NAN,
            t_outlet_k: cfg.t_ref_k,
            assemblies: Vec::new(),
        };
        assert!(evaluate_core_mechanics(&cfg, &bad_state).is_err());
        let bad_gap = CoreMechanicsState {
            t_inlet_k: cfg.t_ref_k,
            t_outlet_k: cfg.t_ref_k,
            assemblies: vec![AssemblyBowInput {
                assembly_id: 0,
                radial_pos_m: [1.0, 0.0],
                delta_t_grad_k_per_m: [0.0, 0.0],
                aclp_initial_gap_m: -1.0e-4,
                tlp_initial_gap_m: 1.0e-3,
                pad_trial_traction_pa: [0.0, 0.0],
            }],
        };
        assert!(evaluate_core_mechanics(&cfg, &bad_gap).is_err());
    }
}
