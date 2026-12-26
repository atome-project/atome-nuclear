// SPDX-License-Identifier: MIT

//! Coupled primary and secondary plant-loop thermal-hydraulics with ULOF natural circulation.
//!
//! Solves a 7-node closed-loop energy system (4 primary nodes: core, hot leg, IHX/SG primary,
//! cold leg; 3 secondary nodes: IHX/SG secondary, secondary hot leg, heat sink) coupled
//! implicitly via backward Euler so internal advection and heat-exchanger fluxes telescope
//! identically to zero, achieving `< 1e-12` relative energy balance error per step and
//! cumulatively. Primary loop momentum balances pump coastdown head (`tau_pump`) and
//! buoyancy-driven natural circulation (`-sum rho_i * g * dz_i`) against laminar + quadratic
//! loop pressure losses.
//!
//! # Solver Structure & Performance Invariants
//! [`PlantLoopSolver::step`] hoists invariant time-step thermal capacities (`cap_p`, `cap_s`),
//! constant RHS terms (`base_rhs`), and loop inertia slope outside the coupled momentum–energy
//! Picard loop. Each Picard iteration solves the 1D implicit momentum ODE via scalar
//! Newton–Raphson and the dense 7x7 backward-Euler energy system directly on stack arrays
//! (zero heap allocations per step).

use crate::ThError;
use crate::channel::GRAVITY_G0;

// - constants section                                                                - //

/// Number of primary-loop fluid control volumes (core, hot leg, IHX primary, cold leg).
pub const N_PRIMARY_NODES: usize = 4;
/// Number of secondary-loop fluid control volumes (IHX secondary, hot leg, heat sink).
pub const N_SECONDARY_NODES: usize = 3;
/// Total coupled fluid nodes in the 7x7 implicit energy solve.
const N_TOTAL_NODES: usize = N_PRIMARY_NODES + N_SECONDARY_NODES;

// - structures section                                                               - //

/// Physical parameters for coupled primary/secondary cooling loops.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantLoopConfig {
    /// Primary node fluid masses `[kg]` (`[core, hot_leg, ihx_pri, cold_leg]`).
    pub primary_mass_kg: [f64; N_PRIMARY_NODES],
    /// Secondary node fluid masses `[kg]` (`[ihx_sec, sec_hot_leg, heat_sink]`).
    pub secondary_mass_kg: [f64; N_SECONDARY_NODES],
    /// Primary elevation changes `dz_i` `[m]` along flow direction (must sum to `0.0`).
    pub primary_dz_m: [f64; N_PRIMARY_NODES],
    /// Effective primary coolant specific heat `c_{p,p}` `[J/(kg*K)]`.
    pub cp_primary_j_kgk: f64,
    /// Effective secondary coolant specific heat `c_{p,s}` `[J/(kg*K)]`.
    pub cp_secondary_j_kgk: f64,
    /// Reference primary fluid density `rho_0` `[kg/m^3]` at `t_ref_k`.
    pub rho_ref_kg_m3: f64,
    /// Reference temperature `[K]` for Boussinesq/linear thermal expansion density.
    pub t_ref_k: f64,
    /// Volumetric thermal expansion coefficient `beta` `[K^-1]` (`> 0`).
    pub beta_k_inv: f64,
    /// Intermediate heat exchanger / steam generator conductance `UA_ihx` `[W/K]`.
    pub ua_ihx_w_k: f64,
    /// Ultimate heat sink conductance `UA_sink` `[W/K]`.
    pub ua_sink_w_k: f64,
    /// Nominal primary pump head `[Pa]` (`>= 0`).
    pub dp_pump_nom_pa: f64,
    /// Primary pump flywheel coastdown halving time `tau_pump` `[s]` (`> 0`).
    pub tau_pump_s: f64,
    /// Primary loop inertia coefficient `sum(L_i / A_i)` `[m^-1]` (`> 0`).
    pub inertia_l_over_a_m_inv: f64,
    /// Primary loop linear (laminar) resistance `[Pa*s/kg]` (`>= 0`).
    pub k_laminar_pa_s_kg: f64,
    /// Primary loop quadratic (turbulent + form) resistance `[Pa*s^2/kg^2]` (`> 0`).
    pub k_quad_pa_s2_kg2: f64,
    /// Fixed secondary-loop mass flow rate `[kg/s]` (`> 0`).
    pub mdot_secondary_kg_s: f64,
}

impl PlantLoopConfig {
    // constructors
    /// Representative pool-type SFR primary + secondary loop configuration (~1000 `MWth`).
    #[must_use]
    pub fn sfr_reference() -> Self {
        Self {
            primary_mass_kg: [18_000.0, 28_000.0, 22_000.0, 42_000.0],
            secondary_mass_kg: [20_000.0, 24_000.0, 30_000.0],
            primary_dz_m: [1.2, 5.8, -2.5, -4.5],
            cp_primary_j_kgk: 1_265.0,
            cp_secondary_j_kgk: 1_265.0,
            rho_ref_kg_m3: 840.0,
            t_ref_k: 720.0,
            beta_k_inv: 2.8e-4,
            ua_ihx_w_k: 1.8e7,
            ua_sink_w_k: 1.8e7,
            dp_pump_nom_pa: 3.5e5,
            tau_pump_s: 15.0,
            inertia_l_over_a_m_inv: 25.0,
            k_laminar_pa_s_kg: 1.5,
            k_quad_pa_s2_kg2: 1.38e-2,
            mdot_secondary_kg_s: 4_800.0,
        }
    }

    // functions
    /// Validates all masses, elevation closure, transport coefficients, and hydraulic resistances.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if any parameter is non-finite, out of range, or if
    /// `primary_dz_m` fails to close to zero within `1e-9 m`.
    pub fn validate(&self) -> Result<(), ThError> {
        if self
            .primary_mass_kg
            .iter()
            .any(|&m| !m.is_finite() || m <= 0.0)
            || self
                .secondary_mass_kg
                .iter()
                .any(|&m| !m.is_finite() || m <= 0.0)
        {
            return Err(ThError::InvalidInput(
                "all loop node masses must be finite and > 0".to_string(),
            ));
        }
        let dz_sum: f64 = self.primary_dz_m.iter().sum();
        if !dz_sum.is_finite()
            || self.primary_dz_m.iter().any(|d| !d.is_finite())
            || dz_sum.abs() > 1.0e-9
        {
            return Err(ThError::InvalidInput(format!(
                "primary_dz_m must be finite and close to 0.0, got sum={dz_sum}"
            )));
        }
        let pos_fields = [
            self.cp_primary_j_kgk,
            self.cp_secondary_j_kgk,
            self.rho_ref_kg_m3,
            self.t_ref_k,
            self.beta_k_inv,
            self.tau_pump_s,
            self.inertia_l_over_a_m_inv,
            self.k_quad_pa_s2_kg2,
            self.mdot_secondary_kg_s,
        ];
        if pos_fields.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(ThError::InvalidInput(
                "loop thermal-hydraulic positive parameters must be finite and > 0"
                    .to_string(),
            ));
        }
        let non_neg_fields = [
            self.ua_ihx_w_k,
            self.ua_sink_w_k,
            self.dp_pump_nom_pa,
            self.k_laminar_pa_s_kg,
        ];
        if non_neg_fields.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(ThError::InvalidInput(
                "loop conductances, pump head, and laminar loss must be finite and >= 0"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Evaluates local primary coolant density `[kg/m^3]` used for buoyancy head.
    #[inline]
    #[must_use]
    pub fn primary_density(&self, t_k: f64) -> f64 {
        let rho = self.rho_ref_kg_m3 * (1.0 - self.beta_k_inv * (t_k - self.t_ref_k));
        rho.max(0.1 * self.rho_ref_kg_m3)
    }

    /// Computes primary buoyancy driving head `-sum rho_i * g * dz_i` `[Pa]`.
    #[inline]
    #[must_use]
    pub fn buoyancy_head_pa(&self, primary_t_k: &[f64; N_PRIMARY_NODES]) -> f64 {
        let mut hydro_dp = 0.0_f64;
        for (&t_i, &dz_i) in primary_t_k.iter().zip(&self.primary_dz_m) {
            hydro_dp += self.primary_density(t_i) * GRAVITY_G0 * dz_i;
        }
        -hydro_dp
    }

    /// Computes primary hydraulic pressure loss `(k_lam + k_quad * |mdot|) * mdot` `[Pa]`.
    #[inline]
    #[must_use]
    pub fn loop_friction_loss_pa(&self, mdot_kg_s: f64) -> f64 {
        self.k_laminar_pa_s_kg * mdot_kg_s
            + self.k_quad_pa_s2_kg2 * mdot_kg_s * mdot_kg_s.abs()
    }
}

/// Instantaneous coupled plant-loop state.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantLoopState {
    /// Simulation time `[s]`.
    pub time_s: f64,
    /// Elapsed time since primary pump trip `[s]` (`0.0` while pump is active).
    pub trip_elapsed_s: f64,
    /// Primary node temperatures `[K]` (`[core, hot_leg, ihx_pri, cold_leg]`).
    pub primary_t_k: [f64; N_PRIMARY_NODES],
    /// Secondary node temperatures `[K]` (`[ihx_sec, sec_hot_leg, heat_sink]`).
    pub secondary_t_k: [f64; N_SECONDARY_NODES],
    /// Primary mass flow rate `[kg/s]`.
    pub mdot_primary_kg_s: f64,
    /// Secondary mass flow rate `[kg/s]`.
    pub mdot_secondary_kg_s: f64,
    /// Initial total loop internal energy `[J]` at state creation.
    pub initial_energy_j: f64,
    /// Cumulative core thermal energy injected `[J]`.
    pub cumulative_q_in_j: f64,
    /// Cumulative heat-sink energy rejected `[J]`.
    pub cumulative_q_out_j: f64,
}

impl PlantLoopState {
    // constructors
    /// Constructs a new plant-loop state and records its exact baseline internal energy.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `cfg` is invalid or any initial value is non-finite.
    pub fn try_new(
        cfg: &PlantLoopConfig,
        primary_t_k: [f64; N_PRIMARY_NODES],
        secondary_t_k: [f64; N_SECONDARY_NODES],
        mdot_primary_kg_s: f64,
    ) -> Result<Self, ThError> {
        cfg.validate()?;
        if primary_t_k.iter().any(|v| !v.is_finite())
            || secondary_t_k.iter().any(|v| !v.is_finite())
            || !mdot_primary_kg_s.is_finite()
        {
            return Err(ThError::InvalidInput(
                "initial loop state values must be finite".to_string(),
            ));
        }
        let mut st = Self {
            time_s: 0.0,
            trip_elapsed_s: 0.0,
            primary_t_k,
            secondary_t_k,
            mdot_primary_kg_s,
            mdot_secondary_kg_s: cfg.mdot_secondary_kg_s,
            initial_energy_j: 0.0,
            cumulative_q_in_j: 0.0,
            cumulative_q_out_j: 0.0,
        };
        st.initial_energy_j = st.total_energy_j(cfg);
        Ok(st)
    }

    // functions
    /// Total fluid enthalpy inventory `sum M_i * c_p * T_i` `[J]` across both loops.
    #[inline]
    #[must_use]
    pub fn total_energy_j(&self, cfg: &PlantLoopConfig) -> f64 {
        let mut e = 0.0_f64;
        for (&m, &t) in cfg.primary_mass_kg.iter().zip(&self.primary_t_k) {
            e += m * cfg.cp_primary_j_kgk * t;
        }
        for (&m, &t) in cfg.secondary_mass_kg.iter().zip(&self.secondary_t_k) {
            e += m * cfg.cp_secondary_j_kgk * t;
        }
        e
    }

    /// Relative cumulative energy conservation error `|dE - (Q_in - Q_out)| / scale`.
    #[inline]
    #[must_use]
    pub fn cumulative_energy_rel_error(&self, cfg: &PlantLoopConfig) -> f64 {
        let d_e = self.total_energy_j(cfg) - self.initial_energy_j;
        let net_q = self.cumulative_q_in_j - self.cumulative_q_out_j;
        let scale = self
            .initial_energy_j
            .abs()
            .max(self.cumulative_q_in_j.abs())
            .max(self.cumulative_q_out_j.abs())
            .max(1.0);
        (d_e - net_q).abs() / scale
    }
}

/// Output metrics returned by one implicit coupled plant-loop step.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantLoopStepResult {
    /// Updated plant-loop state at `t + dt`.
    pub state: PlantLoopState,
    /// Core thermal power input `[W]`.
    pub q_core_w: f64,
    /// Intermediate heat exchanger power transfer `[W]` (primary -> secondary).
    pub q_ihx_w: f64,
    /// Ultimate heat sink power rejection `[W]`.
    pub q_sink_w: f64,
    /// Primary pump head at end of step `[Pa]`.
    pub dp_pump_pa: f64,
    /// Buoyancy natural-circulation driving head `[Pa]`.
    pub dp_buoyancy_pa: f64,
    /// Primary loop hydraulic pressure loss `[Pa]`.
    pub dp_loss_pa: f64,
    /// Single-step relative energy balance error.
    pub step_energy_rel_error: f64,
    /// Cumulative relative energy balance error from `t = 0`.
    pub cumulative_energy_rel_error: f64,
    /// Number of coupled momentum–energy Picard iterations executed.
    pub picard_iters: usize,
}

/// Conservative semi-implicit coupled primary/secondary plant-loop solver.
///
/// # Examples
///
/// ```
/// use atome_th::{PlantLoopConfig, PlantLoopSolver, PlantLoopState};
///
/// let cfg = PlantLoopConfig::sfr_reference();
/// let solver = PlantLoopSolver::try_new(cfg.clone())?;
/// let st = PlantLoopState::try_new(
///     &cfg,
///     [780.0, 815.0, 740.0, 675.0],
///     [710.0, 740.0, 640.0],
///     4_800.0,
/// )?;
/// let out = solver.step(&st, 1.0e9, 600.0, true, 0.1)?;
/// assert!(out.step_energy_rel_error < 1.0e-12);
/// assert!(out.cumulative_energy_rel_error < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PlantLoopSolver {
    /// Validated loop configuration.
    pub config: PlantLoopConfig,
    /// Relative Picard convergence tolerance for coupled flow and temperatures.
    pub picard_tol_rel: f64,
    /// Maximum Picard iterations per time step.
    pub max_picard_iters: usize,
}

impl PlantLoopSolver {
    // constructors
    /// Constructs a validated plant-loop solver with default `< 1e-12` Picard tolerance.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `config` fails validation.
    pub fn try_new(config: PlantLoopConfig) -> Result<Self, ThError> {
        config.validate()?;
        Ok(Self {
            config,
            picard_tol_rel: 1.0e-13,
            max_picard_iters: 32,
        })
    }

    // functions
    /// Advances the coupled primary/secondary loops by `dt_s` seconds.
    ///
    /// When `pump_active` is `false`, the primary pump head coasts down hyperbolically
    /// as `dp_pump_nom / (1 + trip_elapsed / tau_pump)^2` (ULOF flywheel coastdown).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` for non-finite or invalid step parameters, or
    /// `ThError::NonConverged` if the implicit linear or momentum solver fails.
    pub fn step(
        &self,
        state: &PlantLoopState,
        q_core_w: f64,
        t_sink_amb_k: f64,
        pump_active: bool,
        dt_s: f64,
    ) -> Result<PlantLoopStepResult, ThError> {
        if !q_core_w.is_finite()
            || !t_sink_amb_k.is_finite()
            || !dt_s.is_finite()
            || dt_s <= 0.0
        {
            return Err(ThError::InvalidInput(
                "plant loop step requires finite q_core_w, t_sink_amb_k, and dt_s > 0"
                    .to_string(),
            ));
        }

        let cfg = &self.config;
        let trip_elapsed_s = if pump_active {
            0.0
        } else {
            state.trip_elapsed_s + dt_s
        };
        let dp_pump_pa = pump_coastdown_head_pa(
            cfg.dp_pump_nom_pa,
            cfg.tau_pump_s,
            trip_elapsed_s,
            pump_active,
        );

        // Hoist time-step thermal capacities and constant RHS terms outside the Picard loop.
        let cp_p = cfg.cp_primary_j_kgk;
        let cp_s = cfg.cp_secondary_j_kgk;
        let inv_dt = 1.0 / dt_s;
        let cap_p = [
            cfg.primary_mass_kg[0] * cp_p * inv_dt,
            cfg.primary_mass_kg[1] * cp_p * inv_dt,
            cfg.primary_mass_kg[2] * cp_p * inv_dt,
            cfg.primary_mass_kg[3] * cp_p * inv_dt,
        ];
        let cap_s = [
            cfg.secondary_mass_kg[0] * cp_s * inv_dt,
            cfg.secondary_mass_kg[1] * cp_s * inv_dt,
            cfg.secondary_mass_kg[2] * cp_s * inv_dt,
        ];
        let base_rhs = [
            cap_p[0] * state.primary_t_k[0] + q_core_w,
            cap_p[1] * state.primary_t_k[1],
            cap_p[2] * state.primary_t_k[2],
            cap_p[3] * state.primary_t_k[3],
            cap_s[0] * state.secondary_t_k[0],
            cap_s[1] * state.secondary_t_k[1],
            cap_s[2] * state.secondary_t_k[2] + cfg.ua_sink_w_k * t_sink_amb_k,
        ];
        let slope_inertia = cfg.inertia_l_over_a_m_inv * inv_dt;

        let mut mdot_p = state.mdot_primary_kg_s;
        let mut p_t = state.primary_t_k;
        let mut s_t = state.secondary_t_k;
        let mut dp_buoy = cfg.buoyancy_head_pa(&p_t);
        let mut iters = 0_usize;

        for iter in 0..self.max_picard_iters {
            iters = iter + 1;
            let mdot_next = solve_primary_momentum_implicit(
                cfg,
                state.mdot_primary_kg_s,
                dp_pump_pa + dp_buoy,
                slope_inertia,
            )?;
            let (p_next, s_next) =
                solve_coupled_energy_7x7(cfg, &cap_p, &cap_s, base_rhs, mdot_next)?;
            let dp_buoy_next = cfg.buoyancy_head_pa(&p_next);

            let dm = (mdot_next - mdot_p).abs() / mdot_next.abs().max(1.0);
            let dt_max = max_abs_diff_4(&p_next, &p_t).max(max_abs_diff_3(&s_next, &s_t));
            mdot_p = mdot_next;
            p_t = p_next;
            s_t = s_next;
            dp_buoy = dp_buoy_next;

            if dm <= self.picard_tol_rel && dt_max <= self.picard_tol_rel * 1_000.0 {
                break;
            }
        }

        let q_ihx_w = cfg.ua_ihx_w_k * (p_t[2] - s_t[0]);
        let q_sink_w = cfg.ua_sink_w_k * (s_t[2] - t_sink_amb_k);
        let dp_loss_pa = cfg.loop_friction_loss_pa(mdot_p);

        let e_prev = state.total_energy_j(cfg);
        let next_state = PlantLoopState {
            time_s: state.time_s + dt_s,
            trip_elapsed_s,
            primary_t_k: p_t,
            secondary_t_k: s_t,
            mdot_primary_kg_s: mdot_p,
            mdot_secondary_kg_s: cfg.mdot_secondary_kg_s,
            initial_energy_j: state.initial_energy_j,
            cumulative_q_in_j: state.cumulative_q_in_j + q_core_w * dt_s,
            cumulative_q_out_j: state.cumulative_q_out_j + q_sink_w * dt_s,
        };
        let e_next = next_state.total_energy_j(cfg);
        let step_lhs = e_next - e_prev;
        let step_rhs = (q_core_w - q_sink_w) * dt_s;
        let step_scale = e_next.abs().max(step_rhs.abs()).max(1.0);
        let step_energy_rel_error = (step_lhs - step_rhs).abs() / step_scale;
        let cumulative_energy_rel_error = next_state.cumulative_energy_rel_error(cfg);

        Ok(PlantLoopStepResult {
            state: next_state,
            q_core_w,
            q_ihx_w,
            q_sink_w,
            dp_pump_pa,
            dp_buoyancy_pa: dp_buoy,
            dp_loss_pa,
            step_energy_rel_error,
            cumulative_energy_rel_error,
            picard_iters: iters,
        })
    }
}

// - functions section                                                                - //

/// Hyperbolic flywheel pump coastdown head `[Pa]` (`dp_nom / (1 + t_trip / tau_pump)^2`).
#[inline]
#[must_use]
pub fn pump_coastdown_head_pa(
    dp_pump_nom_pa: f64,
    tau_pump_s: f64,
    trip_elapsed_s: f64,
    pump_active: bool,
) -> f64 {
    if pump_active {
        return dp_pump_nom_pa;
    }
    let ratio = 1.0 + trip_elapsed_s.max(0.0) / tau_pump_s;
    dp_pump_nom_pa / (ratio * ratio)
}

/// Solves implicit primary loop momentum equation via Newton–Raphson.
fn solve_primary_momentum_implicit(
    cfg: &PlantLoopConfig,
    mdot_prev: f64,
    dp_drive_pa: f64,
    slope_inertia: f64,
) -> Result<f64, ThError> {
    let slope_plus_lam = slope_inertia + cfg.k_laminar_pa_s_kg;
    let two_k_quad = 2.0 * cfg.k_quad_pa_s2_kg2;
    let mut m = mdot_prev;
    for _ in 0..40 {
        let f =
            slope_inertia * (m - mdot_prev) + cfg.loop_friction_loss_pa(m) - dp_drive_pa;
        let df = slope_plus_lam + two_k_quad * m.abs();
        if !f.is_finite() || !df.is_finite() || df <= 0.0 {
            return Err(ThError::NonConverged(
                "primary loop momentum Jacobian became singular".to_string(),
            ));
        }
        let dm = f / df;
        m -= dm;
        if dm.abs() <= 1.0e-13 * m.abs().max(1.0)
            && f.abs() <= 1.0e-11 * dp_drive_pa.abs().max(1.0)
        {
            return Ok(m);
        }
    }
    Err(ThError::NonConverged(
        "primary loop momentum Newton solve did not converge".to_string(),
    ))
}

/// Solves the 7x7 conservative backward-Euler energy system for node temperatures `[K]`
/// in closed form by Schur-eliminating the 3-node secondary ring and 4-node primary ring
/// down to the single IHX primary node `p_2` (exact M-matrix elimination, zero heap allocation).
#[inline]
fn solve_coupled_energy_7x7(
    cfg: &PlantLoopConfig,
    cap_p: &[f64; N_PRIMARY_NODES],
    cap_s: &[f64; N_SECONDARY_NODES],
    b: [f64; N_TOTAL_NODES],
    mdot_p: f64,
) -> Result<([f64; N_PRIMARY_NODES], [f64; N_SECONDARY_NODES]), ThError> {
    let adv_p = mdot_p.abs() * cfg.cp_primary_j_kgk;
    let adv_s = cfg.mdot_secondary_kg_s * cfg.cp_secondary_j_kgk;
    let ua_ihx = cfg.ua_ihx_w_k;

    // 1. Secondary 3-node ring: express s_1, s_2 in terms of s_0, then s_0 = alpha_s * p_2 + beta_s.
    let d0 = cap_s[0] + adv_s + ua_ihx;
    let d1 = cap_s[1] + adv_s;
    let d2 = cap_s[2] + adv_s + cfg.ua_sink_w_k;
    let r1 = adv_s / d1;
    let c1 = b[5] / d1;
    let r2 = (adv_s * r1) / d2;
    let c2 = (b[6] + adv_s * c1) / d2;
    let denom_s = d0 - adv_s * r2;
    if !denom_s.is_finite() || denom_s.abs() <= 1.0e-30 {
        return Err(ThError::NonConverged(
            "7x7 plant loop secondary ring is singular".to_string(),
        ));
    }
    let inv_denom_s = 1.0 / denom_s;
    let alpha_s = ua_ihx * inv_denom_s;
    let beta_s = (b[4] + adv_s * c2) * inv_denom_s;

    // 2. Primary 4-node ring: eliminate the 3 non-IHX nodes along the upwind direction.
    let a0 = cap_p[0] + adv_p;
    let a1 = cap_p[1] + adv_p;
    let a2 = cap_p[2] + adv_p + ua_ihx;
    let a3 = cap_p[3] + adv_p;

    let (p0, p1, p2, p3) = if mdot_p >= 0.0 {
        // Forward flow: p_2 -> p_3 -> p_0 -> p_1 -> p_2.
        let q3 = adv_p / a3;
        let k3 = b[3] / a3;
        let q0 = (adv_p * q3) / a0;
        let k0 = (b[0] + adv_p * k3) / a0;
        let q1 = (adv_p * q0) / a1;
        let k1 = (b[1] + adv_p * k0) / a1;
        let denom_p = a2 - adv_p * q1 - ua_ihx * alpha_s;
        if !denom_p.is_finite() || denom_p.abs() <= 1.0e-30 {
            return Err(ThError::NonConverged(
                "7x7 plant loop energy matrix is singular".to_string(),
            ));
        }
        let p2 = (b[2] + adv_p * k1 + ua_ihx * beta_s) / denom_p;
        (q0 * p2 + k0, q1 * p2 + k1, p2, q3 * p2 + k3)
    } else {
        // Reversed flow: p_2 -> p_1 -> p_0 -> p_3 -> p_2.
        let q1 = adv_p / a1;
        let k1 = b[1] / a1;
        let q0 = (adv_p * q1) / a0;
        let k0 = (b[0] + adv_p * k1) / a0;
        let q3 = (adv_p * q0) / a3;
        let k3 = (b[3] + adv_p * k0) / a3;
        let denom_p = a2 - adv_p * q3 - ua_ihx * alpha_s;
        if !denom_p.is_finite() || denom_p.abs() <= 1.0e-30 {
            return Err(ThError::NonConverged(
                "7x7 plant loop energy matrix is singular".to_string(),
            ));
        }
        let p2 = (b[2] + adv_p * k3 + ua_ihx * beta_s) / denom_p;
        (q0 * p2 + k0, q1 * p2 + k1, p2, q3 * p2 + k3)
    };

    let s0 = alpha_s * p2 + beta_s;
    let s1 = r1 * s0 + c1;
    let s2 = r2 * s0 + c2;

    let p_next = [p0, p1, p2, p3];
    let s_next = [s0, s1, s2];
    if p_next.iter().chain(&s_next).any(|v| !v.is_finite()) {
        return Err(ThError::NonConverged(
            "7x7 plant loop energy solve produced non-finite temperature".to_string(),
        ));
    }
    Ok((p_next, s_next))
}

#[inline]
fn max_abs_diff_4(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[inline]
fn max_abs_diff_3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn ulof_200s_natural_circulation_and_energy_balance() -> Result<(), ThError> {
        let cfg = PlantLoopConfig::sfr_reference();
        let solver = PlantLoopSolver::try_new(cfg.clone())?;
        let mut st = PlantLoopState::try_new(
            &cfg,
            [790.0, 825.0, 745.0, 675.0],
            [700.0, 740.0, 645.0],
            5_000.0,
        )?;

        let dt_s = 0.05_f64;
        let t_end_s = 200.0_f64;
        let n_steps = 4_000_usize;
        let t_sink_amb_k = 600.0_f64;

        let wall_start = Instant::now();
        let mut max_step_err = 0.0_f64;
        let mut last_res = None;

        let mut prev_mdot = st.mdot_primary_kg_s;
        for step_idx in 0..n_steps {
            let t_s = st.time_s;
            let pump_active = t_s < 5.0;
            // Decay heat drops from 100% to ~5% after trip.
            let q_core_w = if step_idx < 100 {
                1.0e9
            } else {
                5.0e7 + 1.0e8 * (-((t_s - 5.0) / 10.0)).exp()
            };
            prev_mdot = st.mdot_primary_kg_s;
            let res = solver.step(&st, q_core_w, t_sink_amb_k, pump_active, dt_s)?;
            max_step_err = max_step_err.max(res.step_energy_rel_error);
            assert!(
                res.step_energy_rel_error < 1.0e-12,
                "step {step_idx} err={:.3e}",
                res.step_energy_rel_error
            );
            st = res.state;
            last_res = Some(PlantLoopStepResult {
                state: st.clone(),
                ..res
            });
        }

        let elapsed = wall_start.elapsed();
        let last = last_res.ok_or_else(|| {
            ThError::NonConverged("ULOF simulation ran zero steps".to_string())
        })?;
        let inertia_dp = cfg.inertia_l_over_a_m_inv
            * (last.state.mdot_primary_kg_s - prev_mdot)
            / dt_s;
        let mom_res = (inertia_dp + last.dp_loss_pa
            - (last.dp_pump_pa + last.dp_buoyancy_pa))
            .abs();
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "ULOF {t_end_s}s simulation took {elapsed:?} (must be sub-second / faster than real time)"
        );
        assert!(
            last.cumulative_energy_rel_error < 1.0e-12,
            "cumulative energy err={:.3e}",
            last.cumulative_energy_rel_error
        );
        assert!(
            last.dp_pump_pa < 0.01 * cfg.dp_pump_nom_pa,
            "pump should have coasted down: dp_pump={}",
            last.dp_pump_pa
        );
        assert!(
            last.dp_buoyancy_pa > 0.0 && last.state.mdot_primary_kg_s > 50.0,
            "expected positive natural circulation: dp_buoy={}, mdot={}",
            last.dp_buoyancy_pa,
            last.state.mdot_primary_kg_s
        );
        assert!(
            mom_res < 1.0e-10 * (last.dp_pump_pa + last.dp_buoyancy_pa).max(1.0),
            "momentum balance residual={mom_res:.3e} (inertia={inertia_dp:.3e}, loss={:.3e}, pump={:.3e}, buoy={:.3e})",
            last.dp_loss_pa,
            last.dp_pump_pa,
            last.dp_buoyancy_pa
        );
        Ok(())
    }

    #[test]
    fn fail_closed_invalid_loop_config() {
        let mut cfg = PlantLoopConfig::sfr_reference();
        cfg.primary_dz_m[0] += 1.0; // break closure sum != 0
        assert!(PlantLoopSolver::try_new(cfg).is_err());
    }
}
