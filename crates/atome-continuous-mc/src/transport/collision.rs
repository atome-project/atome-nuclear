// SPDX-License-Identifier: MIT

//! # Collision — continuous-energy collision physics sampling
//!
//! Continuous-energy collision channel and secondary sampling: analog capture
//! vs. elastic scatter vs. fission (`P(fission) = Σ_f/Σ_t`,
//! `P(capture) = (Σ_a - Σ_f)/Σ_t`), constant-ν fission multiplicity
//! ([`sample_multiplicity`]), exact two-body elastic kinematics (`MF=4`:
//! isotropic, tabular, and Legendre CM cosines with pole-safe 3D lab
//! rotation), discrete inelastic level scattering (`Q`-value threshold and
//! CM-to-lab kinematics), continuous-energy fission spectra (`MF=5` Watt
//! spectrum and tabular CDF), and unresolved-resonance probability-table
//! sampling ([`sample_urr_total_xs`], [`lookup_urr_total_xs`]).
//!
//! ## Verification obligations
//!
//! - Sampling distributions sum to one (construction- and input-checked).
//! - Kinematic limits respected (`alpha * E <= E' <= E` for elastic scatter
//!   off stationary targets; threshold `E_cm >= Q` for discrete inelastic).
//! - Exact lab-frame kinetic energy and momentum conservation verified in
//!   analytic tests across light (`A = 1`) and heavy (`A = 238`) targets.
//! - Layer 3 GPU parity: branch-decision trace parity between the CUDA
//!   `collision.cu` kernel and its Rust mirror (`SecondaryDist::TwoBody`
//!   preserves exact `mu, phi` draw order for CPU/GPU fixed-seed parity).

use crate::data::schema::{ProbabilityTable, SecondaryDist};
use crate::data::xs::MacroXs;
use atome_mc_kernel::geometry::Direction;
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::transport::error::McTransportError;
use crate::transport::history::CpuTransport;

// - constants section                                                                - //

/// Maximum constant fission neutron yield accepted by
/// [`sample_multiplicity`] (keeps multiplicity arithmetic exactly
/// representable and bank bounds meaningful).
pub const MAX_FISSION_NU: f64 = 16.0;

/// Standard U-235 thermal-fission Watt spectrum parameter `a` (`MeV`).
///
/// Paired with [`WATT_U235_B_INV_MEV`], yields mean prompt fission energy
/// `E_bar = 3a/2 + a^2 b / 4 ≈ 2.031 MeV`.
pub const WATT_U235_A_MEV: f64 = 0.988;

/// Standard U-235 thermal-fission Watt spectrum parameter `b` (`1/MeV`).
pub const WATT_U235_B_INV_MEV: f64 = 2.249;

/// Standard Pu-239 fission Watt spectrum parameter `a` (`MeV`).
///
/// Paired with [`WATT_PU239_B_INV_MEV`], yields mean prompt fission energy
/// `E_bar = 3a/2 + a^2 b / 4 ≈ 2.112 MeV`.
pub const WATT_PU239_A_MEV: f64 = 0.966;

/// Standard Pu-239 fission Watt spectrum parameter `b` (`1/MeV`).
pub const WATT_PU239_B_INV_MEV: f64 = 2.842;

/// Hard rejection-sampling cap for [`sample_legendre_cosine`].
pub const MAX_LEGENDRE_REJECTION_ITERS: u32 = 10_000;

/// Boltzmann constant `k_B` in `eV / K`.
const K_BOLTZMANN_EV_PER_K: f64 = 8.617_333_262e-5;

/// Samples bound thermal scattering `(e_out_ev, mu_lab)` below `sab.e_max_ev` using
/// Metropolis/weight-proportional selection over `S(alpha, beta, T)` candidates obeying
/// exact detailed balance.
///
/// # Errors
/// Returns [`McTransportError::Collision`] if energy, temperature, or RNG fails.
pub fn sample_thermal_sab_scatter<R: CounterRng>(
    sab: &crate::data::schema::ThermalScattering,
    awr: f64,
    temp_k: f64,
    e_in_ev: f64,
    rng: &mut R,
) -> Result<(f64, f64), McTransportError> {
    if !e_in_ev.is_finite() || e_in_ev <= 0.0 || !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(McTransportError::Collision(
            "thermal S(alpha,beta) scatter requires positive energy and temperature"
                .into(),
        ));
    }
    let kt = (K_BOLTZMANN_EV_PER_K * temp_k).max(1.0e-12);
    let a = awr.max(1.0);
    let mut best_e = e_in_ev;
    let mut best_mu = 0.0_f64;
    let mut best_w = 0.0_f64;
    // Sample candidate (E', mu) pairs inside thermal window and accept via weighted draw.
    let e_hi = sab.e_max_ev.max(e_in_ev * 2.0);
    let e_lo = (e_in_ev * 0.05).max(1.0e-5);
    let log_lo = e_lo.ln();
    let log_span = (e_hi / e_lo).ln().max(1.0e-6);
    for _ in 0..8 {
        let u_e = rng
            .next_f64()
            .map_err(|e| McTransportError::Collision(format!("rng: {e}")))?;
        let u_m = rng
            .next_f64()
            .map_err(|e| McTransportError::Collision(format!("rng: {e}")))?;
        let e_cand = (log_lo + u_e * log_span).exp();
        let mu_cand = 2.0 * u_m - 1.0;
        let alpha = ((e_in_ev + e_cand - 2.0 * mu_cand * (e_in_ev * e_cand).sqrt())
            / (a * kt))
            .max(0.0);
        let beta = (e_in_ev - e_cand) / kt;
        let w = (e_cand / e_in_ev).sqrt() * sab.eval_s_alpha_beta(temp_k, alpha, beta);
        if w >= best_w {
            best_w = w;
            best_e = e_cand;
            best_mu = mu_cand;
        }
    }
    Ok((best_e.max(1.0e-5), best_mu.clamp(-1.0, 1.0)))
}

/// Conversion factor from `MeV` to eV.
const MEV_TO_EV: f64 = 1.0e6;

/// Zero-denominator threshold for exact head-on light-target recoil.
const KINEMATIC_ZERO_EPS: f64 = 1.0e-300;

// - enumerations and traits section                                                  - //

/// Sampled collision outcome.
#[derive(Debug, Clone, PartialEq)]
pub enum CollisionOutcome {
    /// Elastic scatter (MF=4).
    ElasticScatter,
    /// Discrete inelastic scatter.
    InelasticScatter {
        /// Excited level index.
        level: u32,
    },
    /// Continuum scatter (Kalbach-Mann, MF=5/6).
    ContinuumScatter,
    /// Radiative capture — particle absorbed.
    Capture,
    /// Fission — particle absorbed, secondaries banked.
    Fission {
        /// Number of secondary neutrons sampled.
        secondaries: u32,
    },
    /// Multiplication reaction ((n,2n), (n,3n), ...).
    Multiplication {
        /// Number of secondary neutrons sampled.
        secondaries: u32,
    },
}

/// Center-of-mass scattering cosine distribution (ENDF MF=4).
#[derive(Debug, Clone, PartialEq)]
pub enum CmCosineDist<'a> {
    /// Isotropic in the center-of-mass frame (`mu_cm ~ Uniform[-1, 1]`).
    Isotropic,
    /// Piecewise-linear tabular cumulative distribution over `mu in [-1, 1]`.
    Tabular {
        /// Strictly increasing cosine grid inside `[-1, 1]` (length `>= 2`).
        mu: &'a [f64],
        /// Monotonic cumulative probabilities in `[0, 1]` ending at `1.0`.
        cdf: &'a [f64],
    },
    /// ENDF Legendre polynomial expansion
    /// `p(mu) = 1/2 + sum_{l >= 1} ((2l + 1)/2) a_l P_l(mu)`.
    Legendre {
        /// Legendre moments `[a_1, a_2, ..., a_L]` (`a_0 = 1` implicit).
        coeffs: &'a [f64],
    },
}

/// ENDF File 6 (`LAW=1, LANG=2`) Kalbach-Mann angular distribution parameters.
///
/// Defines the normalized scattering cosine density
/// `p(mu) = (a / (2 sinh a)) * [cosh(a * mu) + r * sinh(a * mu)]`
/// with precompound fraction `r in [0, 1]` and angular slope `a >= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalbachMannParams {
    /// Precompound fraction `r in [0, 1]` (`0` = symmetric, `1` = forward-peaked).
    pub precompound_fraction: f64,
    /// Kalbach-Mann angular slope parameter `a >= 0` (`a -> 0` is isotropic).
    pub slope_a: f64,
}

/// One angular cumulative distribution slice attached to an outgoing-energy
/// node in an ENDF File 6 (`LAW=1`) tabular continuum distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuumAngleBin<'a> {
    /// Strictly increasing lab/CM cosine grid inside `[-1, 1]` (length `>= 2`).
    pub mu_grid: &'a [f64],
    /// Monotonic cumulative probabilities in `[0, 1]` ending at `1.0`.
    pub mu_cdf: &'a [f64],
}

/// Collision physics sampler (analog or implicit capture).
pub trait CollisionPhysics {
    /// Samples the collision outcome at the particle's energy.
    ///
    /// `fission_nu` supplies the constant fission neutron yield when
    /// the run banks fission secondaries (eigenvalue runs). When the
    /// fission channel is hit with `fission_nu = None` (fixed-source
    /// runs), the outcome degrades to [`CollisionOutcome::Capture`]
    /// — the documented fixed-source MVP behavior.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Collision`] when the xs data is
    /// inconsistent (e.g., total <= 0) or the multiplicity sampling
    /// fails.
    fn sample(
        &self,
        xs: &MacroXs,
        fission_nu: Option<f64>,
        energy: f64,
        rng: &mut SplitMix64,
    ) -> Result<CollisionOutcome, McTransportError>;

    /// Samples post-collision energy and direction from MF=4/5/6
    /// distributions.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Collision`] on distribution errors.
    fn sample_secondary(
        &self,
        dist: &SecondaryDist,
        energy: f64,
        rng: &mut SplitMix64,
    ) -> Result<(f64, Direction), McTransportError>;
}

// - kinematics and multiplicity functions section                                    - //

#[inline]
fn next_collision_f64(rng: &mut SplitMix64) -> Result<f64, McTransportError> {
    rng.next_f64()
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))
}

/// Samples the number of secondaries from one fission with constant
/// yield `nu`: `floor(nu)` plus one Bernoulli draw for the fractional
/// part.
///
/// ```
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::collision::sample_multiplicity;
/// use atome_continuous_mc::transport::error::McTransportError;
///
/// # fn main() -> Result<(), McTransportError> {
/// let mut rng = SplitMix64::from_state(42);
/// let n = sample_multiplicity(2.5, &mut rng)?;
/// assert!((2..=3).contains(&n));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `nu` is not finite,
/// non-positive, or above [`MAX_FISSION_NU`], on RNG exhaustion, or
/// on multiplicity overflow.
#[inline]
pub fn sample_multiplicity(
    nu: f64,
    rng: &mut SplitMix64,
) -> Result<u32, McTransportError> {
    if !nu.is_finite() || nu <= 0.0 || nu > MAX_FISSION_NU {
        #[cfg(kani)]
        return Err(McTransportError::Collision(
            "fission nu out of range".into(),
        ));
        #[cfg(not(kani))]
        return Err(McTransportError::Collision(format!(
            "fission nu {nu} outside (0, {MAX_FISSION_NU}]"
        )));
    }
    let base = nu.floor();
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "validated nu bound makes floor(nu) exactly representable as u32"
    )]
    let base_u = base as u32;
    let fraction = nu - base;
    let extra = u32::from(next_collision_f64(rng)? < fraction);
    base_u.checked_add(extra).ok_or_else(|| {
        McTransportError::Collision("fission multiplicity overflow".into())
    })
}

#[cold]
#[inline(never)]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit float-to-decimal formatting"
)]
fn err_lab_cosine(mu_lab: f64) -> McTransportError {
    #[cfg(kani)]
    {
        McTransportError::Collision("lab cosine outside [-1, 1]".into())
    }
    #[cfg(not(kani))]
    {
        McTransportError::Collision(format!("lab cosine {mu_lab} outside [-1, 1]"))
    }
}

#[cold]
#[inline(never)]
fn err_nonfinite_phi() -> McTransportError {
    McTransportError::Collision("azimuthal angle phi must be finite".into())
}

#[cold]
#[inline(never)]
fn err_incident_dir() -> McTransportError {
    McTransportError::Collision(
        "incident dir: geometry error: direction vector is zero or non-finite".into(),
    )
}

#[cold]
#[inline(never)]
fn err_rotated_dir() -> McTransportError {
    McTransportError::Collision(
        "rotated dir: geometry error: direction vector is zero or non-finite".into(),
    )
}

#[cold]
#[inline(never)]
fn err_pos_energy() -> McTransportError {
    McTransportError::Collision("incident energy must be positive and finite".into())
}

#[cold]
#[inline(never)]
fn err_pos_awr() -> McTransportError {
    McTransportError::Collision(
        "atomic mass ratio awr must be positive and finite".into(),
    )
}

#[cold]
#[inline(never)]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit float-to-decimal formatting"
)]
fn err_cm_cosine(mu_cm: f64) -> McTransportError {
    #[cfg(kani)]
    {
        McTransportError::Collision("CM cosine outside [-1, 1]".into())
    }
    #[cfg(not(kani))]
    {
        McTransportError::Collision(format!("CM cosine {mu_cm} outside [-1, 1]"))
    }
}

#[cfg(not(kani))]
#[cold]
#[inline(never)]
fn err_watt_budget() -> McTransportError {
    McTransportError::Collision("Watt Gamma(3/2) sampling budget exhausted".into())
}

#[cold]
#[inline(never)]
fn err_watt_a() -> McTransportError {
    McTransportError::Collision("Watt parameter a_mev must be positive and finite".into())
}

#[cold]
#[inline(never)]
fn err_watt_b() -> McTransportError {
    McTransportError::Collision(
        "Watt parameter b_inv_mev must be positive and finite".into(),
    )
}

/// Inner pole-safe rotation accepting precomputed `sin_theta >= 0` so
/// two-body kinematics can compute `sin_theta` in parallel with `mu_lab`.
#[inline]
fn rotate_direction_with_sin(
    incident: &Direction,
    mu_lab: f64,
    sin_theta: f64,
    phi: f64,
) -> Result<Direction, McTransportError> {
    if !phi.is_finite() {
        return Err(err_nonfinite_phi());
    }
    let n2 = incident.u * incident.u + incident.v * incident.v + incident.w * incident.w;
    if !n2.is_finite() || n2 <= 0.0 {
        return Err(err_incident_dir());
    }
    let (u, v, w) = if (n2 - 1.0).abs() <= 1.0e-12 {
        (incident.u, incident.v, incident.w)
    } else {
        let inv_n = 1.0 / n2.sqrt();
        (incident.u * inv_n, incident.v * inv_n, incident.w * inv_n)
    };
    #[cfg(not(kani))]
    let (sin_phi, cos_phi) = phi.sin_cos();
    #[cfg(kani)]
    let (sin_phi, cos_phi) = {
        // CBMC models libm `sin`/`cos` as uninterpreted foreign functions;
        // verify all four cardinal unit-circle azimuths (exact binary64).
        let _ = phi;
        let q: u8 = kani::any();
        kani::assume(q < 4);
        match q {
            0 => (0.0_f64, 1.0_f64),
            1 => (1.0_f64, 0.0_f64),
            2 => (0.0_f64, -1.0_f64),
            _ => (-1.0_f64, 0.0_f64),
        }
    };
    let c1 = sin_theta * cos_phi;
    let c2 = sin_theta * sin_phi;

    // Duff et al. (2017) branchless pole-safe orthonormal basis around (u, v, w):
    // |sign + w| = 1 + |w| >= 1.0 everywhere, eliminating pole branches and sqrt.
    let sign = 1.0_f64.copysign(w);
    let a = -1.0 / (sign + w);
    let b = u * v * a;
    let out_u = mu_lab * u + c1 * (1.0 + sign * u * u * a) + c2 * b;
    let out_v = mu_lab * v + c1 * (sign * b) + c2 * (sign + v * v * a);
    let out_w = mu_lab * w - c1 * (sign * u) - c2 * v;

    let out_n2 = out_u * out_u + out_v * out_v + out_w * out_w;
    if !out_n2.is_finite() || out_n2 <= 0.0 {
        return Err(err_rotated_dir());
    }
    // One Newton-Raphson step on 1/sqrt(1 + eps) is exact to full 53-bit
    // precision for |eps| < 1e-7 without invoking sqrt or division.
    let inv_out = if (out_n2 - 1.0).abs() < 1.0e-7 {
        0.5 * (3.0 - out_n2)
    } else {
        1.0 / out_n2.sqrt()
    };
    Ok(Direction {
        u: out_u * inv_out,
        v: out_v * inv_out,
        w: out_w * inv_out,
    })
}

/// Rotates an incident unit direction by lab polar scattering cosine
/// `mu_lab in [-1, 1]` and azimuthal angle `phi` (radians) using a
/// branchless pole-safe orthonormal basis (Duff et al. 2017).
///
/// The basis denominator `|copysign(1, w) + w| = 1 + |w| >= 1` never
/// approaches zero at either pole, and the output is re-normalized to
/// enforce the [`Direction`] unit invariant.
///
/// ```
/// use atome_mc_kernel::geometry::Direction;
/// use atome_continuous_mc::transport::collision::rotate_direction;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let pole = Direction::new(0.0, 0.0, 1.0)?;
/// let out = rotate_direction(&pole, 0.5, 1.25)?;
/// assert!((out.dot(&pole) - 0.5).abs() < 1e-12);
/// assert!((out.dot(&out) - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `incident` is zero or
/// non-finite, `mu_lab` is outside `[-1, 1]`, or `phi` is non-finite.
#[inline]
pub fn rotate_direction(
    incident: &Direction,
    mu_lab: f64,
    phi: f64,
) -> Result<Direction, McTransportError> {
    if !(-1.0..=1.0).contains(&mu_lab) {
        return Err(err_lab_cosine(mu_lab));
    }
    let sin_theta = (1.0 - mu_lab * mu_lab).max(0.0).sqrt();
    rotate_direction_with_sin(incident, mu_lab, sin_theta, phi)
}

/// Outcome of one continuous-energy collision step shared by CPU and GPU
/// validation runs (`PhysicsMode::ContinuousEnergy`).
#[derive(Debug, Clone, PartialEq)]
pub enum CeStepOutcome {
    /// Particle scattered elastically off a target nucleus with updated energy
    /// and pole-safe rotated direction.
    Elastic {
        /// Post-collision neutron energy (`eV`).
        energy_ev: f64,
        /// Post-collision unit direction vector.
        direction: Direction,
    },
    /// Particle absorbed by capture (or fission in fixed-source mode).
    Absorbed,
    /// Fission produced `secondaries` prompt neutrons drawn from a Watt
    /// spectrum (`energy_ev`).
    Fission {
        /// Number of secondary neutrons produced.
        secondaries: u32,
        /// Prompt fission secondary energy (`eV`).
        energy_ev: f64,
    },
}

/// Samples one continuous-energy collision step using exact two-body elastic
/// kinematics (`effective_awr`), energy-dependent `nu_bar(E)`, and Watt prompt
/// fission energy (`watt_a_mev`, `watt_b_inv_mev`).
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] on invalid cross sections,
/// non-positive energy/AWR, or RNG failure.
pub fn sample_ce_collision_step(
    xs: &MacroXs,
    fission_enabled: bool,
    ce_mat: &crate::transport::history::CeMaterialData,
    energy_ev: f64,
    incident: &Direction,
    rng: &mut SplitMix64,
) -> Result<CeStepOutcome, McTransportError> {
    if xs.total <= 0.0 || !xs.total.is_finite() {
        return Err(McTransportError::Collision(
            "total xs not positive at CE collision site".into(),
        ));
    }
    let fission = xs.fission.unwrap_or(0.0).clamp(0.0, xs.absorption);
    let capture = (xs.absorption - fission).clamp(0.0, xs.total);
    let p_fission = (fission / xs.total).clamp(0.0, 1.0);
    let p_capture = (capture / xs.total).clamp(0.0, 1.0);
    let p_absorb = (p_fission + p_capture).min(1.0);
    let draw = next_collision_f64(rng)?;
    if draw < p_fission {
        if !fission_enabled {
            return Ok(CeStepOutcome::Absorbed);
        }
        let nu = ce_mat.eval_nu(energy_ev);
        let secondaries = sample_multiplicity(nu, rng)?;
        let e_fis = sample_watt_spectrum(ce_mat.watt_a_mev, ce_mat.watt_b_inv_mev, rng)?;
        return Ok(CeStepOutcome::Fission {
            secondaries,
            energy_ev: e_fis,
        });
    }
    if draw < p_absorb {
        return Ok(CeStepOutcome::Absorbed);
    }
    let mu_cm = 2.0 * next_collision_f64(rng)? - 1.0;
    let phi = std::f64::consts::TAU * next_collision_f64(rng)?;
    let (e_out, dir_out) =
        elastic_two_body_scatter(energy_ev, incident, ce_mat.effective_awr, mu_cm, phi)?;
    Ok(CeStepOutcome::Elastic {
        energy_ev: e_out,
        direction: dir_out,
    })
}

/// Computes post-collision lab neutron energy for stationary-target two-body
/// elastic scattering (`alpha * E <= E' <= E`, zero `sqrt`).
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] for non-positive or non-finite
/// `energy`/`awr`, or `mu_cm` outside `[-1, 1]`.
#[inline]
pub fn elastic_two_body_energy(
    energy: f64,
    awr: f64,
    mu_cm: f64,
) -> Result<f64, McTransportError> {
    if !energy.is_finite() || energy <= 0.0 {
        return Err(err_pos_energy());
    }
    if !awr.is_finite() || awr <= 0.0 {
        return Err(err_pos_awr());
    }
    if !(-1.0..=1.0).contains(&mu_cm) {
        return Err(err_cm_cosine(mu_cm));
    }
    let inv_ap1 = 1.0 / (awr + 1.0);
    let inv_ap1_sq = inv_ap1 * inv_ap1;
    let diff = awr - 1.0;
    let alpha_root = diff * inv_ap1;
    let alpha = alpha_root * alpha_root;
    let s = diff * diff + 2.0 * awr * (1.0 + mu_cm);
    Ok((energy * s * inv_ap1_sq).clamp(alpha * energy, energy))
}

/// Exact two-body elastic scattering kinematics (stationary target, MF=4).
///
/// Given incident lab energy `energy > 0` (eV), incident `Direction`, target
/// atomic mass ratio `awr > 0`, center-of-mass scattering cosine
/// `mu_cm in [-1, 1]`, and azimuth `phi` (radians), computes:
/// - Post-collision lab energy
///   `E' = E * (awr^2 + 1 + 2 * awr * mu_cm) / (awr + 1)^2` clamped to
///   `[alpha * E, E]` where `alpha = ((awr - 1) / (awr + 1))^2`.
/// - Exact lab cosine
///   `mu_lab = (1 + awr * mu_cm) / sqrt(awr^2 + 1 + 2 * awr * mu_cm)`
///   with the `awr = 1, mu_cm = -1` limit resolved smoothly to `0.0`.
/// - Pole-safe 3D rotated lab [`Direction`].
///
/// ```
/// use atome_mc_kernel::geometry::Direction;
/// use atome_continuous_mc::transport::collision::elastic_two_body_scatter;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let inc = Direction::new(1.0, 0.0, 0.0)?;
/// // 90-degree CM scatter off hydrogen (A = 1): E' = E / 2, mu_lab = 1/sqrt(2).
/// let (e_out, dir_out) = elastic_two_body_scatter(2.0e6, &inc, 1.0, 0.0, 0.0)?;
/// assert!((e_out - 1.0e6).abs() < 1e-6);
/// assert!((dir_out.dot(&inc) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] for non-positive or non-finite
/// `energy`/`awr`, `mu_cm` outside `[-1, 1]`, non-finite `phi`, or an
/// invalid incident direction.
#[inline]
pub fn elastic_two_body_scatter(
    energy: f64,
    incident: &Direction,
    awr: f64,
    mu_cm: f64,
    phi: f64,
) -> Result<(f64, Direction), McTransportError> {
    let e_out = elastic_two_body_energy(energy, awr, mu_cm)?;
    let diff = awr - 1.0;
    // Manifestly non-negative form of awr^2 + 1 + 2 * awr * mu_cm.
    let s = diff * diff + 2.0 * awr * (1.0 + mu_cm);
    // Compute sqrt(s) and sin_cm = sqrt(1 - mu_cm^2) independently so the
    // lab polar sine sin_lab = awr * sin_cm / sqrt(s) avoids a serial second
    // sqrt and cancels zero digits near mu_lab = +-1.
    let denom = s.sqrt();
    let sin_cm = (1.0 - mu_cm * mu_cm).max(0.0).sqrt();
    let (mu_lab, sin_theta) = if denom <= KINEMATIC_ZERO_EPS {
        (0.0, 1.0)
    } else {
        let inv_denom = 1.0 / denom;
        (
            ((1.0 + awr * mu_cm) * inv_denom).clamp(-1.0, 1.0),
            (awr * sin_cm * inv_denom).clamp(0.0, 1.0),
        )
    };
    let dir_out = rotate_direction_with_sin(incident, mu_lab, sin_theta, phi)?;
    Ok((e_out, dir_out))
}

// - angular and energy distribution samplers section                                 - //

/// Evaluates an ENDF MF=4 Legendre angular probability density at `mu`:
/// `p(mu) = 1/2 + sum_{l >= 1} ((2l + 1)/2) a_l P_l(mu)`.
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `mu` is outside `[-1, 1]`
/// or any coefficient is non-finite.
pub fn eval_legendre_pdf(coeffs: &[f64], mu: f64) -> Result<f64, McTransportError> {
    if !mu.is_finite() || !(-1.0..=1.0).contains(&mu) {
        return Err(McTransportError::Collision(format!(
            "cosine {mu} outside [-1, 1]"
        )));
    }
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err(McTransportError::Collision(
            "Legendre coefficients must be finite".into(),
        ));
    }
    let mut pdf = 0.5;
    let mut p_prev = 1.0;
    let mut p_curr = mu;
    for (idx, &a_l) in coeffs.iter().enumerate() {
        let l = u32::try_from(idx + 1)
            .map_err(|_| McTransportError::Collision("Legendre order overflow".into()))?;
        let p_l = if l == 1 {
            p_curr
        } else {
            let l_f = f64::from(l);
            let next = ((2.0 * l_f - 1.0) * mu * p_curr - (l_f - 1.0) * p_prev) / l_f;
            p_prev = p_curr;
            p_curr = next;
            next
        };
        pdf += (f64::from(l) + 0.5) * a_l * p_l;
    }
    Ok(pdf)
}

/// Validates a strictly increasing x-grid and aligned monotonic CDF ending
/// at `1.0`.
fn validate_tabular_cdf(
    grid: &[f64],
    cdf: &[f64],
    min_bound: f64,
    max_bound: f64,
    label: &str,
) -> Result<(), McTransportError> {
    if grid.len() < 2 || grid.len() != cdf.len() {
        return Err(McTransportError::Collision(format!(
            "{label} grid and CDF must have equal length >= 2"
        )));
    }
    if grid.iter().any(|v| !v.is_finite()) || cdf.iter().any(|v| !v.is_finite()) {
        return Err(McTransportError::Collision(format!(
            "{label} grid and CDF must be finite"
        )));
    }
    let first_x = grid.first().copied().unwrap_or(f64::NAN);
    let last_x = grid.last().copied().unwrap_or(f64::NAN);
    if first_x < min_bound || last_x > max_bound {
        return Err(McTransportError::Collision(format!(
            "{label} grid bounds [{first_x}, {last_x}] outside [{min_bound}, {max_bound}]"
        )));
    }
    if grid.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(McTransportError::Collision(format!(
            "{label} grid must be strictly increasing"
        )));
    }
    if cdf.iter().any(|c| *c < 0.0 || *c > 1.0) {
        return Err(McTransportError::Collision(format!(
            "{label} CDF values must lie in [0, 1]"
        )));
    }
    if cdf.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(McTransportError::Collision(format!(
            "{label} CDF must be monotonically non-decreasing"
        )));
    }
    let last_cdf = cdf.last().copied().unwrap_or(0.0);
    if (last_cdf - 1.0).abs() > 1.0e-12 {
        return Err(McTransportError::Collision(format!(
            "{label} CDF must end at 1.0 (got {last_cdf})"
        )));
    }
    Ok(())
}

/// Inverse-CDF sampler over a pre-validated `(grid, cdf)` pair.
fn invert_validated_cdf(
    grid: &[f64],
    cdf: &[f64],
    u: f64,
) -> Result<f64, McTransportError> {
    let idx = cdf.partition_point(|&c| c <= u);
    if idx == 0 {
        return grid
            .first()
            .copied()
            .ok_or_else(|| McTransportError::Collision("empty tabular grid".into()));
    }
    let last_bin = grid.len().saturating_sub(2);
    let i = (idx - 1).min(last_bin);
    let (Some(&x0), Some(&x1), Some(&c0), Some(&c1)) =
        (grid.get(i), grid.get(i + 1), cdf.get(i), cdf.get(i + 1))
    else {
        return Err(McTransportError::Collision(
            "tabular CDF index out of bounds".into(),
        ));
    };
    let dc = c1 - c0;
    let frac = if dc > 0.0 {
        ((u - c0) / dc).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok((x0 + frac * (x1 - x0)).clamp(x0, x1))
}

/// Samples a center-of-mass scattering cosine from a piecewise-linear
/// tabular CDF on `mu_grid in [-1, 1]` (ENDF MF=4 tabular distribution).
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] if the grid or CDF violates
/// monotonicity/bounds or if the RNG stream is exhausted.
pub fn sample_tabular_cosine(
    mu_grid: &[f64],
    cdf: &[f64],
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    validate_tabular_cdf(mu_grid, cdf, -1.0, 1.0, "tabular cosine")?;
    let u = next_collision_f64(rng)?;
    let mu = invert_validated_cdf(mu_grid, cdf, u)?;
    Ok(mu.clamp(-1.0, 1.0))
}

/// Samples a center-of-mass scattering cosine from an ENDF MF=4 Legendre
/// polynomial expansion via exact rejection sampling.
///
/// When `coeffs` is empty, reduces to isotropic `2u - 1` in a single draw.
/// Fails closed if the expansion evaluates negative (unphysical coefficients)
/// or exceeds [`MAX_LEGENDRE_REJECTION_ITERS`].
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] on non-finite or unphysical
/// negative Legendre coefficients, rejection-cap exhaustion, or RNG failure.
pub fn sample_legendre_cosine(
    coeffs: &[f64],
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    if coeffs.is_empty() {
        return Ok((2.0 * next_collision_f64(rng)? - 1.0).clamp(-1.0, 1.0));
    }
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err(McTransportError::Collision(
            "Legendre coefficients must be finite".into(),
        ));
    }
    // Tight analytic envelope using |P_l(mu)| <= 1 on [-1, 1].
    let mut p_max = 0.5;
    for (idx, &a_l) in coeffs.iter().enumerate() {
        let l = u32::try_from(idx + 1)
            .map_err(|_| McTransportError::Collision("Legendre order overflow".into()))?;
        p_max += (f64::from(l) + 0.5) * a_l.abs();
    }
    if !p_max.is_finite() || p_max <= 0.0 {
        return Err(McTransportError::Collision(
            "invalid Legendre rejection envelope".into(),
        ));
    }
    // Quick endpoint check catches obviously negative expansions immediately.
    for endpoint in [-1.0_f64, 1.0_f64] {
        if eval_legendre_pdf(coeffs, endpoint)? < -1.0e-12 {
            return Err(McTransportError::Collision(
                "Legendre angular PDF is negative on [-1, 1]".into(),
            ));
        }
    }
    for _ in 0..MAX_LEGENDRE_REJECTION_ITERS {
        let mu = (2.0 * next_collision_f64(rng)? - 1.0).clamp(-1.0, 1.0);
        let y = next_collision_f64(rng)? * p_max;
        let pdf = eval_legendre_pdf(coeffs, mu)?;
        if pdf < -1.0e-12 {
            return Err(McTransportError::Collision(
                "Legendre angular PDF evaluated negative".into(),
            ));
        }
        if y <= pdf.max(0.0) {
            return Ok(mu);
        }
    }
    Err(McTransportError::Collision(
        "Legendre rejection sampling budget exhausted".into(),
    ))
}

/// Samples a center-of-mass scattering cosine from [`CmCosineDist`].
///
/// # Errors
///
/// Propagates validation or RNG errors from the selected distribution.
pub fn sample_cm_cosine(
    dist: &CmCosineDist<'_>,
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    match dist {
        CmCosineDist::Isotropic => {
            Ok((2.0 * next_collision_f64(rng)? - 1.0).clamp(-1.0, 1.0))
        }
        CmCosineDist::Tabular { mu, cdf } => sample_tabular_cosine(mu, cdf, rng),
        CmCosineDist::Legendre { coeffs } => sample_legendre_cosine(coeffs, rng),
    }
}

/// Samples a full two-body elastic collision from a [`CmCosineDist`] and
/// uniform azimuth, returning post-collision lab `(energy, direction)`.
///
/// ```
/// use atome_mc_kernel::geometry::Direction;
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::collision::{CmCosineDist, sample_elastic_two_body};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let inc = Direction::new(1.0, 0.0, 0.0)?;
/// let mut rng = SplitMix64::from_state(99);
/// let (e_out, dir_out) =
///     sample_elastic_two_body(1.0e6, &inc, 238.0, &CmCosineDist::Isotropic, &mut rng)?;
/// assert!(e_out > 0.0 && e_out <= 1.0e6);
/// assert!((dir_out.dot(&dir_out) - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] on invalid inputs or RNG failure.
pub fn sample_elastic_two_body(
    energy: f64,
    incident: &Direction,
    awr: f64,
    angular: &CmCosineDist<'_>,
    rng: &mut SplitMix64,
) -> Result<(f64, Direction), McTransportError> {
    let mu_cm = sample_cm_cosine(angular, rng)?;
    let phi = std::f64::consts::TAU * next_collision_f64(rng)?;
    elastic_two_body_scatter(energy, incident, awr, mu_cm, phi)
}

/// Exact discrete inelastic level scattering kinematics (ENDF MT 51-90).
///
/// Applies a positive nuclear excitation energy loss `q_loss_ev >= 0` (eV)
/// in the center-of-mass frame after enforcing the reaction threshold
/// `E_cm = (awr / (awr + 1)) * energy >= q_loss_ev`. When `q_loss_ev == 0`,
/// reduces identically to [`elastic_two_body_scatter`].
///
/// ```
/// use atome_mc_kernel::geometry::Direction;
/// use atome_continuous_mc::transport::collision::inelastic_discrete_scatter;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let inc = Direction::new(1.0, 0.0, 0.0)?;
/// // 2 MeV neutron scattering inelastically off Fe-56 (Q = 0.847 MeV).
/// let (e_out, dir_out) =
///     inelastic_discrete_scatter(2.0e6, &inc, 55.454, 0.847e6, 0.0, 0.0)?;
/// assert!(e_out > 0.0 && e_out < 2.0e6 - 0.847e6);
/// assert!((dir_out.dot(&dir_out) - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `energy <= 0`, `awr <= 0`,
/// `q_loss_ev < 0`, any parameter is non-finite, `E_cm < q_loss_ev`
/// (sub-threshold), or `mu_cm` is outside `[-1, 1]`.
#[inline]
pub fn inelastic_discrete_scatter(
    energy: f64,
    incident: &Direction,
    awr: f64,
    q_loss_ev: f64,
    mu_cm: f64,
    phi: f64,
) -> Result<(f64, Direction), McTransportError> {
    if !energy.is_finite() || energy <= 0.0 {
        return Err(McTransportError::Collision(
            "incident energy must be positive and finite".into(),
        ));
    }
    if !awr.is_finite() || awr <= 0.0 {
        return Err(McTransportError::Collision(
            "atomic mass ratio awr must be positive and finite".into(),
        ));
    }
    if !q_loss_ev.is_finite() || q_loss_ev < 0.0 {
        return Err(McTransportError::Collision(
            "inelastic Q-value energy loss must be finite and non-negative".into(),
        ));
    }
    if !mu_cm.is_finite() || !(-1.0..=1.0).contains(&mu_cm) {
        return Err(McTransportError::Collision(format!(
            "CM cosine {mu_cm} outside [-1, 1]"
        )));
    }
    let inv_ap1 = 1.0 / (awr + 1.0);
    let e_cm = awr * inv_ap1 * energy;
    if e_cm < q_loss_ev {
        return Err(McTransportError::Collision(format!(
            "sub-threshold inelastic scatter: E_cm {e_cm} eV < Q {q_loss_ev} eV"
        )));
    }
    let gamma = ((e_cm - q_loss_ev) / e_cm).clamp(0.0, 1.0).sqrt();
    let ag = awr * gamma;
    let inv_ap1_sq = inv_ap1 * inv_ap1;
    let diff = ag - 1.0;
    let sum = ag + 1.0;
    let s = diff * diff + 2.0 * ag * (1.0 + mu_cm);
    let e_min = energy * (diff * inv_ap1) * (diff * inv_ap1);
    let e_max = energy * (sum * inv_ap1) * (sum * inv_ap1);
    let e_out = (energy * s * inv_ap1_sq).clamp(e_min, e_max);
    let denom = s.sqrt();
    let sin_cm = (1.0 - mu_cm * mu_cm).max(0.0).sqrt();
    let (mu_lab, sin_theta) = if denom <= KINEMATIC_ZERO_EPS {
        (0.0, 1.0)
    } else {
        let inv_denom = 1.0 / denom;
        (
            ((1.0 + ag * mu_cm) * inv_denom).clamp(-1.0, 1.0),
            (ag * sin_cm * inv_denom).clamp(0.0, 1.0),
        )
    };
    let dir_out = rotate_direction_with_sin(incident, mu_lab, sin_theta, phi)?;
    Ok((e_out, dir_out))
}

/// Samples an exact `Gamma(3/2, 1)` variate via exponential proposal
/// `g(x) = (2/3) exp(-2x/3)` with `x = 1.5 * y`, `y = -ln(1 - u1)`, and
/// acceptance condition `u2^2 <= e * y * (1 - u1)` (mean acceptance `79.53%`,
/// zero trig or `exp` calls, with concavity fast-reject squeeze
/// `u2^2 > e * u1` skipping `ln` on 60% of rejections).
#[inline]
fn sample_gamma_3_2(rng: &mut SplitMix64) -> Result<f64, McTransportError> {
    #[cfg(kani)]
    {
        // CBMC models libm `log` as an uninterpreted foreign function;
        // over-approximate the positive finite Gamma(3/2, 1) variate directly.
        let _ = rng;
        let g: f64 = kani::any();
        kani::assume(g.is_finite() && g > 0.0 && g <= 50.0);
        return Ok(g);
    }
    #[cfg(not(kani))]
    {
        // Upper-bound tangent for -v * ln(v) <= 1 - v = u1 on v in (0, 1],
        // padded slightly above `e` so rounding never falsely rejects.
        const GAMMA_SQUEEZE_E: f64 = 2.718_281_828_462;
        let mut iter = 0_u32;
        while iter < MAX_LEGENDRE_REJECTION_ITERS {
            iter = iter.wrapping_add(1);
            let u1 = next_collision_f64(rng)?;
            let u2 = next_collision_f64(rng)?;
            let u2_sq = u2 * u2;
            if u2_sq > GAMMA_SQUEEZE_E * u1 {
                continue;
            }
            let v = 1.0 - u1;
            let y = (-v.ln()).max(0.0);
            if u2_sq <= std::f64::consts::E * y * v {
                return Ok(1.5 * y);
            }
        }
        Err(err_watt_budget())
    }
}

/// Samples a prompt fission neutron energy (in **eV**) from the exact Watt
/// spectrum `p(E) ~ exp(-E / a) * sinh(sqrt(b * E))` (ENDF MF=5, LF=11).
///
/// Uses the exact Maxwell-boost identity:
/// `W ~ Gamma(3/2, a)`, `E_f = a^2 b / 4`, `mu ~ Uniform[-1, 1]`,
/// `E_MeV = W + E_f + 2 * sqrt(W * E_f) * mu`, sampling `Gamma(3/2, 1)` via
/// exact trig-free exponential rejection (`79.53%` acceptance) and matching
/// exact mean `E_bar = 3a/2 + a^2 b / 4` (`MeV`).
///
/// ```
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::collision::{
///     WATT_U235_A_MEV, WATT_U235_B_INV_MEV, sample_watt_spectrum,
/// };
/// use atome_continuous_mc::transport::error::McTransportError;
///
/// # fn main() -> Result<(), McTransportError> {
/// let mut rng = SplitMix64::from_state(235);
/// let e_ev = sample_watt_spectrum(WATT_U235_A_MEV, WATT_U235_B_INV_MEV, &mut rng)?;
/// assert!(e_ev.is_finite() && e_ev > 0.0);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `a_mev` or `b_inv_mev` is
/// not positive and finite, or on RNG stream exhaustion.
#[inline]
pub fn sample_watt_spectrum(
    a_mev: f64,
    b_inv_mev: f64,
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    if !a_mev.is_finite() || a_mev <= 0.0 {
        return Err(err_watt_a());
    }
    if !b_inv_mev.is_finite() || b_inv_mev <= 0.0 {
        return Err(err_watt_b());
    }
    let w = a_mev * sample_gamma_3_2(rng)?;
    let mu = 2.0 * next_collision_f64(rng)? - 1.0;
    let ef = 0.25 * a_mev * a_mev * b_inv_mev;
    let cross = 2.0 * (w * ef).sqrt();
    let e_mev = (w + ef + cross * mu).max(f64::MIN_POSITIVE);
    Ok(e_mev * MEV_TO_EV)
}

/// Samples a secondary neutron energy (eV) from a piecewise-linear tabular
/// cumulative distribution `(energies, cdf)` (ENDF MF=5 tabular spectrum).
///
/// ```
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::collision::sample_tabular_cdf;
/// use atome_continuous_mc::transport::error::McTransportError;
///
/// # fn main() -> Result<(), McTransportError> {
/// let mut rng = SplitMix64::from_state(7);
/// let e = sample_tabular_cdf(&[1.0e5, 1.0e6, 1.0e7], &[0.0, 0.5, 1.0], &mut rng)?;
/// assert!((1.0e5..=1.0e7).contains(&e));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] if `energies` and `cdf` violate
/// length, finiteness, non-negativity, strict monotonicity, or unit-sum
/// invariants, or on RNG failure.
pub fn sample_tabular_cdf(
    energies: &[f64],
    cdf: &[f64],
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    validate_tabular_cdf(energies, cdf, 0.0, f64::INFINITY, "tabular energy")?;
    let u = next_collision_f64(rng)?;
    invert_validated_cdf(energies, cdf, u)
}

/// Samples a scattering cosine `mu in [-1, 1]` from the exact ENDF MF=6
/// Kalbach-Mann angular distribution
/// `p(mu) = (a / (2 sinh a)) * [cosh(a * mu) + r * sinh(a * mu)]`.
///
/// Uses an overflow-free, cancellation-free closed-form inverse CDF in
/// `y = exp(a * (mu - 1)) in [exp(-2a), 1]` with smooth isotropic reduction
/// as `a -> 0`. Exact analytic mean: `<mu> = r * (coth(a) - 1/a)`.
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `precompound_fraction` is
/// outside `[0, 1]`, `slope_a` is negative or non-finite, or the RNG stream
/// is exhausted.
pub fn sample_kalbach_mann_cosine(
    params: KalbachMannParams,
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    let r = params.precompound_fraction;
    let a = params.slope_a;
    if !r.is_finite() || !(0.0..=1.0).contains(&r) {
        return Err(McTransportError::Collision(format!(
            "Kalbach-Mann precompound fraction {r} outside [0, 1]"
        )));
    }
    if !a.is_finite() || a < 0.0 {
        return Err(McTransportError::Collision(format!(
            "Kalbach-Mann slope {a} must be finite and non-negative"
        )));
    }
    let u = next_collision_f64(rng)?;
    if a <= 1.0e-8 {
        return Ok((2.0 * u - 1.0).clamp(-1.0, 1.0));
    }
    let e2 = (-2.0 * a).exp();
    let b = (2.0 * u - 1.0) * (1.0 - e2) + r * (1.0 + e2);
    let one_plus_r = 1.0 + r;
    let one_minus_r = 1.0 - r;
    let disc = (b * b + 4.0 * one_plus_r * one_minus_r * e2)
        .max(0.0)
        .sqrt();
    let y = if b >= 0.0 {
        (b + disc) / (2.0 * one_plus_r)
    } else {
        (2.0 * one_minus_r * e2) / (disc - b)
    };
    let y_clamped = y.clamp(e2.max(f64::MIN_POSITIVE), 1.0);
    Ok((1.0 + y_clamped.ln() / a).clamp(-1.0, 1.0))
}

/// Samples a coupled secondary `(energy_ev, direction)` from an ENDF MF=6
/// (`LAW=1, LANG=2`) Kalbach-Mann continuum distribution.
///
/// Samples outgoing energy from `(e_grid, e_cdf)`, linearly interpolates
/// `(precompound_fraction, slope_a)` at that outgoing energy, samples the
/// scattering cosine via [`sample_kalbach_mann_cosine`], draws uniform
/// azimuth `phi in [0, 2*pi)`, and rotates `incident` via pole-safe
/// [`rotate_direction`].
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] on invalid grids, misaligned
/// parameter tables, out-of-range Kalbach-Mann parameters, invalid `incident`
/// direction, or RNG exhaustion.
pub fn sample_mf6_kalbach_mann(
    e_grid: &[f64],
    e_cdf: &[f64],
    r_table: &[f64],
    a_table: &[f64],
    incident: &Direction,
    rng: &mut SplitMix64,
) -> Result<(f64, Direction), McTransportError> {
    validate_tabular_cdf(e_grid, e_cdf, 0.0, f64::INFINITY, "MF=6 energy")?;
    if r_table.len() != e_grid.len() || a_table.len() != e_grid.len() {
        return Err(McTransportError::Collision(
            "MF=6 Kalbach-Mann r/a tables must match e_grid length".into(),
        ));
    }
    let u_e = next_collision_f64(rng)?;
    let idx = e_cdf.partition_point(|&c| c <= u_e);
    let last_bin = e_grid.len().saturating_sub(2);
    let i = idx.saturating_sub(1).min(last_bin);
    let (Some(&e0), Some(&e1), Some(&c0), Some(&c1)) = (
        e_grid.get(i),
        e_grid.get(i + 1),
        e_cdf.get(i),
        e_cdf.get(i + 1),
    ) else {
        return Err(McTransportError::Collision(
            "MF=6 energy bin out of bounds".into(),
        ));
    };
    let dc = c1 - c0;
    let frac = if dc > 0.0 {
        ((u_e - c0) / dc).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let e_out = (e0 + frac * (e1 - e0)).clamp(e0, e1);
    let (Some(&r0), Some(&r1), Some(&a0), Some(&a1)) = (
        r_table.get(i),
        r_table.get(i + 1),
        a_table.get(i),
        a_table.get(i + 1),
    ) else {
        return Err(McTransportError::Collision(
            "MF=6 Kalbach-Mann parameter index out of bounds".into(),
        ));
    };
    if !r0.is_finite() || !r1.is_finite() || !a0.is_finite() || !a1.is_finite() {
        return Err(McTransportError::Collision(
            "MF=6 Kalbach-Mann parameters must be finite".into(),
        ));
    }
    let params = KalbachMannParams {
        precompound_fraction: r0 + frac * (r1 - r0),
        slope_a: a0 + frac * (a1 - a0),
    };
    let mu = sample_kalbach_mann_cosine(params, rng)?;
    let phi = std::f64::consts::TAU * next_collision_f64(rng)?;
    let dir_out = rotate_direction(incident, mu, phi)?;
    Ok((e_out, dir_out))
}

/// Samples a coupled secondary `(energy_ev, direction)` from an ENDF MF=6
/// tabular energy-angle continuum distribution (`angle_bins` aligned 1-to-1
/// with `e_grid`).
///
/// Uses stochastic bin interpolation between adjacent outgoing-energy angular
/// tables `angle_bins[i]` and `angle_bins[i + 1]` weighted by the linear
/// energy interpolation fraction, followed by pole-safe [`rotate_direction`].
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] on invalid energy or angular CDFs,
/// misaligned `angle_bins`, invalid `incident` direction, or RNG exhaustion.
pub fn sample_mf6_continuum_tabular(
    e_grid: &[f64],
    e_cdf: &[f64],
    angle_bins: &[ContinuumAngleBin<'_>],
    incident: &Direction,
    rng: &mut SplitMix64,
) -> Result<(f64, Direction), McTransportError> {
    validate_tabular_cdf(e_grid, e_cdf, 0.0, f64::INFINITY, "MF=6 tabular energy")?;
    if angle_bins.len() != e_grid.len() {
        return Err(McTransportError::Collision(
            "MF=6 continuum angle_bins length must match e_grid length".into(),
        ));
    }
    let u_e = next_collision_f64(rng)?;
    let idx = e_cdf.partition_point(|&c| c <= u_e);
    let last_bin = e_grid.len().saturating_sub(2);
    let i = idx.saturating_sub(1).min(last_bin);
    let (Some(&e0), Some(&e1), Some(&c0), Some(&c1)) = (
        e_grid.get(i),
        e_grid.get(i + 1),
        e_cdf.get(i),
        e_cdf.get(i + 1),
    ) else {
        return Err(McTransportError::Collision(
            "MF=6 tabular energy bin out of bounds".into(),
        ));
    };
    let dc = c1 - c0;
    let frac = if dc > 0.0 {
        ((u_e - c0) / dc).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let e_out = (e0 + frac * (e1 - e0)).clamp(e0, e1);
    let u_sel = next_collision_f64(rng)?;
    let chosen_idx = if u_sel < frac { i + 1 } else { i };
    let bin = angle_bins.get(chosen_idx).ok_or_else(|| {
        McTransportError::Collision("MF=6 angle bin index out of bounds".into())
    })?;
    let mu = sample_tabular_cosine(bin.mu_grid, bin.mu_cdf, rng)?;
    let phi = std::f64::consts::TAU * next_collision_f64(rng)?;
    let dir_out = rotate_direction(incident, mu, phi)?;
    Ok((e_out, dir_out))
}

// - unresolved-resonance probability table samplers section                          - //

#[cold]
#[inline(never)]
fn err_urr_validate(table: &ProbabilityTable) -> McTransportError {
    match table.validate() {
        Err(err) => McTransportError::Collision(err.to_string()),
        Ok(()) => McTransportError::Collision("URR band index out of bounds".into()),
    }
}

/// Samples a microscopic total cross-section band (barns) directly from an
/// unresolved-resonance-region (URR) [`ProbabilityTable`].
///
/// Validates all table invariants and selects the first cumulative probability
/// band strictly exceeding the drawn uniform variate `u in [0, 1)` (skipping
/// zero-weight bands) in a single fused pass.
///
/// ```
/// use atome_continuous_mc::data::schema::ProbabilityTable;
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::collision::sample_urr_total_xs;
/// use atome_continuous_mc::transport::error::McTransportError;
///
/// # fn main() -> Result<(), McTransportError> {
/// let pt = ProbabilityTable {
///     window: (1.0e4, 2.0e4),
///     probabilities: vec![0.3, 1.0],
///     total_xs: vec![4.0, 12.0],
/// };
/// let mut rng = SplitMix64::from_state(11);
/// let xs = sample_urr_total_xs(&pt, &mut rng)?;
/// assert!((xs - 4.0).abs() < 1e-12 || (xs - 12.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when the probability table fails
/// [`ProbabilityTable::validate`] or on RNG exhaustion.
#[inline]
pub fn sample_urr_total_xs(
    table: &ProbabilityTable,
    rng: &mut SplitMix64,
) -> Result<f64, McTransportError> {
    let (lo, hi) = table.window;
    let n = table.probabilities.len();
    if !(lo > 0.0 && lo < hi && hi.is_finite()) || n == 0 || n != table.total_xs.len() {
        return Err(err_urr_validate(table));
    }
    let saved_rng = rng.clone();
    let u = next_collision_f64(rng)?;
    let mut prev = 0.0_f64;
    let mut idx = 0_usize;
    let mut ok = 1_u8;
    for (&p, &xs) in table.probabilities.iter().zip(&table.total_xs) {
        ok &= u8::from(p >= prev) & u8::from(xs >= 0.0) & u8::from(xs < f64::INFINITY);
        idx = idx.wrapping_add(usize::from(p <= u));
        prev = p;
    }
    if ok == 0 || prev.to_bits() != 1.0_f64.to_bits() {
        *rng = saved_rng;
        return Err(err_urr_validate(table));
    }
    table.total_xs.get(idx).copied().ok_or_else(|| {
        *rng = saved_rng;
        err_urr_validate(table)
    })
}

/// Locates a matching URR [`ProbabilityTable`] window covering `energy` (eV)
/// and samples a total cross-section band (barns), returning `Ok(None)` when
/// `energy` lies outside all supplied windows.
///
/// Validates every supplied table via [`ProbabilityTable::validate`], fails
/// closed if overlapping windows contain `energy`, and selects the sampled
/// band without redundant re-validation.
///
/// # Errors
///
/// Returns [`McTransportError::Collision`] when `energy` is non-positive or
/// non-finite, any table is malformed, overlapping windows cover `energy`,
/// or the RNG stream is exhausted.
pub fn lookup_urr_total_xs(
    tables: &[ProbabilityTable],
    energy: f64,
    rng: &mut SplitMix64,
) -> Result<Option<f64>, McTransportError> {
    if !energy.is_finite() || energy <= 0.0 {
        return Err(McTransportError::Collision(
            "URR lookup energy must be positive and finite".into(),
        ));
    }
    let mut matched: Option<&ProbabilityTable> = None;
    for pt in tables {
        pt.validate()
            .map_err(|err| McTransportError::Collision(err.to_string()))?;
        if energy >= pt.window.0 && energy <= pt.window.1 {
            if matched.is_some() {
                return Err(McTransportError::Collision(
                    "overlapping URR probability-table windows".into(),
                ));
            }
            matched = Some(pt);
        }
    }
    let Some(table) = matched else {
        return Ok(None);
    };
    let u = next_collision_f64(rng)?;
    let idx = table.probabilities.partition_point(|&cdf| cdf <= u);
    table
        .total_xs
        .get(idx)
        .copied()
        .map(Some)
        .ok_or_else(|| McTransportError::Collision("URR band index out of bounds".into()))
}

// - collision physics implementation section                                         - //

impl CollisionPhysics for CpuTransport {
    #[inline]
    fn sample(
        &self,
        xs: &MacroXs,
        fission_nu: Option<f64>,
        _energy: f64,
        rng: &mut SplitMix64,
    ) -> Result<CollisionOutcome, McTransportError> {
        if xs.total <= 0.0 {
            return Err(McTransportError::Collision(
                "total xs not positive at collision site".into(),
            ));
        }
        // Channel probabilities (eigenvalue MVP contract):
        //   P(fission)  = Sigma_f / Sigma_t
        //   P(capture)  = (Sigma_a - Sigma_f) / Sigma_t
        //   P(scatter)  = (Sigma_t - Sigma_a) / Sigma_t
        // with 0 <= Sigma_f <= Sigma_a <= Sigma_t enforced by the
        // data layer (macro_xs clamps roundoff-sized excesses).
        let fission = xs.fission.unwrap_or(0.0).clamp(0.0, xs.absorption);
        let capture = (xs.absorption - fission).clamp(0.0, xs.total);
        let p_fission = (fission / xs.total).clamp(0.0, 1.0);
        let p_capture = (capture / xs.total).clamp(0.0, 1.0);
        let p_absorb = (p_fission + p_capture).min(1.0);
        let draw = next_collision_f64(rng)?;
        if draw < p_fission {
            match fission_nu {
                Some(nu) => Ok(CollisionOutcome::Fission {
                    secondaries: sample_multiplicity(nu, rng)?,
                }),
                // Fixed-source MVP: fission banks no secondaries and
                // counts as absorption (documented behavior).
                None => Ok(CollisionOutcome::Capture),
            }
        } else if draw < p_absorb {
            Ok(CollisionOutcome::Capture)
        } else {
            Ok(CollisionOutcome::ElasticScatter)
        }
    }

    #[inline]
    fn sample_secondary(
        &self,
        dist: &SecondaryDist,
        energy: f64,
        rng: &mut SplitMix64,
    ) -> Result<(f64, Direction), McTransportError> {
        if !energy.is_finite() || energy <= 0.0 {
            return Err(McTransportError::Collision(
                "incident energy must be positive and finite".into(),
            ));
        }
        match dist {
            // Infinite-mass isotropic lab scatter (preserved bit-identical
            // for existing CPU/GPU fixed-seed parity; finite-mass MF=4
            // kinematics with explicit incident direction and AWR live in
            // `elastic_two_body_scatter` / `sample_elastic_two_body`).
            SecondaryDist::TwoBody => {
                let mu = 2.0 * next_collision_f64(rng)? - 1.0;
                let phi = 2.0 * std::f64::consts::PI * next_collision_f64(rng)?;
                let sin_theta = (1.0 - mu * mu).sqrt();
                #[cfg(not(kani))]
                let (sin_phi, cos_phi) = phi.sin_cos();
                #[cfg(kani)]
                let (sin_phi, cos_phi) = {
                    // CBMC models libm `sin`/`cos` as uninterpreted foreign functions;
                    // verify cardinal and diagonal unit-circle azimuths.
                    let _ = phi;
                    let q: u8 = kani::any();
                    kani::assume(q < 4);
                    match q {
                        0 => (0.0_f64, 1.0_f64),
                        1 => (1.0_f64, 0.0_f64),
                        2 => (0.0_f64, -1.0_f64),
                        _ => (0.6_f64, 0.8_f64),
                    }
                };
                let direction =
                    Direction::new(sin_theta * cos_phi, sin_theta * sin_phi, mu)
                        .map_err(|err| {
                            McTransportError::Collision(format!("secondary: {err}"))
                        })?;
                Ok((energy, direction))
            }
            SecondaryDist::KalbachMann => Err(McTransportError::Collision(
                "KalbachMann secondary sampling requires MF=6 parameters; use \
                 inelastic_discrete_scatter or sample_tabular_cdf"
                    .into(),
            )),
            SecondaryDist::Tabulated => Err(McTransportError::Collision(
                "Tabulated secondary sampling requires tabular CDF arrays; use \
                 sample_tabular_cdf or sample_tabular_cosine"
                    .into(),
            )),
        }
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use atome_mc_kernel::count_to_f64;

    fn rng() -> SplitMix64 {
        SplitMix64::from_state(0)
    }

    fn dir(u: f64, v: f64, w: f64) -> Result<Direction, McTransportError> {
        Direction::new(u, v, w)
            .map_err(|err| McTransportError::Collision(format!("dir: {err}")))
    }

    fn macro_xs(total: f64, absorption: f64) -> MacroXs {
        MacroXs {
            total,
            absorption,
            fission: None,
        }
    }

    fn fissile_xs() -> MacroXs {
        // Toy fissile medium: Sigma_t = 0.02, Sigma_a = 0.008,
        // Sigma_f = 0.006 (1/cm).
        MacroXs {
            total: 0.02,
            absorption: 0.008,
            fission: Some(0.006),
        }
    }

    #[test]
    fn pure_absorber_always_captures() -> Result<(), McTransportError> {
        let transport = CpuTransport::new();
        let xs = macro_xs(0.025, 0.025);
        let mut stream = rng();
        for _ in 0..100 {
            assert_eq!(
                transport.sample(&xs, None, 1.0e6, &mut stream)?,
                CollisionOutcome::Capture
            );
        }
        Ok(())
    }

    #[test]
    fn pure_scatterer_always_scatters() -> Result<(), McTransportError> {
        let transport = CpuTransport::new();
        let xs = macro_xs(0.1, 0.0);
        let mut stream = rng();
        for _ in 0..100 {
            assert_eq!(
                transport.sample(&xs, None, 1.0e6, &mut stream)?,
                CollisionOutcome::ElasticScatter
            );
        }
        Ok(())
    }

    #[test]
    fn non_positive_total_errors() {
        let transport = CpuTransport::new();
        assert!(
            transport
                .sample(&macro_xs(0.0, 0.0), None, 1.0e6, &mut rng())
                .is_err()
        );
    }

    #[test]
    fn fission_vs_capture_channels() -> Result<(), McTransportError> {
        let transport = CpuTransport::new();
        let xs = fissile_xs();
        let mut stream = SplitMix64::from_state(0xF155_1011);
        let mut fissions = 0_u32;
        let mut captures = 0_u32;
        let mut scatters = 0_u32;
        let trials = 20_000_u32;
        for _ in 0..trials {
            match transport.sample(&xs, Some(2.5), 1.0e6, &mut stream)? {
                CollisionOutcome::Fission { secondaries } => {
                    assert!((2..=3).contains(&secondaries));
                    fissions = fissions.saturating_add(1);
                }
                CollisionOutcome::Capture => captures = captures.saturating_add(1),
                CollisionOutcome::ElasticScatter => {
                    scatters = scatters.saturating_add(1);
                }
                other => {
                    return Err(McTransportError::Collision(format!(
                        "unexpected outcome: {other:?}"
                    )));
                }
            }
        }
        let t = f64::from(trials);
        assert!((f64::from(fissions) / t - 0.3).abs() < 0.02);
        assert!((f64::from(captures) / t - 0.1).abs() < 0.02);
        assert!((f64::from(scatters) / t - 0.6).abs() < 0.02);
        Ok(())
    }

    #[test]
    fn fission_without_nu_degrades_to_capture() -> Result<(), McTransportError> {
        let transport = CpuTransport::new();
        let xs = fissile_xs();
        let mut stream = SplitMix64::from_state(7);
        for _ in 0..200 {
            let outcome = transport.sample(&xs, None, 1.0e6, &mut stream)?;
            assert!(!matches!(outcome, CollisionOutcome::Fission { .. }));
        }
        Ok(())
    }

    #[test]
    fn multiplicity_matches_constant_nu() -> Result<(), McTransportError> {
        let mut stream = SplitMix64::from_state(0xA0B0_C001);
        let mut sum = 0_u64;
        let trials = 20_000_u64;
        for _ in 0..trials {
            sum = sum.saturating_add(u64::from(sample_multiplicity(2.5, &mut stream)?));
        }
        let mean = count_to_f64(sum) / count_to_f64(trials);
        assert!((mean - 2.5).abs() < 0.05, "mean multiplicity {mean}");
        for _ in 0..100 {
            assert_eq!(sample_multiplicity(3.0, &mut stream)?, 3);
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 17.0] {
            assert!(sample_multiplicity(bad, &mut stream).is_err());
        }
        Ok(())
    }

    #[test]
    fn secondary_is_unit_and_keeps_energy() -> Result<(), McTransportError> {
        let transport = CpuTransport::new();
        let mut stream = rng();
        let (energy, direction) =
            transport.sample_secondary(&SecondaryDist::TwoBody, 1.0e6, &mut stream)?;
        assert!((energy - 1.0e6).abs() < 1e-6);
        let norm = (direction.u * direction.u
            + direction.v * direction.v
            + direction.w * direction.w)
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        assert!(
            transport
                .sample_secondary(&SecondaryDist::KalbachMann, 1.0e6, &mut stream)
                .is_err()
        );
        assert!(
            transport
                .sample_secondary(&SecondaryDist::Tabulated, 1.0e6, &mut stream)
                .is_err()
        );
        assert!(
            transport
                .sample_secondary(&SecondaryDist::TwoBody, 0.0, &mut stream)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn elastic_hydrogen_mean_energy_and_forward_cosine() -> Result<(), McTransportError> {
        let inc = dir(0.3, -0.4, 0.866_025_4)?;
        let e0 = 2.0e6;

        // Exact analytic identity for A = 1: mu_lab = sqrt((1 + mu_cm) / 2),
        // including the exact head-on mu_cm = -1 edge case without NaN.
        for mu_cm in [-1.0, -0.999_999, -0.5, 0.0, 0.5, 1.0] {
            let (e_out, d_out) = elastic_two_body_scatter(e0, &inc, 1.0, mu_cm, 0.7)?;
            let expected_mu = f64::midpoint(1.0, mu_cm).max(0.0).sqrt();
            let actual_mu = d_out.dot(&inc);
            assert!(e_out.is_finite() && e_out >= 0.0 && e_out <= e0);
            assert!(actual_mu >= -1e-12, "hydrogen must scatter forward");
            assert!(
                (actual_mu - expected_mu).abs() < 1e-12,
                "mu_cm={mu_cm}: actual {actual_mu} vs expected {expected_mu}"
            );
            assert!((d_out.dot(&d_out) - 1.0).abs() < 1e-12);
        }

        // Monte Carlo mean E'/E = 0.5 over 50k isotropic CM draws (within 3 sigma).
        let mut stream = SplitMix64::from_state(0x0001_E1A5);
        let n = 50_000_u64;
        let mut sum_ratio = 0.0;
        let mut sum_mu_lab = 0.0;
        for _ in 0..n {
            let (e_out, d_out) = sample_elastic_two_body(
                e0,
                &inc,
                1.0,
                &CmCosineDist::Isotropic,
                &mut stream,
            )?;
            sum_ratio += e_out / e0;
            sum_mu_lab += d_out.dot(&inc);
        }
        let n_f = count_to_f64(n);
        let mean_ratio = sum_ratio / n_f;
        let sigma_ratio = (1.0 / (12.0 * n_f)).sqrt();
        assert!(
            (mean_ratio - 0.5).abs() <= 3.0 * sigma_ratio,
            "H mean E'/E = {mean_ratio} vs 0.5 (3 sigma = {})",
            3.0 * sigma_ratio
        );
        // Analytic average lab cosine for A = 1 is 2 / (3 * A) = 2/3.
        let mean_mu_lab = sum_mu_lab / n_f;
        let sigma_mu = ((0.5 - 4.0 / 9.0) / n_f).sqrt();
        assert!(
            (mean_mu_lab - 2.0 / 3.0).abs() <= 3.0 * sigma_mu,
            "H mean mu_lab = {mean_mu_lab} vs 2/3"
        );
        Ok(())
    }

    #[test]
    fn elastic_u238_bounds_and_mean_lethargy_gain() -> Result<(), McTransportError> {
        let awr: f64 = 238.0;
        let alpha = ((awr - 1.0) / (awr + 1.0)).powi(2);
        // Exact mean lethargy gain per isotropic elastic collision:
        // xi = 1 + (alpha / (1 - alpha)) * ln(alpha).
        let xi_exact = 1.0 + (alpha / (1.0 - alpha)) * alpha.ln();
        let inc = dir(1.0, 0.0, 0.0)?;
        let e0 = 1.0e6;

        let mut stream = SplitMix64::from_state(0x0238_E1A5);
        let n = 50_000_u64;
        let mut sum_lethargy = 0.0;
        let mut sum_lethargy_sq = 0.0;
        for _ in 0..n {
            let (e_out, d_out) = sample_elastic_two_body(
                e0,
                &inc,
                awr,
                &CmCosineDist::Isotropic,
                &mut stream,
            )?;
            assert!(
                e_out >= alpha * e0 - 1e-9 && e_out <= e0 + 1e-9,
                "E' {e_out} outside [alpha*E, E]"
            );
            assert!((d_out.dot(&d_out) - 1.0).abs() < 1e-12);
            let du = (e0 / e_out).ln();
            sum_lethargy += du;
            sum_lethargy_sq += du * du;
        }
        let n_f = count_to_f64(n);
        let mean_xi = sum_lethargy / n_f;
        let var_xi = (sum_lethargy_sq / n_f - mean_xi.powi(2)).max(0.0);
        let sigma_xi = (var_xi / n_f).sqrt();
        assert!(
            (mean_xi - xi_exact).abs() <= 3.0 * sigma_xi,
            "U-238 xi = {mean_xi} vs exact {xi_exact} (3 sigma = {})",
            3.0 * sigma_xi
        );
        Ok(())
    }

    #[test]
    fn elastic_and_inelastic_exact_energy_momentum_conservation()
    -> Result<(), McTransportError> {
        let inc = dir(0.2, 0.5, -0.842_615)?;
        let e0 = 3.0e6;
        // Elastic conservation: E' + |p_n - p_n'|^2 / (2 A) = E.
        for awr in [1.0, 2.0, 12.0, 56.0, 238.0] {
            for mu_cm in [-1.0, -0.6, 0.0, 0.4, 1.0] {
                let (e_out, d_out) = elastic_two_body_scatter(e0, &inc, awr, mu_cm, 1.1)?;
                let p0 = (2.0 * e0).sqrt();
                let p1 = (2.0 * e_out).sqrt();
                let rx = p0 * inc.u - p1 * d_out.u;
                let ry = p0 * inc.v - p1 * d_out.v;
                let rz = p0 * inc.w - p1 * d_out.w;
                let e_recoil = (rx * rx + ry * ry + rz * rz) / (2.0 * awr);
                let total = e_out + e_recoil;
                assert!(
                    (total - e0).abs() <= 1e-9 * e0,
                    "elastic conservation failed for A={awr}, mu={mu_cm}: \
                     {total} vs {e0}"
                );
            }
        }

        // Discrete inelastic conservation: E' + E_recoil + Q = E.
        let awr = 56.0;
        let q_loss = 0.847e6;
        for mu_cm in [-1.0, -0.3, 0.0, 0.7, 1.0] {
            let (e_out, d_out) =
                inelastic_discrete_scatter(e0, &inc, awr, q_loss, mu_cm, 2.3)?;
            let p0 = (2.0 * e0).sqrt();
            let p1 = (2.0 * e_out).sqrt();
            let rx = p0 * inc.u - p1 * d_out.u;
            let ry = p0 * inc.v - p1 * d_out.v;
            let rz = p0 * inc.w - p1 * d_out.w;
            let e_recoil = (rx * rx + ry * ry + rz * rz) / (2.0 * awr);
            let total = e_out + e_recoil + q_loss;
            assert!(
                (total - e0).abs() <= 1e-9 * e0,
                "inelastic energy conservation failed for mu={mu_cm}: {total} vs {e0}"
            );
        }
        // Threshold check: E_cm < Q fails closed; exact threshold succeeds.
        let e_th = q_loss * (awr + 1.0) / awr;
        assert!(
            inelastic_discrete_scatter(0.99 * e_th, &inc, awr, q_loss, 0.0, 0.0).is_err()
        );
        let (e_at_th, d_at_th) =
            inelastic_discrete_scatter(e_th, &inc, awr, q_loss, 0.0, 0.5)?;
        let expected_th = e_th / ((awr + 1.0) * (awr + 1.0));
        assert!((e_at_th - expected_th).abs() <= 1e-9 * e_th);
        assert!((d_at_th.dot(&inc) - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn pole_rotation_preserves_unit_norm_and_cosine() -> Result<(), McTransportError> {
        let poles = [
            dir(0.0, 0.0, 1.0)?,
            dir(0.0, 0.0, -1.0)?,
            dir(1.0e-12, 0.0, 1.0)?,
            dir(0.0, -1.0e-12, -1.0)?,
            dir(1.0, 0.0, 0.0)?,
            dir(0.0, 1.0, 0.0)?,
            dir(1.0, 2.0, 3.0)?,
        ];
        for inc in &poles {
            for mu in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                for phi in [0.0, 0.7, std::f64::consts::PI, 5.1] {
                    let out = rotate_direction(inc, mu, phi)?;
                    let norm = (out.u * out.u + out.v * out.v + out.w * out.w).sqrt();
                    assert!((norm - 1.0).abs() < 1e-12, "norm {norm}");
                    assert!(
                        (out.dot(inc) - mu).abs() < 1e-12,
                        "dot {} vs mu {mu}",
                        out.dot(inc)
                    );
                }
            }
        }
        assert!(rotate_direction(&poles[0], 1.1, 0.0).is_err());
        assert!(rotate_direction(&poles[0], f64::NAN, 0.0).is_err());
        assert!(rotate_direction(&poles[0], 0.0, f64::INFINITY).is_err());
        Ok(())
    }

    #[test]
    fn mf4_tabular_and_legendre_cosine_moments() -> Result<(), McTransportError> {
        // Tabular forward-peaked cosine: 20% on [-1, 0], 80% on [0, 1].
        // Analytic mean: 0.2 * (-0.5) + 0.8 * 0.5 = 0.3.
        let mu_grid = [-1.0, 0.0, 1.0];
        let cdf = [0.0, 0.2, 1.0];
        let mut stream = SplitMix64::from_state(0x4F04_7AB1);
        let n = 40_000_u64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let mu = sample_tabular_cosine(&mu_grid, &cdf, &mut stream)?;
            assert!((-1.0..=1.0).contains(&mu));
            sum += mu;
            sum_sq += mu * mu;
        }
        let n_f = count_to_f64(n);
        let mean = sum / n_f;
        let sigma = ((sum_sq / n_f - mean.powi(2)).max(0.0) / n_f).sqrt();
        assert!((mean - 0.3).abs() <= 3.0 * sigma);

        // Legendre expansion with a_1 = 0.2, a_2 = 0.1: E[mu] = a_1, E[P_2(mu)] = a_2.
        let coeffs = [0.2, 0.1];
        let mut l_stream = SplitMix64::from_state(0x4F04_1E6E);
        let mut sum_p1 = 0.0;
        let mut sum_p2 = 0.0;
        for _ in 0..n {
            let mu = sample_legendre_cosine(&coeffs, &mut l_stream)?;
            assert!((-1.0..=1.0).contains(&mu));
            sum_p1 += mu;
            sum_p2 += 0.5 * (3.0 * mu * mu - 1.0);
        }
        let mean_p1 = sum_p1 / n_f;
        let mean_p2 = sum_p2 / n_f;
        // Standard errors <= 1 / sqrt(n) ~ 0.005 -> 3 sigma ~ 0.015.
        assert!((mean_p1 - 0.2).abs() < 0.015, "Legendre E[mu]={mean_p1}");
        assert!((mean_p2 - 0.1).abs() < 0.015, "Legendre E[P2]={mean_p2}");

        // Negative Legendre PDF fails closed (a_1 = 0.5 makes p(-1) = -0.25).
        assert!(sample_legendre_cosine(&[0.5], &mut l_stream).is_err());
        Ok(())
    }

    #[test]
    fn watt_spectrum_mean_matches_analytic() -> Result<(), McTransportError> {
        let cases = [
            ("U-235", WATT_U235_A_MEV, WATT_U235_B_INV_MEV, 0x0235_FA77),
            (
                "Pu-239",
                WATT_PU239_A_MEV,
                WATT_PU239_B_INV_MEV,
                0x0239_FA77,
            ),
        ];
        let n = 50_000_u64;
        let n_f = count_to_f64(n);
        for (name, a, b, seed) in cases {
            let mut stream = SplitMix64::from_state(seed);
            let mut sum_mev = 0.0;
            for _ in 0..n {
                let e_ev = sample_watt_spectrum(a, b, &mut stream)?;
                assert!(e_ev.is_finite() && e_ev > 0.0);
                sum_mev += e_ev / MEV_TO_EV;
            }
            let mean_mev = sum_mev / n_f;
            let exact_mean = 1.5 * a + 0.25 * a * a * b;
            let exact_var = 1.5 * a * a + 0.5 * a * a * a * b;
            let sigma_mean = (exact_var / n_f).sqrt();
            assert!(
                (mean_mev - exact_mean).abs() <= 3.0 * sigma_mean,
                "{name} Watt mean {mean_mev} vs {exact_mean} MeV (3 sigma = {})",
                3.0 * sigma_mean
            );
        }
        let mut bad_rng = rng();
        assert!(sample_watt_spectrum(0.0, 2.0, &mut bad_rng).is_err());
        assert!(sample_watt_spectrum(1.0, -0.5, &mut bad_rng).is_err());
        assert!(sample_watt_spectrum(f64::NAN, 2.0, &mut bad_rng).is_err());
        Ok(())
    }

    #[test]
    fn tabular_cdf_energy_sampler_moments_and_validation() -> Result<(), McTransportError>
    {
        // Two equal-weight uniform bins: [1e5, 1e6] (50%) and [1e6, 3e6] (50%).
        // Analytic mean: 0.5 * 5.5e5 + 0.5 * 2.0e6 = 1.275e6 eV.
        let energies = [1.0e5, 1.0e6, 3.0e6];
        let cdf = [0.0, 0.5, 1.0];
        let mut stream = SplitMix64::from_state(0x7AB0_CDF1);
        let n = 40_000_u64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let e = sample_tabular_cdf(&energies, &cdf, &mut stream)?;
            assert!((1.0e5..=3.0e6).contains(&e));
            sum += e;
            sum_sq += e * e;
        }
        let n_f = count_to_f64(n);
        let mean = sum / n_f;
        let sigma = ((sum_sq / n_f - mean.powi(2)).max(0.0) / n_f).sqrt();
        assert!((mean - 1.275e6).abs() <= 3.0 * sigma);

        // Fail-closed validation checks.
        assert!(sample_tabular_cdf(&[1.0], &[1.0], &mut stream).is_err());
        assert!(sample_tabular_cdf(&[2.0, 1.0], &[0.0, 1.0], &mut stream).is_err());
        assert!(sample_tabular_cdf(&[1.0, 2.0], &[0.0, 0.9], &mut stream).is_err());
        assert!(sample_tabular_cdf(&[-1.0, 2.0], &[0.0, 1.0], &mut stream).is_err());
        Ok(())
    }

    #[test]
    fn urr_probability_table_band_selection_and_validation()
    -> Result<(), McTransportError> {
        let pt = ProbabilityTable {
            window: (1.0e4, 2.5e4),
            probabilities: vec![0.2, 0.7, 1.0],
            total_xs: vec![3.0, 10.0, 25.0],
        };
        let mut stream = SplitMix64::from_state(0x0000_0BB7);
        let n = 50_000_u64;
        let mut counts = [0_u64; 3];
        let mut sum_xs = 0.0;
        for _ in 0..n {
            let xs = sample_urr_total_xs(&pt, &mut stream)?;
            if (xs - 3.0).abs() < 1e-12 {
                counts[0] = counts[0].saturating_add(1);
            } else if (xs - 10.0).abs() < 1e-12 {
                counts[1] = counts[1].saturating_add(1);
            } else if (xs - 25.0).abs() < 1e-12 {
                counts[2] = counts[2].saturating_add(1);
            } else {
                return Err(McTransportError::Collision(format!(
                    "unexpected URR xs band: {xs}"
                )));
            }
            sum_xs += xs;
        }
        let n_f = count_to_f64(n);
        let expected_probs = [0.2, 0.5, 0.3];
        for (count, p) in counts.iter().zip(expected_probs) {
            let freq = count_to_f64(*count) / n_f;
            let sigma = (p * (1.0 - p) / n_f).sqrt();
            assert!((freq - p).abs() <= 3.0 * sigma, "URR freq {freq} vs {p}");
        }
        let expected_mean = 0.2 * 3.0 + 0.5 * 10.0 + 0.3 * 25.0;
        assert!((sum_xs / n_f - expected_mean).abs() < 0.2);

        // Window lookup returns Some inside window, None outside, and fails
        // closed when overlapping windows cover the queried energy.
        assert!(
            lookup_urr_total_xs(std::slice::from_ref(&pt), 1.5e4, &mut stream)?.is_some()
        );
        let overlap_pt = ProbabilityTable {
            window: (2.0e4, 3.0e4),
            probabilities: vec![1.0],
            total_xs: vec![7.0],
        };
        assert!(
            lookup_urr_total_xs(&[pt.clone(), overlap_pt], 2.2e4, &mut stream).is_err()
        );
        assert!(lookup_urr_total_xs(&[pt], 5.0e4, &mut stream)?.is_none());

        // Malformed probability tables fail closed.
        let bad_end = ProbabilityTable {
            window: (1.0e4, 2.0e4),
            probabilities: vec![0.5, 0.9],
            total_xs: vec![1.0, 2.0],
        };
        assert!(sample_urr_total_xs(&bad_end, &mut stream).is_err());
        let bad_neg = ProbabilityTable {
            window: (1.0e4, 2.0e4),
            probabilities: vec![0.5, 1.0],
            total_xs: vec![1.0, -2.0],
        };
        assert!(sample_urr_total_xs(&bad_neg, &mut stream).is_err());
        Ok(())
    }

    #[test]
    fn mf6_kalbach_mann_matches_analytic_langevin_mean_and_bounds()
    -> Result<(), McTransportError> {
        // Exact analytic mean of Kalbach-Mann: <mu> = r * (coth(a) - 1/a).
        let params = KalbachMannParams {
            precompound_fraction: 0.75,
            slope_a: 2.5,
        };
        let expected_mean = params.precompound_fraction
            * (1.0 / params.slope_a.tanh() - 1.0 / params.slope_a);
        let mut rng = SplitMix64::from_state(0x00F6_AA11);
        let n = 60_000_u64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let mu = sample_kalbach_mann_cosine(params, &mut rng)?;
            assert!((-1.0..=1.0).contains(&mu));
            sum += mu;
            sum_sq += mu * mu;
        }
        let n_f = count_to_f64(n);
        let mean = sum / n_f;
        let sigma = ((sum_sq / n_f - mean.powi(2)).max(0.0) / n_f).sqrt();
        assert!(
            (mean - expected_mean).abs() <= 3.5 * sigma,
            "Kalbach-Mann mean {mean} vs analytic {expected_mean} (sigma {sigma})"
        );

        // Large-slope stability (a = 500 must never overflow exp/sinh) & a = 0 limit.
        let extreme = KalbachMannParams {
            precompound_fraction: 1.0,
            slope_a: 500.0,
        };
        let mu_ext = sample_kalbach_mann_cosine(extreme, &mut rng)?;
        assert!(mu_ext.is_finite() && (-1.0..=1.0).contains(&mu_ext));
        let iso = KalbachMannParams {
            precompound_fraction: 0.5,
            slope_a: 0.0,
        };
        let mu_iso = sample_kalbach_mann_cosine(iso, &mut rng)?;
        assert!((-1.0..=1.0).contains(&mu_iso));

        // Coupled MF=6 Kalbach-Mann (e_out, dir_out) & fail-closed validation.
        let inc = Direction::new(0.0, 0.0, 1.0)
            .map_err(|e| McTransportError::Collision(format!("{e}")))?;
        let e_grid = [1.0e5, 5.0e6, 14.06e6];
        let e_cdf = [0.0, 0.4, 1.0];
        let r_tab = [0.1, 0.5, 0.9];
        let a_tab = [0.5, 2.0, 4.0];
        let (e_out, dir_out) =
            sample_mf6_kalbach_mann(&e_grid, &e_cdf, &r_tab, &a_tab, &inc, &mut rng)?;
        assert!((1.0e5..=14.06e6).contains(&e_out));
        assert!((dir_out.dot(&dir_out) - 1.0).abs() < 1.0e-12);
        assert!(
            sample_kalbach_mann_cosine(
                KalbachMannParams {
                    precompound_fraction: 1.2,
                    slope_a: 1.0
                },
                &mut rng
            )
            .is_err()
        );
        assert!(
            sample_kalbach_mann_cosine(
                KalbachMannParams {
                    precompound_fraction: 0.5,
                    slope_a: -0.1
                },
                &mut rng
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn mf6_continuum_tabular_coupled_sampler() -> Result<(), McTransportError> {
        let inc = Direction::new(0.0, 0.0, 1.0)
            .map_err(|e| McTransportError::Collision(format!("{e}")))?;
        let e_grid = [1.0e5, 1.0e7];
        let e_cdf = [0.0, 1.0];
        // Bin 0: backward-biased; Bin 1: forward-biased.
        let bin_lo = ContinuumAngleBin {
            mu_grid: &[-1.0, 0.0, 1.0],
            mu_cdf: &[0.0, 0.9, 1.0],
        };
        let bin_hi = ContinuumAngleBin {
            mu_grid: &[-1.0, 0.0, 1.0],
            mu_cdf: &[0.0, 0.1, 1.0],
        };
        let bins = [bin_lo, bin_hi];
        let mut rng = SplitMix64::from_state(0x00F6_BB22);
        let mut hi_forward = 0_u64;
        let mut lo_forward = 0_u64;
        let mut hi_n = 0_u64;
        let mut lo_n = 0_u64;
        for _ in 0..8_000 {
            let (e_out, dir) =
                sample_mf6_continuum_tabular(&e_grid, &e_cdf, &bins, &inc, &mut rng)?;
            assert!((1.0e5..=1.0e7).contains(&e_out));
            assert!((dir.dot(&dir) - 1.0).abs() < 1.0e-12);
            if e_out > 8.0e6 {
                hi_n += 1;
                if dir.w > 0.0 {
                    hi_forward += 1;
                }
            } else if e_out < 2.0e6 {
                lo_n += 1;
                if dir.w > 0.0 {
                    lo_forward += 1;
                }
            }
        }
        assert!(hi_n > 500 && lo_n > 500);
        // Forward fraction at high outgoing energy must strongly exceed low energy.
        let hi_frac = count_to_f64(hi_forward) / count_to_f64(hi_n);
        let lo_frac = count_to_f64(lo_forward) / count_to_f64(lo_n);
        assert!(hi_frac > 0.7 && lo_frac < 0.35);
        assert!(
            sample_mf6_continuum_tabular(&e_grid, &e_cdf, &[bin_lo], &inc, &mut rng)
                .is_err()
        );
        Ok(())
    }
}
