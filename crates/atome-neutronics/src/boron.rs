// SPDX-License-Identifier: MIT

//! Critical soluble boron concentration search (`ppm`) using verified bracketed Brent-Dekker
//! root finding ([`atome_kernel::BrentSearch`]).
//!
//! Provides a pure, non-mutating cross-section perturbation helper
//! [`apply_soluble_boron_macro_xs`] for adding soluble `B-10` absorption to water/moderator cells
//! and [`find_critical_boron_ppm`] for solving `k_eff(ppm) = target_keff` with fail-closed
//! bracket, finiteness, and convergence checks.
//!
//! # Examples
//!
//! ```
//! use atome_neutronics::BoronSearchConfig;
//!
//! let cfg = BoronSearchConfig::default();
//! assert!((cfg.target_keff - 1.0).abs() < 1.0e-12);
//! assert!(cfg.min_ppm >= 0.0 && cfg.max_ppm > cfg.min_ppm);
//! ```

use std::sync::Arc;

use atome_data::{MacroXsArrays, MacroXsField};
use atome_kernel::{BrentConfig, BrentError, BrentSearch};

use crate::NeutronicsError;
use crate::eigen::EigenSolution;

// - constants section                                                                - //

/// Default lower boron bracket `[ppm]`.
const DEFAULT_MIN_PPM: f64 = 0.0;
/// Default upper boron bracket `[ppm]`.
const DEFAULT_MAX_PPM: f64 = 4000.0;
/// Default eigenvalue tolerance `|k_eff - target_keff|`.
const DEFAULT_K_TOL: f64 = 1.0e-8;
/// Default boron concentration bracket tolerance `[ppm]`.
const DEFAULT_PPM_TOL: f64 = 1.0e-6;
/// Default maximum Brent iterations for critical boron search.
const DEFAULT_MAX_EVALS: usize = 64;

// - structures section                                                               - //

/// Configuration for [`find_critical_boron_ppm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoronSearchConfig {
    /// Target effective multiplication factor (default `1.0`).
    pub target_keff: f64,
    /// Lower boron concentration bracket `[ppm]` (`>= 0.0`, default `0.0`).
    pub min_ppm: f64,
    /// Upper boron concentration bracket `[ppm]` (`> min_ppm`, default `4000.0`).
    pub max_ppm: f64,
    /// Absolute eigenvalue residual tolerance `|k_eff - target_keff|` (default `1e-8`).
    pub k_tol: f64,
    /// Absolute boron concentration tolerance `[ppm]` (default `1e-6`).
    pub ppm_tol: f64,
    /// Maximum Brent-Dekker root-finding iterations (default `64`).
    pub max_evals: usize,
}

impl Default for BoronSearchConfig {
    // required functions
    fn default() -> Self {
        Self {
            target_keff: 1.0,
            min_ppm: DEFAULT_MIN_PPM,
            max_ppm: DEFAULT_MAX_PPM,
            k_tol: DEFAULT_K_TOL,
            ppm_tol: DEFAULT_PPM_TOL,
            max_evals: DEFAULT_MAX_EVALS,
        }
    }
}

/// Result returned by [`find_critical_boron_ppm`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoronSearchResult {
    /// Converged critical soluble boron concentration `[ppm]`.
    pub critical_ppm: f64,
    /// Effective multiplication factor evaluated at `critical_ppm`.
    pub keff: f64,
    /// Signed reactivity target residual `keff - target_keff`.
    pub keff_residual: f64,
    /// Number of eigenvalue evaluations performed during the search.
    pub evals: usize,
    /// Local differential boron worth `d(rho)/d(ppm)` `[pcm/ppm]` estimated from evaluated
    /// states bracketing or approaching `critical_ppm` (`None` if only one distinct point
    /// was evaluated).
    pub worth_pcm_per_ppm: Option<f64>,
    /// Eigenvalue solution corresponding to `critical_ppm`.
    pub solution: EigenSolution,
}

// - functions section                                                                - //

/// Validates [`BoronSearchConfig`] fields fail-closed.
fn validate_boron_config(cfg: &BoronSearchConfig) -> Result<(), NeutronicsError> {
    if !cfg.target_keff.is_finite() || cfg.target_keff <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid BoronSearchConfig target_keff {} (must be finite and > 0)",
            cfg.target_keff
        )));
    }
    if !cfg.min_ppm.is_finite() || cfg.min_ppm < 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid BoronSearchConfig min_ppm {} (must be finite and >= 0)",
            cfg.min_ppm
        )));
    }
    if !cfg.max_ppm.is_finite() || cfg.max_ppm <= cfg.min_ppm {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid BoronSearchConfig bracket [{}, {}] (require finite max_ppm > min_ppm)",
            cfg.min_ppm, cfg.max_ppm
        )));
    }
    if !cfg.k_tol.is_finite() || cfg.k_tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid BoronSearchConfig k_tol {} (must be finite and > 0)",
            cfg.k_tol
        )));
    }
    if !cfg.ppm_tol.is_finite() || cfg.ppm_tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid BoronSearchConfig ppm_tol {} (must be finite and > 0)",
            cfg.ppm_tol
        )));
    }
    if cfg.max_evals == 0 {
        return Err(NeutronicsError::InvalidInput(
            "invalid BoronSearchConfig max_evals 0 (must be >= 1)".to_string(),
        ));
    }
    Ok(())
}

/// Validates inputs for [`apply_soluble_boron_macro_xs`] fail-closed.
fn validate_boron_xs_inputs(
    base_xs: &MacroXsField,
    boron_cells: &[bool],
    sig_a_per_ppm: &[f64],
    ppm: f64,
) -> Result<usize, NeutronicsError> {
    base_xs.validate_shapes().map_err(|e| {
        NeutronicsError::InvalidInput(format!("base MacroXsField shape mismatch: {e}"))
    })?;
    let nc = base_xs.n_cells;
    let ng = base_xs.n_groups;
    if !ppm.is_finite() || ppm < 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid boron concentration ppm={ppm} (must be finite and >= 0)"
        )));
    }
    if boron_cells.len() != nc {
        return Err(NeutronicsError::InvalidInput(format!(
            "boron_cells length {} != base_xs.n_cells ({nc})",
            boron_cells.len()
        )));
    }
    if sig_a_per_ppm.len() != ng {
        return Err(NeutronicsError::InvalidInput(format!(
            "sig_a_per_ppm length {} != base_xs.n_groups ({ng})",
            sig_a_per_ppm.len()
        )));
    }
    for (g, &sa_ppm) in sig_a_per_ppm.iter().enumerate() {
        if !sa_ppm.is_finite() || sa_ppm < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid sig_a_per_ppm[{g}]={sa_ppm} (must be finite and >= 0)"
            )));
        }
    }
    nc.checked_mul(ng).ok_or_else(|| {
        NeutronicsError::InvalidInput("boron XS n_cells * n_groups overflow".to_string())
    })
}

/// Computes boron-perturbed `(sig_t, sig_tr, sig_t2, d0, d2, sig_a)` for one marked cell-group.
#[inline]
fn perturb_boron_entry(
    (cell, g): (usize, usize),
    base: (f64, f64, f64, f64),
    ppm: f64,
    sa_ppm: f64,
) -> Result<[f64; 6], NeutronicsError> {
    let (st_0, str_0, st2_0, sa_0) = base;
    let d_sa = ppm * sa_ppm;
    let st_n = st_0 + d_sa;
    let str_n = str_0 + d_sa;
    let st2_n = st2_0 + d_sa;
    let sa_n = sa_0 + d_sa;
    if !d_sa.is_finite()
        || !st_n.is_finite()
        || st_n <= 0.0
        || !str_n.is_finite()
        || str_n <= 0.0
        || !st2_n.is_finite()
        || st2_n <= 0.0
        || !sa_n.is_finite()
        || sa_n < 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid boron-perturbed XS at cell {cell}, group {g} \
             (ppm={ppm}, sig_t={st_n}, sig_tr={str_n}, sig_t2={st2_n}, sig_a={sa_n})"
        )));
    }
    let d0_n = 1.0 / (3.0 * str_n);
    let d2_n = 9.0 / (35.0 * st2_n);
    if !d0_n.is_finite() || d0_n <= 0.0 || !d2_n.is_finite() || d2_n <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid boron-perturbed diffusion coeffs at cell {cell}, group {g} \
             (d0={d0_n}, d2={d2_n})"
        )));
    }
    Ok([st_n, str_n, st2_n, d0_n, d2_n, sa_n])
}

/// Returns a pure, non-mutating copy of `base_xs` with soluble boron absorption
/// `ppm * sig_a_per_ppm[g]` `[cm^-1]` added on every cell where `boron_cells[cell]` is `true`.
///
/// On marked cells, `sig_a`, `sig_t`, `sig_tr`, and `sig_t2` are incremented by
/// `ppm * sig_a_per_ppm[g]`, and diffusion coefficients are recomputed consistently as
/// `d0 = 1.0 / (3.0 * sig_tr)` and `d2 = 9.0 / (35.0 * sig_t2)`. Unmarked cells and all other
/// cross-section arrays (including scattering CSR matrices) are preserved unchanged.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `base_xs` shapes fail validation, slice lengths
/// mismatch `n_cells`/`n_groups`, `ppm` or `sig_a_per_ppm` is negative or non-finite, or any
/// resulting cross section or diffusion coefficient is non-finite or non-positive.
#[allow(
    clippy::too_many_lines,
    reason = "preserves state-indexed MacroXsField compression while applying per-group boron delta"
)]
pub fn apply_soluble_boron_macro_xs(
    base_xs: &MacroXsField,
    boron_cells: &[bool],
    sig_a_per_ppm: &[f64],
    ppm: f64,
) -> Result<MacroXsField, NeutronicsError> {
    let n_cg = validate_boron_xs_inputs(base_xs, boron_cells, sig_a_per_ppm, ppm)?;
    let nc = base_xs.n_cells;
    let ng = base_xs.n_groups;
    let del = base_xs.delayed_groups;
    // Preserve state-indexed compression: perturb only unique (base_state, is_boron) pairs
    // (at most 2 * n_states states) instead of expanding n_cells copies per Brent evaluation.
    let n_base_states = base_xs.n_states();
    let mut state_pair_to_new: Vec<u32> = vec![u32::MAX; n_base_states * 2];
    let mut unique_pairs: Vec<(usize, bool, usize)> = Vec::new();
    let mut cell_to_state: Vec<u32> = Vec::with_capacity(nc);
    for (cell, &is_boron) in boron_cells.iter().enumerate() {
        let s = base_xs.state_of_cell(cell);
        let key = s * 2 + usize::from(is_boron);
        let mapped = state_pair_to_new[key];
        if mapped == u32::MAX {
            let new_idx = unique_pairs.len();
            let new_u32 = u32::try_from(new_idx).map_err(|_| {
                NeutronicsError::InvalidInput(
                    "boron state index overflows u32".to_owned(),
                )
            })?;
            state_pair_to_new[key] = new_u32;
            unique_pairs.push((s, is_boron, cell));
            cell_to_state.push(new_u32);
        } else {
            cell_to_state.push(mapped);
        }
    }

    let n_new = unique_pairs.len();
    let mut sig_t = Vec::with_capacity(n_new * ng);
    let mut sig_tr = Vec::with_capacity(n_new * ng);
    let mut sig_t2 = Vec::with_capacity(n_new * ng);
    let mut d0 = Vec::with_capacity(n_new * ng);
    let mut d2 = Vec::with_capacity(n_new * ng);
    let mut sig_a = Vec::with_capacity(n_new * ng);
    let mut nu_sig_f = Vec::with_capacity(n_new * ng);
    let mut kappa_prompt_sig_f = Vec::with_capacity(n_new * ng);
    let mut kappa_decay_sig_f = Vec::with_capacity(n_new * ng);
    let mut chi = Vec::with_capacity(n_new * ng);
    let mut chi_p = Vec::with_capacity(n_new * ng);
    let mut inv_vel = Vec::with_capacity(n_new * ng);
    let mut chi_d = Vec::with_capacity(n_new * del * ng);
    let mut beta_i = Vec::with_capacity(n_new * del);
    let mut sig_s0 = Vec::with_capacity(n_new);

    let (st_arr, str_arr, st2_arr) = (
        base_xs.state_sig_t(),
        base_xs.state_sig_tr(),
        base_xs.state_sig_t2(),
    );
    let (d0_arr, d2_arr, sa_arr) = (
        base_xs.state_d0(),
        base_xs.state_d2(),
        base_xs.state_sig_a(),
    );
    let (nsf_arr, kps_arr, kds_arr) = (
        base_xs.state_nu_sig_f(),
        base_xs.state_kappa_prompt_sig_f(),
        base_xs.state_kappa_decay_sig_f(),
    );
    let (chi_arr, chip_arr, chid_arr) = (
        base_xs.state_chi(),
        base_xs.state_chi_p(),
        base_xs.state_chi_d(),
    );
    let (beta_arr, iv_arr, s0_arr) = (
        base_xs.state_beta_i(),
        base_xs.state_inv_vel(),
        base_xs.state_sig_s0(),
    );

    let _ = n_cg;
    for &(s, is_boron, rep_cell) in &unique_pairs {
        let g_base = s * ng;
        for (g, &sa_ppm) in sig_a_per_ppm.iter().enumerate() {
            let idx = g_base + g;
            let [st_v, str_v, st2_v, d0_v, d2_v, sa_v] = if is_boron {
                perturb_boron_entry(
                    (rep_cell, g),
                    (st_arr[idx], str_arr[idx], st2_arr[idx], sa_arr[idx]),
                    ppm,
                    sa_ppm,
                )?
            } else {
                [
                    st_arr[idx],
                    str_arr[idx],
                    st2_arr[idx],
                    d0_arr[idx],
                    d2_arr[idx],
                    sa_arr[idx],
                ]
            };
            sig_t.push(st_v);
            sig_tr.push(str_v);
            sig_t2.push(st2_v);
            d0.push(d0_v);
            d2.push(d2_v);
            sig_a.push(sa_v);
            nu_sig_f.push(nsf_arr[idx]);
            kappa_prompt_sig_f.push(kps_arr[idx]);
            kappa_decay_sig_f.push(kds_arr[idx]);
            chi.push(chi_arr[idx]);
            chi_p.push(chip_arr[idx]);
            inv_vel.push(iv_arr[idx]);
        }
        let b_base = s * del;
        beta_i.extend_from_slice(&beta_arr[b_base..b_base + del]);
        let cd_base = s * del * ng;
        chi_d.extend_from_slice(&chid_arr[cd_base..cd_base + del * ng]);
        sig_s0.push(Arc::clone(&s0_arr[s]));
    }

    MacroXsField::from_state_arrays(
        cell_to_state,
        ng,
        del,
        MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f,
            kappa_prompt_sig_f,
            kappa_decay_sig_f,
            chi,
            chi_p,
            chi_d,
            beta_i,
            inv_vel,
            sig_s0,
        },
    )
    .map_err(|e| {
        NeutronicsError::InvalidInput(format!(
            "failed to construct boron MacroXsField: {e}"
        ))
    })
}

/// Estimates differential boron worth `d(rho)/d(ppm)` `[pcm/ppm]` using the two closest
/// distinct evaluated states around `root_ppm`.
fn estimate_differential_worth(root_ppm: f64, history: &[(f64, f64)]) -> Option<f64> {
    struct WorthPair {
        span: f64,
        p0: f64,
        k0: f64,
        p1: f64,
        k1: f64,
    }
    let mut best_pair: Option<WorthPair> = None;
    for i in 0..history.len() {
        for j in (i + 1)..history.len() {
            let (p0, k0) = history[i];
            let (p1, k1) = history[j];
            let dp = p1 - p0;
            if dp.abs() <= 1.0e-12 || k0 <= 0.0 || k1 <= 0.0 {
                continue;
            }
            let span = (p0 - root_ppm).abs().max((p1 - root_ppm).abs());
            let replace = match &best_pair {
                Some(bp) => span < bp.span,
                None => true,
            };
            if replace {
                best_pair = Some(WorthPair {
                    span,
                    p0,
                    k0,
                    p1,
                    k1,
                });
            }
        }
    }
    let bp = best_pair?;
    let worth = 1.0e5 * (1.0 / bp.k0 - 1.0 / bp.k1) / (bp.p1 - bp.p0);
    worth.is_finite().then_some(worth)
}

/// Searches for the critical soluble boron concentration `[ppm]` satisfying
/// `eval_eigen(ppm).keff == cfg.target_keff` via verified bracketed Brent-Dekker iteration
/// ([`atome_kernel::BrentSearch`]).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] for invalid search configuration or non-finite /
/// non-positive `keff` values, [`NeutronicsError::NonConverged`] when the bracket fails to straddle
/// `cfg.target_keff` (subcritical at `min_ppm` or supercritical at `max_ppm`) or iterations exceed
/// `cfg.max_evals`, or propagates any error returned by `eval_eigen`.
pub fn find_critical_boron_ppm<F>(
    cfg: &BoronSearchConfig,
    mut eval_eigen: F,
) -> Result<BoronSearchResult, NeutronicsError>
where
    F: FnMut(f64) -> Result<EigenSolution, NeutronicsError>,
{
    validate_boron_config(cfg)?;
    let brent_cfg = BrentConfig {
        x_tol: cfg.ppm_tol,
        f_tol: cfg.k_tol,
        max_iter: cfg.max_evals,
    };
    let mut history: Vec<(f64, f64)> = Vec::new();
    let mut best: Option<(f64, f64, EigenSolution)> = None;

    let sol = BrentSearch::solve(cfg.min_ppm, cfg.max_ppm, brent_cfg, |ppm| {
        let eig = eval_eigen(ppm)?;
        if !eig.keff.is_finite() || eig.keff <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "eval_eigen({ppm}) returned invalid keff={}",
                eig.keff
            )));
        }
        let residual = eig.keff - cfg.target_keff;
        history.push((ppm, eig.keff));
        let replace = match &best {
            Some((_, best_abs_r, _)) => residual.abs() < *best_abs_r,
            None => true,
        };
        if replace {
            best = Some((ppm, residual.abs(), eig));
        }
        Ok(residual)
    })
    .map_err(|err| match err {
        BrentError::Domain(e) => {
            NeutronicsError::InvalidInput(format!("boron Brent domain error: {e}"))
        }
        BrentError::Unbracketed { a, fa, b, fb } => {
            let reason = if fa < 0.0 && fb < 0.0 {
                "subcritical across entire bracket (even at min_ppm)"
            } else if fa > 0.0 && fb > 0.0 {
                "supercritical across entire bracket (even at max_ppm)"
            } else {
                "bracket endpoints share the same reactivity sign"
            };
            NeutronicsError::NonConverged(format!(
                "critical boron unbracketed on [{a}, {b}] ppm: \
                 k(min)={:.6}, k(max)={:.6}, target={:.6} ({reason})",
                cfg.target_keff + fa,
                cfg.target_keff + fb,
                cfg.target_keff
            ))
        }
        BrentError::NonConverged {
            best_x,
            best_f,
            evals,
        } => NeutronicsError::NonConverged(format!(
            "critical boron search did not converge in {evals} evaluations \
             (best_ppm={best_x:.6}, keff_residual={best_f:.3e})"
        )),
        BrentError::Eval(e) => e,
    })?;

    let solution = match best {
        Some((best_ppm, _, eig))
            if (best_ppm - sol.root).abs()
                <= f64::EPSILON * 16.0 * sol.root.abs().max(1.0) =>
        {
            eig
        }
        _ => eval_eigen(sol.root)?,
    };
    let keff = solution.keff;
    let worth_pcm_per_ppm = estimate_differential_worth(sol.root, &history);

    Ok(BoronSearchResult {
        critical_ppm: sol.root,
        keff,
        keff_residual: keff - cfg.target_keff,
        evals: sol.evals,
        worth_pcm_per_ppm,
        solution,
    })
}
