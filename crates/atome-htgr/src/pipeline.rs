// SPDX-License-Identifier: MIT

//! HTGR steady-state eigenvalue and Doppler / temperature reactivity coefficient pipelines.

use atome_data::{EigenTol, MacroXsField};
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
};

use crate::error::{HtgrError, Result};
use crate::model::HtgrCoreSpec;

// - structures section                                                               - //

/// Configuration for a steady-state multi-group HTGR eigenvalue run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtgrEigenConfig {
    /// Transport approximation (`P1` diffusion or `SP3`).
    pub mode: TransportMode,
    /// Relative `k_eff` convergence tolerance.
    pub k_tol: f64,
    /// Relative scalar flux residual tolerance.
    pub flux_tol: f64,
    /// Maximum outer eigenvalue iterations.
    pub max_outer: usize,
    /// When `true`, also solves the discrete algebraic adjoint eigenvalue problem.
    pub solve_adjoint: bool,
    /// Enables thermal upscatter sweeps in graphite-moderated spectra.
    pub allow_upscatter: bool,
    /// Uniform reference temperature `[K]`.
    pub temp_k: f64,
}

impl Default for HtgrEigenConfig {
    // required functions
    fn default() -> Self {
        let tol = EigenTol::production();
        Self {
            mode: TransportMode::TransportSp3,
            k_tol: tol.k_tol,
            flux_tol: tol.flux_tol,
            max_outer: 200,
            solve_adjoint: false,
            allow_upscatter: true,
            temp_k: 900.0,
        }
    }
}

/// Outputs produced by [`HtgrPipeline`] steady-state eigenvalue solves.
#[derive(Clone, Debug, PartialEq)]
pub struct HtgrEigenOutput {
    /// Forward effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Discrete adjoint multiplication factor when `solve_adjoint` is enabled.
    pub keff_adj: Option<f64>,
    /// Absolute eigenvalue duality mismatch `|k_adj - k_fwd| * 1e5` `[pcm]`.
    pub adj_mismatch_pcm: Option<f64>,
    /// Number of outer eigenvalue iterations performed.
    pub outer_iters: usize,
    /// Total 3D finite-volume cells.
    pub n_cells: usize,
    /// Number of energy groups `G`.
    pub n_groups: usize,
    /// Converged forward flux vector.
    pub flux_fwd: Vec<f64>,
    /// Converged discrete adjoint flux vector when requested.
    pub flux_adj: Option<Vec<f64>>,
}

/// Result of a two-temperature Doppler / isothermal reactivity coefficient evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DopplerCoeffResult {
    /// Lower fuel/core temperature `[K]`.
    pub t_low_k: f64,
    /// Higher fuel/core temperature `[K]`.
    pub t_high_k: f64,
    /// Forward `k_eff` at `t_low_k`.
    pub keff_low: f64,
    /// Forward `k_eff` at `t_high_k`.
    pub keff_high: f64,
    /// Reactivity coefficient `((1 / k_low) - (1 / k_high)) * 1e5 / (t_high - t_low)` `[pcm/K]`.
    /// Negative values represent stabilizing feedback when temperature increases.
    pub alpha_d_pcm_per_k: f64,
}

/// High-level HTGR solver pipeline bound to an [`HtgrCoreSpec`].
#[derive(Clone, Debug)]
pub struct HtgrPipeline {
    model: HtgrCoreSpec,
}

impl HtgrPipeline {
    // constructors
    /// Creates a new HTGR pipeline bound to `model`.
    #[must_use]
    pub fn new(model: HtgrCoreSpec) -> Self {
        Self { model }
    }

    // functions
    /// Borrowed access to the declarative HTGR core specification.
    #[must_use]
    pub fn model(&self) -> &HtgrCoreSpec {
        &self.model
    }

    /// Solves the steady-state eigenvalue problem on the prismatic `HexZMesh` or block
    /// `Xyz3dMesh` constructed from [`HtgrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`HtgrError`] if mesh construction, assembly, or convergence fails.
    pub fn solve_steady_eigen(
        &self,
        xs: &MacroXsField,
        cfg: &HtgrEigenConfig,
    ) -> Result<HtgrEigenOutput> {
        let mesh = self.model.build_mesh()?;
        Self::solve_on_mesh(mesh.as_ref(), xs, cfg)
    }

    /// Computes the Doppler / temperature reactivity coefficient `[pcm/K]` between two
    /// cross-section states evaluated at `t_low_k` and `t_high_k`.
    ///
    /// # Errors
    /// Returns [`HtgrError::InvalidSpec`] if temperatures are non-finite or
    /// `t_high_k <= t_low_k`, or propagates any solver failure.
    pub fn compute_temperature_coeff_pcm_per_k(
        &self,
        t_low_k: f64,
        xs_low: &MacroXsField,
        t_high_k: f64,
        xs_high: &MacroXsField,
        cfg: &HtgrEigenConfig,
    ) -> Result<DopplerCoeffResult> {
        if !t_low_k.is_finite() || !t_high_k.is_finite() || t_high_k <= t_low_k {
            return Err(HtgrError::InvalidSpec(format!(
                "compute_temperature_coeff_pcm_per_k requires finite t_high_k ({t_high_k}) > t_low_k ({t_low_k})"
            )));
        }
        let mesh = self.model.build_mesh()?;
        let low = Self::solve_on_mesh(mesh.as_ref(), xs_low, cfg)?;
        let high = Self::solve_on_mesh(mesh.as_ref(), xs_high, cfg)?;
        let delta_rho_pcm = (1.0 / low.keff - 1.0 / high.keff) * 1.0e5;
        let alpha_d_pcm_per_k = delta_rho_pcm / (t_high_k - t_low_k);
        Ok(DopplerCoeffResult {
            t_low_k,
            t_high_k,
            keff_low: low.keff,
            keff_high: high.keff,
            alpha_d_pcm_per_k,
        })
    }

    fn solve_on_mesh(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &HtgrEigenConfig,
    ) -> Result<HtgrEigenOutput> {
        if xs.n_cells != mesh.num_cells() {
            return Err(HtgrError::InvalidSpec(format!(
                "MacroXsField cell count {} does not match mesh cell count {}",
                xs.n_cells,
                mesh.num_cells()
            )));
        }
        let eigen_cfg = EigenConfig {
            allow_upscatter: cfg.allow_upscatter,
            max_outer: cfg.max_outer,
            ..EigenConfig::default()
        };
        let tol = EigenTol {
            k_tol: cfg.k_tol,
            flux_tol: cfg.flux_tol,
            fiss_tol: cfg.flux_tol.min(1.0e-7),
            inner_floor: cfg.flux_tol.min(1.0e-9),
        };
        let op = MultiGroupOperator::assemble(cfg.mode, mesh, xs, eigen_cfg.precond)?;
        let solver = FvmNeutronicsSolver::new(cfg.mode, eigen_cfg);
        if cfg.solve_adjoint {
            let (fwd, adj) = solver.solve_forward_and_adjoint(&op, &tol)?;
            let mismatch_pcm = (adj.keff - fwd.keff).abs() * 1.0e5;
            Ok(HtgrEigenOutput {
                keff: fwd.keff,
                keff_adj: Some(adj.keff),
                adj_mismatch_pcm: Some(mismatch_pcm),
                outer_iters: fwd.outer_iters,
                n_cells: mesh.num_cells(),
                n_groups: xs.n_groups,
                flux_fwd: fwd.flux.0,
                flux_adj: Some(adj.flux.0),
            })
        } else {
            let fwd = solver.solve_eigenvalue_with_guess(&op, &tol, None)?;
            Ok(HtgrEigenOutput {
                keff: fwd.keff,
                keff_adj: None,
                adj_mismatch_pcm: None,
                outer_iters: fwd.outer_iters,
                n_cells: mesh.num_cells(),
                n_groups: xs.n_groups,
                flux_fwd: fwd.flux.0,
                flux_adj: None,
            })
        }
    }
}
