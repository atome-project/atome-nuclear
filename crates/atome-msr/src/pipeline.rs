// SPDX-License-Identifier: MIT

//! MSR steady-state eigenvalue, circulating-fuel `beta_eff`, and salt safety pipelines.

use atome_data::{EigenTol, MacroXsField};
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
};

use crate::error::{MsrError, Result};
use crate::model::MsrCoreSpec;
use crate::th::{
    EffectiveBetaResult, MsrSafetyLimits, MsrSafetyMargins, effective_beta_eff,
    evaluate_msr_safety_margins,
};

// - structures section                                                               - //

/// Configuration for a steady-state multi-group MSR eigenvalue run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsrEigenConfig {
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
    /// Enables thermal upscatter sweeps for graphite-moderated thermal MSR spectra.
    pub allow_upscatter: bool,
    /// Uniform reference salt temperature `[K]`.
    pub temp_k: f64,
}

impl Default for MsrEigenConfig {
    // required functions
    fn default() -> Self {
        let tol = EigenTol::production();
        Self {
            mode: TransportMode::TransportSp3,
            k_tol: tol.k_tol,
            flux_tol: tol.flux_tol,
            max_outer: 200,
            solve_adjoint: false,
            allow_upscatter: false,
            temp_k: 923.15,
        }
    }
}

/// Outputs produced by [`MsrPipeline`] steady-state eigenvalue solves.
#[derive(Clone, Debug, PartialEq)]
pub struct MsrEigenOutput {
    /// Forward effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Discrete adjoint multiplication factor when `solve_adjoint` is enabled.
    pub keff_adj: Option<f64>,
    /// Absolute eigenvalue duality mismatch `|k_adj - k_fwd| * 1e5` `[pcm]`.
    pub adj_mismatch_pcm: Option<f64>,
    /// Number of outer eigenvalue iterations performed.
    pub outer_iters: usize,
    /// Total finite-volume cells.
    pub n_cells: usize,
    /// Number of energy groups `G`.
    pub n_groups: usize,
    /// Converged forward flux vector.
    pub flux_fwd: Vec<f64>,
    /// Converged discrete adjoint flux vector when requested.
    pub flux_adj: Option<Vec<f64>>,
}

/// High-level MSR solver pipeline bound to an [`MsrCoreSpec`].
#[derive(Clone, Debug)]
pub struct MsrPipeline {
    model: MsrCoreSpec,
}

impl MsrPipeline {
    // constructors
    /// Creates a new MSR pipeline bound to `model`.
    #[must_use]
    pub fn new(model: MsrCoreSpec) -> Self {
        Self { model }
    }

    // functions
    /// Borrowed access to the declarative MSR core specification.
    #[must_use]
    pub fn model(&self) -> &MsrCoreSpec {
        &self.model
    }

    /// Evaluates the circulating-fuel effective delayed-neutron fraction `beta_eff`.
    ///
    /// # Errors
    /// Returns [`MsrError::InvalidSpec`] if precursor drift parameters fail validation.
    pub fn evaluate_circulating_beta_eff(&self) -> Result<EffectiveBetaResult> {
        effective_beta_eff(&self.model.precursor_drift)
    }

    /// Evaluates molten salt freezing, boiling, and vessel safety margins for this core.
    ///
    /// # Errors
    /// Returns [`MsrError`] if the salt EOS domain or input temperatures are invalid.
    pub fn evaluate_safety_margins(
        &self,
        min_salt_k: f64,
        max_salt_k: f64,
        peak_vessel_k: f64,
        limits: MsrSafetyLimits,
    ) -> Result<MsrSafetyMargins> {
        evaluate_msr_safety_margins(
            self.model.salt_composition,
            self.model.system_pressure_pa,
            min_salt_k,
            max_salt_k,
            peak_vessel_k,
            limits,
        )
    }

    /// Solves the steady-state eigenvalue problem on the [`atome_mesh::Xyz3dMesh`] or
    /// [`atome_mesh::RzMesh`] constructed from [`MsrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`MsrError`] if mesh construction, assembly, or convergence fails.
    pub fn solve_steady_eigen(
        &self,
        xs: &MacroXsField,
        cfg: &MsrEigenConfig,
    ) -> Result<MsrEigenOutput> {
        let mesh = self.model.build_mesh()?;
        Self::solve_on_mesh(mesh.as_ref(), xs, cfg)
    }

    fn solve_on_mesh(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &MsrEigenConfig,
    ) -> Result<MsrEigenOutput> {
        if xs.n_cells != mesh.num_cells() {
            return Err(MsrError::InvalidSpec(format!(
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
            Ok(MsrEigenOutput {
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
            Ok(MsrEigenOutput {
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
