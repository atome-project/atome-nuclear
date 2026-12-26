// SPDX-License-Identifier: MIT

//! PWR steady-state eigenvalue (with optional `GET` ADFs) and critical soluble boron
//! search pipelines.

use atome_data::{EigenTol, MacroXsField};
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    BoronSearchConfig, EigenConfig, FvmNeutronicsSolver, MultiGroupOperator,
    TransportMode, apply_soluble_boron_macro_xs, find_critical_boron_ppm,
};

use crate::error::{PwrError, Result};
use crate::model::{PWR_NOMINAL_PRESSURE_PA, PwrCoreSpec};

// - structures section                                                               - //

/// Configuration for a steady-state multi-group PWR eigenvalue run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PwrEigenConfig {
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
    /// Enables thermal upscatter Gauss-Seidel sweeps.
    pub allow_upscatter: bool,
    /// Uniform reference coolant temperature `[K]`.
    pub temp_k: f64,
    /// Primary-coolant operating pressure `[Pa]`.
    pub pressure_pa: f64,
}

impl Default for PwrEigenConfig {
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
            temp_k: 573.15,
            pressure_pa: PWR_NOMINAL_PRESSURE_PA,
        }
    }
}

/// Outputs produced by [`PwrPipeline`] steady-state eigenvalue solves.
#[derive(Clone, Debug, PartialEq)]
pub struct PwrEigenOutput {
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

/// Output of a critical soluble-boron search performed by [`PwrPipeline`].
#[derive(Clone, Debug, PartialEq)]
pub struct PwrCriticalBoronOutput {
    /// Converged critical soluble boron concentration `[ppm]`.
    pub critical_ppm: f64,
    /// Effective multiplication factor evaluated at `critical_ppm`.
    pub keff: f64,
    /// Residual `keff - target_keff`.
    pub keff_residual: f64,
    /// Number of eigenvalue evaluations executed during Brent search.
    pub evals: usize,
    /// Differential boron worth `d(rho)/d(ppm)` `[pcm/ppm]`, when available.
    pub worth_pcm_per_ppm: Option<f64>,
    /// Converged eigenvalue output at `critical_ppm`.
    pub eigen: PwrEigenOutput,
}

/// High-level PWR solver pipeline bound to a [`PwrCoreSpec`].
#[derive(Clone, Debug)]
pub struct PwrPipeline {
    model: PwrCoreSpec,
}

impl PwrPipeline {
    // constructors
    /// Creates a new PWR pipeline bound to `model`.
    #[must_use]
    pub fn new(model: PwrCoreSpec) -> Self {
        Self { model }
    }

    // functions
    /// Borrowed access to the declarative PWR core specification.
    #[must_use]
    pub fn model(&self) -> &PwrCoreSpec {
        &self.model
    }

    /// Solves the steady-state eigenvalue problem on the Cartesian `Xyz3dMesh` built from
    /// [`PwrCoreSpec`], applying any attached [`atome_neutronics::FaceAdfTable`].
    ///
    /// # Errors
    /// Returns [`PwrError`] if mesh construction, ADF validation, assembly, or convergence
    /// fails.
    pub fn solve_steady_eigen(
        &self,
        xs: &MacroXsField,
        cfg: &PwrEigenConfig,
    ) -> Result<PwrEigenOutput> {
        let mesh = self.model.build_mesh()?;
        self.model.validate_adf_for_mesh(&mesh, xs.n_groups)?;
        self.solve_on_mesh(&mesh, xs, cfg)
    }

    /// Searches for the critical soluble boron concentration `[ppm]` satisfying
    /// `k_eff(ppm) = boron_cfg.target_keff` via Brent-Dekker iteration.
    ///
    /// # Errors
    /// Returns [`PwrError`] if `base_xs` shapes disagree with the model, boron perturbation
    /// fails validation, or the target eigenvalue is unbracketed / fails to converge.
    pub fn find_critical_boron(
        &self,
        base_xs: &MacroXsField,
        eigen_cfg: &PwrEigenConfig,
        boron_cfg: &BoronSearchConfig,
    ) -> Result<PwrCriticalBoronOutput> {
        let mesh = self.model.build_mesh()?;
        self.model.validate_adf_for_mesh(&mesh, base_xs.n_groups)?;
        if base_xs.n_cells != mesh.num_cells() {
            return Err(PwrError::InvalidSpec(format!(
                "MacroXsField cell count {} does not match mesh cell count {}",
                base_xs.n_cells,
                mesh.num_cells()
            )));
        }
        let eigen_solver_cfg = EigenConfig {
            allow_upscatter: eigen_cfg.allow_upscatter || self.model.allow_upscatter,
            max_outer: eigen_cfg.max_outer,
            ..EigenConfig::default()
        };
        let tol = EigenTol {
            k_tol: eigen_cfg.k_tol,
            flux_tol: eigen_cfg.flux_tol,
            fiss_tol: eigen_cfg.flux_tol.min(1.0e-7),
            inner_floor: eigen_cfg.flux_tol.min(1.0e-9),
        };
        let n_cells = mesh.num_cells();
        let n_groups = base_xs.n_groups;
        let boron_cells = &self.model.boron_cells;
        let sig_a_per_ppm = &self.model.sig_a_per_ppm;
        let adf = self.model.adf_table.as_ref();

        let result = find_critical_boron_ppm(boron_cfg, |ppm| {
            let xs_ppm =
                apply_soluble_boron_macro_xs(base_xs, boron_cells, sig_a_per_ppm, ppm)?;
            let op = MultiGroupOperator::assemble_with_adf(
                eigen_cfg.mode,
                &mesh,
                &xs_ppm,
                eigen_solver_cfg.precond,
                adf,
            )?;
            let solver = FvmNeutronicsSolver::new(eigen_cfg.mode, eigen_solver_cfg);
            solver.solve_eigenvalue_with_guess(&op, &tol, None)
        })?;

        let eigen = PwrEigenOutput {
            keff: result.keff,
            keff_adj: None,
            adj_mismatch_pcm: None,
            outer_iters: result.solution.outer_iters,
            n_cells,
            n_groups,
            flux_fwd: result.solution.flux.0,
            flux_adj: None,
        };
        Ok(PwrCriticalBoronOutput {
            critical_ppm: result.critical_ppm,
            keff: result.keff,
            keff_residual: result.keff_residual,
            evals: result.evals,
            worth_pcm_per_ppm: result.worth_pcm_per_ppm,
            eigen,
        })
    }

    fn solve_on_mesh(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &PwrEigenConfig,
    ) -> Result<PwrEigenOutput> {
        if xs.n_cells != mesh.num_cells() {
            return Err(PwrError::InvalidSpec(format!(
                "MacroXsField cell count {} does not match mesh cell count {}",
                xs.n_cells,
                mesh.num_cells()
            )));
        }
        let eigen_cfg = EigenConfig {
            allow_upscatter: cfg.allow_upscatter || self.model.allow_upscatter,
            max_outer: cfg.max_outer,
            ..EigenConfig::default()
        };
        let tol = EigenTol {
            k_tol: cfg.k_tol,
            flux_tol: cfg.flux_tol,
            fiss_tol: cfg.flux_tol.min(1.0e-7),
            inner_floor: cfg.flux_tol.min(1.0e-9),
        };
        let op = MultiGroupOperator::assemble_with_adf(
            cfg.mode,
            mesh,
            xs,
            eigen_cfg.precond,
            self.model.adf_table.as_ref(),
        )?;
        let solver = FvmNeutronicsSolver::new(cfg.mode, eigen_cfg);
        if cfg.solve_adjoint {
            let (fwd, adj) = solver.solve_forward_and_adjoint(&op, &tol)?;
            let mismatch_pcm = (adj.keff - fwd.keff).abs() * 1.0e5;
            Ok(PwrEigenOutput {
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
            Ok(PwrEigenOutput {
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
