// SPDX-License-Identifier: MIT

//! Reactor-family-agnostic solver session facade for `atome-sdk`.

use std::collections::BTreeMap;
use std::path::Path;

use atome_data::{EigenTol, MacroXsArrays, MacroXsField, NuclearDataBundle};
use atome_io::load_bundle;
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
};

use crate::error::{Result, SdkError};

// - structures section                                                               - //

/// Validated handle to a loaded HDF5/JSON [`NuclearDataBundle`].
#[derive(Clone, Debug)]
pub struct BundleHandle {
    bundle: NuclearDataBundle,
}

impl BundleHandle {
    // constructors
    /// Loads and validates a `NuclearDataBundle` directory on disk.
    ///
    /// # Errors
    /// Returns [`SdkError::Io`] or [`SdkError::Data`] if loading or validation fails.
    pub fn load(dir: &Path) -> Result<Self> {
        let bundle = load_bundle(dir)?;
        Ok(Self { bundle })
    }

    /// Wraps an already-constructed [`NuclearDataBundle`].
    #[must_use]
    pub fn from_bundle(bundle: NuclearDataBundle) -> Self {
        Self { bundle }
    }

    // functions
    /// Borrowed access to the underlying [`NuclearDataBundle`].
    #[must_use]
    pub fn bundle(&self) -> &NuclearDataBundle {
        &self.bundle
    }

    /// Number of energy groups `G` in the bundle.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.bundle.manifest().num_groups
    }

    /// Evaluated nuclear-data library identifier string.
    #[must_use]
    pub fn library_id(&self) -> &str {
        &self.bundle.manifest().library_id
    }
}

/// Configuration for a steady-state multi-group eigenvalue run.
///
/// # Examples
///
/// ```
/// use atome_sdk::EigenRunConfig;
/// use atome_sdk::atome_neutronics::TransportMode;
///
/// let cfg = EigenRunConfig {
///     mode: TransportMode::DiffusionP1,
///     solve_adjoint: true,
///     ..EigenRunConfig::default()
/// };
/// assert!(cfg.solve_adjoint);
/// assert_eq!(cfg.mode, TransportMode::DiffusionP1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenRunConfig {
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
    /// Uniform reference temperature `[K]`.
    pub temp_k: f64,
    /// Default background cross section `[b]`.
    pub default_sigma0_b: f64,
}

impl Default for EigenRunConfig {
    // required functions
    fn default() -> Self {
        let tol = EigenTol::production();
        Self {
            mode: TransportMode::TransportSp3,
            k_tol: tol.k_tol,
            flux_tol: tol.flux_tol,
            max_outer: 200,
            solve_adjoint: false,
            temp_k: 900.0,
            default_sigma0_b: 50.0,
        }
    }
}

/// Outputs produced by [`SolverSession`] steady-state eigenvalue solves.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenRunOutput {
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

/// Reactor-family-agnostic solver session bound to a loaded [`BundleHandle`].
#[derive(Clone, Debug)]
pub struct SolverSession {
    bundle: BundleHandle,
}

impl SolverSession {
    // constructors
    /// Creates a new solver session bound to `bundle`.
    #[must_use]
    pub fn new(bundle: BundleHandle) -> Self {
        Self { bundle }
    }

    // functions
    /// Borrowed access to the loaded nuclear-data bundle handle.
    #[must_use]
    pub fn bundle(&self) -> &BundleHandle {
        &self.bundle
    }

    /// Solves the steady-state eigenvalue problem on any [`GeometryEngine`] mesh using a
    /// caller-supplied [`MacroXsField`] covering every cell.
    ///
    /// # Errors
    /// Returns [`SdkError`] if cell counts mismatch, assembly fails, or the solver fails
    /// to converge.
    pub fn solve_eigen_on_mesh(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &EigenRunConfig,
    ) -> Result<EigenRunOutput> {
        let _ = &self.bundle;
        Self::solve_on_mesh_impl(mesh, xs, cfg)
    }

    /// Solves the steady-state eigenvalue problem by mapping named per-region single-state
    /// [`MacroXsField`] entries onto `region_table` (indexed by `mesh.cell_regions()`).
    ///
    /// # Errors
    /// Returns [`SdkError::InvalidSpec`] if any region in `region_table` is missing from
    /// `region_xs`, shapes mismatch, or convergence fails.
    pub fn solve_eigen_from_region_xs(
        &self,
        mesh: &dyn GeometryEngine,
        region_table: &[String],
        region_xs: &[(String, MacroXsField)],
        cfg: &EigenRunConfig,
    ) -> Result<EigenRunOutput> {
        let first = region_xs.first().ok_or_else(|| {
            SdkError::InvalidSpec("region_xs must contain at least one entry".to_string())
        })?;
        let n_groups = first.1.n_groups;
        let delayed_groups = first.1.delayed_groups;

        let mut lookup: BTreeMap<&str, &MacroXsField> = BTreeMap::new();
        for (name, field) in region_xs {
            if field.n_groups != n_groups || field.delayed_groups != delayed_groups {
                return Err(SdkError::InvalidSpec(format!(
                    "region_xs '{name}' shape mismatch: got ({}G, {}D), expected ({n_groups}G, {delayed_groups}D)",
                    field.n_groups, field.delayed_groups
                )));
            }
            if field.n_states() != 1 {
                return Err(SdkError::InvalidSpec(format!(
                    "region_xs '{name}' must have exactly 1 state (got {})",
                    field.n_states()
                )));
            }
            lookup.insert(name.as_str(), field);
        }

        let mut arrays =
            MacroXsArrays::with_capacity(region_table.len(), n_groups, delayed_groups);
        for reg_name in region_table {
            let field = lookup.get(reg_name.as_str()).ok_or_else(|| {
                SdkError::InvalidSpec(format!(
                    "missing MacroXsField for region '{reg_name}'"
                ))
            })?;
            push_first_state_into(&mut arrays, field);
        }

        let cell_to_state: Vec<u32> = mesh
            .cell_regions()
            .iter()
            .map(|&rid| {
                u32::try_from(rid).map_err(|_| {
                    SdkError::InvalidSpec("region index overflowed u32".to_string())
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let xs = MacroXsField::from_state_arrays(
            cell_to_state,
            n_groups,
            delayed_groups,
            arrays,
        )?;
        self.solve_eigen_on_mesh(mesh, &xs, cfg)
    }

    fn solve_on_mesh_impl(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &EigenRunConfig,
    ) -> Result<EigenRunOutput> {
        if xs.n_cells != mesh.num_cells() {
            return Err(SdkError::InvalidSpec(format!(
                "MacroXsField cell count {} does not match mesh cell count {}",
                xs.n_cells,
                mesh.num_cells()
            )));
        }
        let eigen_cfg = EigenConfig {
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
            Ok(EigenRunOutput {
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
            Ok(EigenRunOutput {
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

// - functions section                                                                - //

/// Appends the single state of `field` directly into flat `arrays` without allocating an
/// intermediate `MacroXsState` (avoids 14 temporary `Vec<f64>` allocations per region).
fn push_first_state_into(arrays: &mut MacroXsArrays, field: &MacroXsField) {
    arrays.sig_t.extend_from_slice(field.state_sig_t());
    arrays.sig_tr.extend_from_slice(field.state_sig_tr());
    arrays.sig_t2.extend_from_slice(field.state_sig_t2());
    arrays.d0.extend_from_slice(field.state_d0());
    arrays.d2.extend_from_slice(field.state_d2());
    arrays.sig_a.extend_from_slice(field.state_sig_a());
    arrays.nu_sig_f.extend_from_slice(field.state_nu_sig_f());
    arrays
        .kappa_prompt_sig_f
        .extend_from_slice(field.state_kappa_prompt_sig_f());
    arrays
        .kappa_decay_sig_f
        .extend_from_slice(field.state_kappa_decay_sig_f());
    arrays.chi.extend_from_slice(field.state_chi());
    arrays.chi_p.extend_from_slice(field.state_chi_p());
    arrays.chi_d.extend_from_slice(field.state_chi_d());
    arrays.beta_i.extend_from_slice(field.state_beta_i());
    arrays.inv_vel.extend_from_slice(field.state_inv_vel());
    arrays.sig_s0.push(field.state_sig_s0()[0].clone());
}
