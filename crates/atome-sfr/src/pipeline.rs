// SPDX-License-Identifier: MIT

//! SFR steady-state eigenvalue, adjoint, rod-worth, and S-curve pipeline helpers.

use std::collections::BTreeMap;

use atome_data::{EigenTol, MacroXsArrays, MacroXsField, NuclearDataBundle};
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
};
use atome_th::MultiChannelThModel;

use crate::error::{Result, SfrError};
use crate::model::SfrCoreSpec;

// - structures section                                                               - //

/// Configuration for a steady-state multi-group SFR eigenvalue run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfrEigenConfig {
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

impl Default for SfrEigenConfig {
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

/// Outputs produced by [`SfrPipeline`] steady-state eigenvalue solves.
#[derive(Clone, Debug, PartialEq)]
pub struct SfrEigenOutput {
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

/// Control-bank reactivity worth between `ARO` (`0.0`) and `ARI` (`1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct RodWorthResult {
    /// Control bank identifier.
    pub bank_name: String,
    /// Effective multiplication factor with bank withdrawn (`insertion_frac = 0.0`).
    pub keff_aro: f64,
    /// Effective multiplication factor with bank inserted (`insertion_frac = 1.0`).
    pub keff_ari: f64,
    /// Reactivity worth `(1 / k_aro - 1 / k_ari) * 1e5` `[pcm]` (negative for absorption).
    pub worth_pcm: f64,
}

/// One sample point along a control-bank insertion S-curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SCurvePoint {
    /// Fractional bank insertion in `[0.0, 1.0]`.
    pub insertion_frac: f64,
    /// Converged forward `k_eff` at `insertion_frac`.
    pub keff: f64,
    /// Reactivity shift `(1 / k_ref - 1 / keff) * 1e5` `[pcm]` relative to the first point.
    pub delta_rho_pcm: f64,
}

/// High-level SFR solver pipeline combining an [`SfrCoreSpec`] and [`NuclearDataBundle`].
#[derive(Clone, Debug)]
pub struct SfrPipeline {
    model: SfrCoreSpec,
    bundle: NuclearDataBundle,
}

impl SfrPipeline {
    // constructors
    /// Creates a new SFR pipeline bound to `model` and `bundle`.
    #[must_use]
    pub fn new(model: SfrCoreSpec, bundle: NuclearDataBundle) -> Self {
        Self { model, bundle }
    }

    // functions
    /// Borrowed access to the declarative SFR core specification.
    #[must_use]
    pub fn model(&self) -> &SfrCoreSpec {
        &self.model
    }

    /// Borrowed access to the loaded nuclear-data bundle.
    #[must_use]
    pub fn bundle(&self) -> &NuclearDataBundle {
        &self.bundle
    }

    /// Builds the multi-channel liquid-sodium thermal-hydraulics model for this core.
    ///
    /// # Errors
    /// Returns [`SfrError::Th`] if channel or pin-mesh construction fails.
    pub fn build_th_channels(&self) -> Result<MultiChannelThModel> {
        self.model.build_th_channels()
    }

    /// Solves the steady-state eigenvalue problem on the model mesh using a caller-supplied
    /// [`MacroXsField`] covering every 3D cell.
    ///
    /// # Errors
    /// Returns [`SfrError`] if mesh construction, operator assembly, or convergence fails.
    pub fn solve_steady_eigen_with_xs(
        &self,
        xs: &MacroXsField,
        cfg: &SfrEigenConfig,
    ) -> Result<SfrEigenOutput> {
        let (mesh, _) = self.model.build_mesh_with_region_table(xs.n_groups)?;
        Self::solve_on_mesh(&mesh, xs, cfg)
    }

    /// Solves the steady-state eigenvalue problem by mapping named per-region single-state
    /// [`MacroXsField`] entries onto the interned 3D region table of [`SfrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if any region produced by the core model is missing
    /// from `region_xs`, if group/delayed counts disagree, or if the solver fails to converge.
    pub fn solve_steady_eigen_from_region_xs(
        &self,
        region_xs: &[(String, MacroXsField)],
        cfg: &SfrEigenConfig,
    ) -> Result<SfrEigenOutput> {
        Self::solve_model_from_region_xs(&self.model, region_xs, cfg)
    }

    fn solve_model_from_region_xs(
        model: &SfrCoreSpec,
        region_xs: &[(String, MacroXsField)],
        cfg: &SfrEigenConfig,
    ) -> Result<SfrEigenOutput> {
        let first = region_xs.first().ok_or_else(|| {
            SfrError::InvalidSpec("region_xs must contain at least one entry".to_string())
        })?;
        let n_groups = first.1.n_groups;
        let delayed_groups = first.1.delayed_groups;
        let (mesh, region_table) = model.build_mesh_with_region_table(n_groups)?;

        let mut lookup: BTreeMap<&str, &MacroXsField> = BTreeMap::new();
        for (name, field) in region_xs {
            if field.n_groups != n_groups || field.delayed_groups != delayed_groups {
                return Err(SfrError::InvalidSpec(format!(
                    "region_xs '{name}' shape mismatch: got ({}G, {}D), expected ({n_groups}G, {delayed_groups}D)",
                    field.n_groups, field.delayed_groups
                )));
            }
            if field.n_states() != 1 {
                return Err(SfrError::InvalidSpec(format!(
                    "region_xs '{name}' must have exactly 1 state (got {})",
                    field.n_states()
                )));
            }
            lookup.insert(name.as_str(), field);
        }

        let mut arrays =
            MacroXsArrays::with_capacity(region_table.len(), n_groups, delayed_groups);
        for reg_name in &region_table {
            let field = lookup.get(reg_name.as_str()).ok_or_else(|| {
                SfrError::InvalidSpec(format!(
                    "missing MacroXsField for SFR model region '{reg_name}'"
                ))
            })?;
            push_first_state_into(&mut arrays, field);
        }

        let cell_to_state: Vec<u32> = mesh
            .cell_regions()
            .iter()
            .map(|&rid| {
                u32::try_from(rid).map_err(|_| {
                    SfrError::InvalidSpec("region index overflowed u32".to_string())
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let xs = MacroXsField::from_state_arrays(
            cell_to_state,
            n_groups,
            delayed_groups,
            arrays,
        )?;
        Self::solve_on_mesh(&mesh, &xs, cfg)
    }

    /// Computes total reactivity worth `(1 / k_aro - 1 / k_ari) * 1e5` `[pcm]` for
    /// control bank `bank_name` between `ARO` (`0.0`) and `ARI` (`1.0`).
    ///
    /// # Errors
    /// Returns [`SfrError`] if `bank_name` does not exist or either eigenvalue solve fails.
    pub fn compute_rod_worth_pcm(
        &self,
        bank_name: &str,
        region_xs: &[(String, MacroXsField)],
        cfg: &SfrEigenConfig,
    ) -> Result<RodWorthResult> {
        let aro_model = self.model.with_bank_insertion(bank_name, 0.0)?;
        let ari_model = self.model.with_bank_insertion(bank_name, 1.0)?;
        let aro = Self::solve_model_from_region_xs(&aro_model, region_xs, cfg)?;
        let ari = Self::solve_model_from_region_xs(&ari_model, region_xs, cfg)?;
        let worth_pcm = (1.0 / aro.keff - 1.0 / ari.keff) * 1.0e5;
        Ok(RodWorthResult {
            bank_name: bank_name.to_string(),
            keff_aro: aro.keff,
            keff_ari: ari.keff,
            worth_pcm,
        })
    }

    /// Sweeps control bank `bank_name` across `insertion_fracs`, returning `k_eff` and
    /// reactivity shift `[pcm]` relative to the first evaluated point (`insertion_fracs[0]`).
    ///
    /// # Errors
    /// Returns [`SfrError`] if `insertion_fracs` is empty, `bank_name` is missing, any
    /// insertion fraction lies outside `[0.0, 1.0]`, or any eigenvalue solve fails.
    pub fn sweep_rod_scurve(
        &self,
        bank_name: &str,
        insertion_fracs: &[f64],
        region_xs: &[(String, MacroXsField)],
        cfg: &SfrEigenConfig,
    ) -> Result<Vec<SCurvePoint>> {
        if insertion_fracs.is_empty() {
            return Err(SfrError::InvalidSpec(
                "sweep_rod_scurve requires at least one insertion fraction".to_string(),
            ));
        }
        let mut points = Vec::with_capacity(insertion_fracs.len());
        let mut k_ref: Option<f64> = None;
        for &frac in insertion_fracs {
            let model = self.model.with_bank_insertion(bank_name, frac)?;
            let out = Self::solve_model_from_region_xs(&model, region_xs, cfg)?;
            let ref_k = *k_ref.get_or_insert(out.keff);
            let delta_rho_pcm = (1.0 / ref_k - 1.0 / out.keff) * 1.0e5;
            points.push(SCurvePoint {
                insertion_frac: frac,
                keff: out.keff,
                delta_rho_pcm,
            });
        }
        Ok(points)
    }

    fn solve_on_mesh(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cfg: &SfrEigenConfig,
    ) -> Result<SfrEigenOutput> {
        if xs.n_cells != mesh.num_cells() {
            return Err(SfrError::InvalidSpec(format!(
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
            Ok(SfrEigenOutput {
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
            Ok(SfrEigenOutput {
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
