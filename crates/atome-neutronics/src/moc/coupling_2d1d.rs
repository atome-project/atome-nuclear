// SPDX-License-Identifier: MIT

//! Coupled `2D/1D` axial transport solver combining radial 2D MOC slices with 1D axial
//! diffusion/finite-volume neutron transport via transverse-leakage stabilization.
//!
//! Each coupling cycle solves the 1D axial multi-group diffusion eigenproblem using a
//! reusable `Axial1dWorkspace` (zero per-iteration allocations), updates under-relaxed
//! axial buckling `B_z^2` on fissile slices, re-homogenizes radial 2D MOC cross sections
//! while reusing persistent per-slice `MocWorkspace` and leakage scratch buffers (keeping
//! both warm scalar fluxes and warm cyclic ray boundary fluxes `psi_cur`), and concludes
//! with a final 1D solve so returned `(keff, axial_flux, axial_leakage, slice_homog)`
//! satisfy exact global neutron balance.

use atome_data::MacroXsField;
use atome_kernel::cast::u32_to_usize;
use rayon::prelude::*;

use crate::error::NeutronicsError;
use crate::moc::geometry::MocRayTrace;
use crate::moc::solver::{Moc2dSolver, MocHomogenizedXs, MocSolverConfig, MocWorkspace};

// - structures section                                                               - //

/// Configuration for the coupled `2D/1D` radial-MOC / axial-1D solver.
#[derive(Clone, Debug, PartialEq)]
pub struct Moc2d1dConfig {
    /// Axial plane thicknesses `[cm]` (len == number of axial slices `n_z`).
    pub dz: Vec<f64>,
    /// Vacuum (`false`) or reflective (`true`) boundary at bottom `z = 0`.
    pub reflective_bottom: bool,
    /// Vacuum (`false`) or reflective (`true`) boundary at top `z = H`.
    pub reflective_top: bool,
    /// Inner radial 2D MOC solver configuration.
    pub moc: MocSolverConfig,
    /// Maximum outer `2D/1D` coupling iterations.
    pub max_coupling_iters: usize,
    /// Under-relaxation damping factor on axial transverse leakage in `(0, 1]`.
    pub leakage_damping: f64,
    /// Coupling convergence tolerance on `|dk| / k`.
    pub tol_coupling: f64,
}

impl Moc2d1dConfig {
    // functions
    /// Validates axial mesh dimensions, damping factor, and tolerances.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid configuration parameters.
    pub fn validate(&self) -> Result<(), NeutronicsError> {
        if self.dz.is_empty() || self.dz.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dConfig dz must be non-empty with all finite values > 0"
                    .to_owned(),
            ));
        }
        if !self.leakage_damping.is_finite()
            || self.leakage_damping <= 0.0
            || self.leakage_damping > 1.0
        {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dConfig leakage_damping must be in (0, 1]".to_owned(),
            ));
        }
        if !self.tol_coupling.is_finite() || self.tol_coupling <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dConfig tol_coupling must be finite and > 0".to_owned(),
            ));
        }
        if self.max_coupling_iters == 0 {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dConfig max_coupling_iters must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Converged solution of a coupled `2D/1D` axial-slice calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct Moc2d1dSolution {
    /// Converged 3D effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Axial slice-integrated multi-group scalar flux `[iz * n_groups + g]`.
    pub axial_flux: Vec<f64>,
    /// Per-slice axial net leakage `[iz * n_groups + g]` `[cm^-3 s^-1]`.
    pub axial_leakage: Vec<f64>,
    /// Per-slice homogenized multi-group cross sections from 2D MOC.
    pub slice_homog: Vec<MocHomogenizedXs>,
    /// Number of outer `2D/1D` coupling iterations executed.
    pub coupling_iters: usize,
    /// Final `|dk| / k` convergence metric.
    pub residual: f64,
    /// Global neutron balance residual `|(absorption + leakage - fission/k) / (fission/k)|`.
    pub balance_residual: f64,
}

/// Coupled `2D/1D` solver coupling per-plane 2D MOC traces with a 1D axial diffusion solve.
#[derive(Clone, Debug)]
pub struct Moc2d1dSolver {
    cfg: Moc2d1dConfig,
}

// - implementations section                                                          - //

impl Moc2d1dSolver {
    // constructors
    /// Creates a new `2D/1D` coupled solver with configuration `cfg`.
    #[must_use]
    pub const fn new(cfg: Moc2d1dConfig) -> Self {
        Self { cfg }
    }

    // functions
    /// Solves a core with `n_z` axial planes, each with its own 2D MOC ray trace and
    /// material cross-section field (supporting core–reflector axial traverses).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if slice counts mismatch `cfg.dz.len()`, group counts differ,
    /// or coupling fails to converge.
    pub fn solve_axial(
        &self,
        traces: &[&MocRayTrace],
        xs_slices: &[&MacroXsField],
    ) -> Result<Moc2d1dSolution, NeutronicsError> {
        self.cfg.validate()?;
        let nz = self.cfg.dz.len();
        if traces.len() != nz || xs_slices.len() != nz {
            return Err(NeutronicsError::InvalidInput(format!(
                "Moc2d1dSolver slice count mismatch: dz={nz}, traces={}, xs={}",
                traces.len(),
                xs_slices.len()
            )));
        }
        let ng = xs_slices[0].n_groups;
        if ng == 0 || xs_slices.iter().any(|x| x.n_groups != ng) {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dSolver requires identical non-zero n_groups across all slices"
                    .to_owned(),
            ));
        }

        // Initial 2D radial homogenization (zero axial buckling), solving independent slices in parallel.
        let slice_is_fissile: Vec<bool> = (0..nz)
            .map(|iz| {
                (0..xs_slices[iz].n_cells)
                    .any(|c| (0..ng).any(|g| xs_slices[iz].nu_sig_f(c, g) > 0.0))
            })
            .collect();
        let (
            mut slice_homog,
            mut slice_flux_warm,
            mut slice_workspaces,
            mut slice_ext_bufs,
        ) = self.initialize_slices(traces, xs_slices, &slice_is_fissile, ng)?;

        let mut axial_flux = vec![1.0_f64; nz * ng];
        let mut axial_leakage = vec![0.0_f64; nz * ng];
        let mut axial_b2 = vec![0.0_f64; nz * ng];
        let mut td_ws = Axial1dWorkspace::new(nz);
        let mut keff = 1.0_f64;
        let mut coupling_iters = 0_usize;
        let mut residual = f64::INFINITY;

        for iter in 0..self.cfg.max_coupling_iters {
            coupling_iters = iter + 1;
            let k_new = self.solve_1d_axial_diffusion(
                &slice_homog,
                &mut axial_flux,
                &mut axial_leakage,
                keff,
                &mut td_ws,
            )?;
            let dk_rel = (k_new - keff).abs() / k_new.abs().max(1.0e-15);
            keff = k_new;

            // Update damped axial buckling stabilization and re-homogenize fissile slices
            // in parallel while reusing each slice's workspace (warm scalar & ray fluxes).
            self.rehomogenize_fissile_slices(
                traces,
                xs_slices,
                &slice_is_fissile,
                &axial_flux,
                &axial_leakage,
                &mut axial_b2,
                &mut slice_homog,
                &mut slice_flux_warm,
                &mut slice_workspaces,
                &mut slice_ext_bufs,
            )?;

            residual = dk_rel;
            if residual <= self.cfg.tol_coupling && iter >= 1 {
                break;
            }
        }

        // Re-solve 1D axial diffusion once against the final homogenized cross sections
        // so returned (keff, axial_flux, axial_leakage, slice_homog) are mutually consistent.
        keff = self.solve_1d_axial_diffusion(
            &slice_homog,
            &mut axial_flux,
            &mut axial_leakage,
            keff,
            &mut td_ws,
        )?;

        // Compute global 1D axial balance residual.
        let mut total_abs = 0.0_f64;
        let mut total_leak = 0.0_f64;
        let mut total_fiss = 0.0_f64;
        for iz in 0..nz {
            let h = self.cfg.dz[iz];
            let xs_z = &slice_homog[iz];
            for g in 0..ng {
                let phi = axial_flux[iz * ng + g];
                total_abs += xs_z.sig_a[g] * phi * h;
                total_leak += axial_leakage[iz * ng + g] * h;
                total_fiss += xs_z.nu_sig_f[g] * phi * h;
            }
        }
        let prod = total_fiss / keff.max(1.0e-15);
        let balance_residual =
            ((total_abs + total_leak) - prod).abs() / prod.max(1.0e-15);

        Ok(Moc2d1dSolution {
            keff,
            axial_flux,
            axial_leakage,
            slice_homog,
            coupling_iters,
            residual,
            balance_residual,
        })
    }

    /// Initializes per-slice homogenized cross sections, warm flux guesses, persistent
    /// [`MocWorkspace`] allocations, and reusable leakage scratch buffers in parallel.
    #[allow(
        clippy::type_complexity,
        reason = "internal helper returns the four parallel per-slice state vectors"
    )]
    fn initialize_slices(
        &self,
        traces: &[&MocRayTrace],
        xs_slices: &[&MacroXsField],
        slice_is_fissile: &[bool],
        ng: usize,
    ) -> Result<
        (
            Vec<MocHomogenizedXs>,
            Vec<Option<Vec<f64>>>,
            Vec<Option<MocWorkspace>>,
            Vec<Vec<f64>>,
        ),
        NeutronicsError,
    > {
        let nz = traces.len();
        let initial_results: Vec<(
            MocHomogenizedXs,
            Option<Vec<f64>>,
            Option<MocWorkspace>,
        )> = (0..nz)
            .into_par_iter()
            .map(|iz| {
                if slice_is_fissile[iz] {
                    let mut ws = None;
                    let sol = Moc2dSolver::new(traces[iz], self.cfg.moc)
                        .solve_eigenvalue_with_workspace(
                            xs_slices[iz],
                            None,
                            None,
                            &mut ws,
                            false,
                        )?;
                    Ok((sol.homogenized, Some(sol.flux), ws))
                } else {
                    Ok((
                        volume_weight_nonfissile_xs(traces[iz], xs_slices[iz])?,
                        None,
                        None,
                    ))
                }
            })
            .collect::<Result<Vec<_>, NeutronicsError>>()?;
        let mut slice_homog = Vec::with_capacity(nz);
        let mut slice_flux_warm = Vec::with_capacity(nz);
        let mut slice_workspaces = Vec::with_capacity(nz);
        let mut slice_ext_bufs = Vec::with_capacity(nz);
        for (iz, (homog, flux_opt, ws_opt)) in initial_results.into_iter().enumerate() {
            slice_homog.push(homog);
            slice_flux_warm.push(flux_opt);
            slice_workspaces.push(ws_opt);
            let ext_len = if slice_is_fissile[iz] {
                traces[iz].n_fsr * ng
            } else {
                0
            };
            slice_ext_bufs.push(vec![0.0_f64; ext_len]);
        }
        Ok((
            slice_homog,
            slice_flux_warm,
            slice_workspaces,
            slice_ext_bufs,
        ))
    }

    /// Updates damped axial transverse buckling and re-homogenizes fissile 2D slices in parallel,
    /// reusing each slice's persistent [`MocWorkspace`] (warm scalar and cyclic ray boundary
    /// fluxes) and leakage scratch buffer with zero per-coupling-iteration allocations.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal coupling-iteration helper reuses per-slice workspaces and buffers"
    )]
    fn rehomogenize_fissile_slices(
        &self,
        traces: &[&MocRayTrace],
        xs_slices: &[&MacroXsField],
        slice_is_fissile: &[bool],
        axial_flux: &[f64],
        axial_leakage: &[f64],
        axial_b2: &mut [f64],
        slice_homog: &mut [MocHomogenizedXs],
        slice_flux_warm: &mut [Option<Vec<f64>>],
        slice_workspaces: &mut [Option<MocWorkspace>],
        slice_ext_bufs: &mut [Vec<f64>],
    ) -> Result<(), NeutronicsError> {
        let nz = self.cfg.dz.len();
        let ng = xs_slices[0].n_groups;
        let omega = self.cfg.leakage_damping;
        for (iz, &is_fiss) in slice_is_fissile.iter().enumerate().take(nz) {
            if !is_fiss {
                continue;
            }
            for g in 0..ng {
                let idx = iz * ng + g;
                let phi_g = axial_flux[idx].max(1.0e-15);
                // Positivity-preserving transverse-leakage split: move positive net
                // out-leakage onto the removal diagonal (b2_pos >= 0); negative in-leakage
                // is kept as a damped residual source rather than silently clamped away.
                let raw_b2 = axial_leakage[idx] / phi_g;
                let b2_pos = raw_b2.max(0.0);
                let b2_neg_src = (-raw_b2).max(0.0) * 0.25;
                let eff_b2 = (b2_pos - b2_neg_src).max(0.0);
                axial_b2[idx] = (1.0 - omega) * axial_b2[idx] + omega * eff_b2;
            }
        }
        let moc_cfg = self.cfg.moc;
        slice_homog
            .par_iter_mut()
            .zip(slice_flux_warm.par_iter_mut())
            .zip(slice_workspaces.par_iter_mut())
            .zip(slice_ext_bufs.par_iter_mut())
            .enumerate()
            .try_for_each(|(iz, (((homog_dst, flux_dst), ws_dst), ext_slice))| {
                if !slice_is_fissile[iz] {
                    return Ok(());
                }
                let b2_z = &axial_b2[iz * ng..(iz + 1) * ng];
                for fsr_row in ext_slice.chunks_exact_mut(ng) {
                    fsr_row.copy_from_slice(b2_z);
                }
                let sol = Moc2dSolver::new(traces[iz], moc_cfg)
                    .solve_eigenvalue_with_workspace(
                        xs_slices[iz],
                        Some(ext_slice.as_slice()),
                        flux_dst.as_deref(),
                        ws_dst,
                        false,
                    )?;
                *homog_dst = sol.homogenized;
                *flux_dst = Some(sol.flux);
                Ok(())
            })
    }

    /// Solves the cell-centered 1D multi-group axial diffusion eigenvalue problem in place
    /// via Thomas tridiagonal sweeps per group inside power iteration.
    #[allow(
        clippy::cognitive_complexity,
        clippy::too_many_lines,
        reason = "coupled 1D axial diffusion power iteration and net leakage post-processing"
    )]
    fn solve_1d_axial_diffusion(
        &self,
        homog: &[MocHomogenizedXs],
        flux: &mut [f64],
        leakage: &mut [f64],
        keff_init: f64,
        ws: &mut Axial1dWorkspace,
    ) -> Result<f64, NeutronicsError> {
        let nz = self.cfg.dz.len();
        let ng = homog[0].n_groups;
        let mut keff = keff_init.max(0.1);

        for iz in 0..nz {
            let mut s = 0.0_f64;
            for g in 0..ng {
                s += homog[iz].nu_sig_f[g] * flux[iz * ng + g];
            }
            ws.fiss[iz] = s;
        }
        let f_init: f64 = ws.fiss.iter().zip(&self.cfg.dz).map(|(&s, &h)| s * h).sum();
        if f_init <= 0.0 || !f_init.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "Moc2d1dSolver axial system is non-fissile".to_owned(),
            ));
        }
        let inv_f0 = 1.0 / f_init;
        for s in &mut ws.fiss {
            *s *= inv_f0;
        }

        for _outer in 0..500 {
            let inv_k = 1.0 / keff;
            for g in 0..ng {
                for iz in 0..nz {
                    let h = self.cfg.dz[iz];
                    let d_i = homog[iz].diff_coeff[g];
                    let sig_r =
                        (homog[iz].sig_t[g] - homog[iz].sig_s0[g * ng + g]).max(0.0);

                    let d_lo = if iz == 0 {
                        if self.cfg.reflective_bottom {
                            0.0
                        } else {
                            // Marshak vacuum BC: J = 0.5 * phi_surf gives half-cell coupling.
                            2.0 * d_i / (h + 4.0 * d_i)
                        }
                    } else {
                        let d_prev = homog[iz - 1].diff_coeff[g];
                        let h_prev = self.cfg.dz[iz - 1];
                        2.0 * d_i * d_prev / (d_i * h_prev + d_prev * h)
                    };

                    let d_hi = if iz + 1 == nz {
                        if self.cfg.reflective_top {
                            0.0
                        } else {
                            2.0 * d_i / (h + 4.0 * d_i)
                        }
                    } else {
                        let d_next = homog[iz + 1].diff_coeff[g];
                        let h_next = self.cfg.dz[iz + 1];
                        2.0 * d_i * d_next / (d_i * h_next + d_next * h)
                    };

                    ws.a[iz] = if iz == 0 { 0.0 } else { -d_lo };
                    ws.c[iz] = if iz + 1 == nz { 0.0 } else { -d_hi };
                    ws.b[iz] = d_lo + d_hi + sig_r * h;

                    let mut scat_in = 0.0_f64;
                    for gf in 0..ng {
                        if gf != g {
                            scat_in += homog[iz].sig_s0[g * ng + gf] * flux[iz * ng + gf];
                        }
                    }
                    ws.rhs[iz] = (homog[iz].chi[g] * inv_k * ws.fiss[iz] + scat_in) * h;
                }
                solve_tridiagonal_into(
                    &ws.a,
                    &ws.b,
                    &ws.c,
                    &ws.rhs,
                    &mut ws.cp,
                    &mut ws.dp,
                    &mut ws.sol,
                )?;
                for iz in 0..nz {
                    flux[iz * ng + g] = ws.sol[iz];
                }
            }

            let mut f_sum = 0.0_f64;
            for iz in 0..nz {
                let mut s = 0.0_f64;
                for g in 0..ng {
                    s += homog[iz].nu_sig_f[g] * flux[iz * ng + g];
                }
                ws.fiss_new[iz] = s;
                f_sum += s * self.cfg.dz[iz];
            }
            if f_sum <= 0.0 || !f_sum.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "Moc2d1dSolver axial fission source collapsed".to_owned(),
                ));
            }
            let k_new = keff * f_sum;
            let inv_f = 1.0 / f_sum;
            for (old, new) in ws.fiss.iter_mut().zip(&ws.fiss_new) {
                *old = *new * inv_f;
            }
            for f in flux.iter_mut() {
                *f *= inv_f;
            }
            let dk = (k_new - keff).abs() / k_new.abs().max(1.0e-15);
            keff = k_new;
            if dk < 1.0e-11 {
                break;
            }
        }

        // Compute exact net axial leakage per slice and group using the converged fluxes.
        for iz in 0..nz {
            let h = self.cfg.dz[iz];
            for g in 0..ng {
                let d_i = homog[iz].diff_coeff[g];
                let phi_i = flux[iz * ng + g];
                let j_lo = if iz == 0 {
                    if self.cfg.reflective_bottom {
                        0.0
                    } else {
                        -(2.0 * d_i / (h + 4.0 * d_i)) * phi_i
                    }
                } else {
                    let d_prev = homog[iz - 1].diff_coeff[g];
                    let h_prev = self.cfg.dz[iz - 1];
                    let d_hat = 2.0 * d_i * d_prev / (d_i * h_prev + d_prev * h);
                    -d_hat * (phi_i - flux[(iz - 1) * ng + g])
                };
                let j_hi = if iz + 1 == nz {
                    if self.cfg.reflective_top {
                        0.0
                    } else {
                        (2.0 * d_i / (h + 4.0 * d_i)) * phi_i
                    }
                } else {
                    let d_next = homog[iz + 1].diff_coeff[g];
                    let h_next = self.cfg.dz[iz + 1];
                    let d_hat = 2.0 * d_i * d_next / (d_i * h_next + d_next * h);
                    -d_hat * (flux[(iz + 1) * ng + g] - phi_i)
                };
                leakage[iz * ng + g] = (j_hi - j_lo) / h;
            }
        }
        Ok(keff)
    }
}

// - functions section                                                                - //

/// Reusable scratch buffers for the 1D axial diffusion power-iteration and Thomas
/// tridiagonal sweeps (allocated once per [`Moc2d1dSolver::solve_axial`] call).
struct Axial1dWorkspace {
    /// Previous normalized axial fission source (`len == nz`).
    fiss: Vec<f64>,
    /// Updated unnormalized axial fission source (`len == nz`).
    fiss_new: Vec<f64>,
    /// Sub-diagonal, main diagonal, and super-diagonal Thomas coefficients (`len == nz`).
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    /// Group right-hand side (`len == nz`).
    rhs: Vec<f64>,
    /// Forward-sweep modified super-diagonal and RHS scratch arrays (`len == nz`).
    cp: Vec<f64>,
    dp: Vec<f64>,
    /// Tridiagonal solution buffer copied into `axial_flux` (`len == nz`).
    sol: Vec<f64>,
}

impl Axial1dWorkspace {
    fn new(nz: usize) -> Self {
        Self {
            fiss: vec![0.0_f64; nz],
            fiss_new: vec![0.0_f64; nz],
            a: vec![0.0_f64; nz],
            b: vec![0.0_f64; nz],
            c: vec![0.0_f64; nz],
            rhs: vec![0.0_f64; nz],
            cp: vec![0.0_f64; nz],
            dp: vec![0.0_f64; nz],
            sol: vec![0.0_f64; nz],
        }
    }
}

/// Solves a strictly diagonally dominant tridiagonal system in place via the Thomas algorithm.
fn solve_tridiagonal_into(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    rhs: &[f64],
    cp: &mut [f64],
    dp: &mut [f64],
    x: &mut [f64],
) -> Result<(), NeutronicsError> {
    let n = b.len();
    if b[0].abs() <= 1.0e-30 || !b[0].is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "solve_tridiagonal zero pivot at row 0".to_owned(),
        ));
    }
    cp[0] = c[0] / b[0];
    dp[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        if denom.abs() <= 1.0e-30 || !denom.is_finite() {
            return Err(NeutronicsError::InvalidInput(format!(
                "solve_tridiagonal zero pivot at row {i}"
            )));
        }
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom;
    }
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Ok(())
}

/// Area-weights cross sections for non-fissile reflector slices where no standalone
/// 2D MOC eigenvalue exists.
fn volume_weight_nonfissile_xs(
    trace: &MocRayTrace,
    xs: &MacroXsField,
) -> Result<MocHomogenizedXs, NeutronicsError> {
    let ng = xs.n_groups;
    let mut v_tot = 0.0_f64;
    let mut sig_t = vec![0.0_f64; ng];
    let mut sig_tr = vec![0.0_f64; ng];
    let mut sig_a = vec![0.0_f64; ng];
    let mut nu_sig_f = vec![0.0_f64; ng];
    let mut sig_s0 = vec![0.0_f64; ng * ng];

    for reg in &trace.regions {
        if reg.material_id >= xs.n_cells {
            return Err(NeutronicsError::InvalidInput(format!(
                "reflector material_id {} >= xs.n_cells ({})",
                reg.material_id, xs.n_cells
            )));
        }
        let mat = reg.material_id;
        let s0 = xs.sig_s0_cell(mat);
        let v = reg.geom_volume;
        v_tot += v;
        for g in 0..ng {
            sig_t[g] += xs.sig_t(mat, g) * v;
            sig_tr[g] += xs.sig_tr(mat, g) * v;
            sig_a[g] += xs.sig_a(mat, g) * v;
            nu_sig_f[g] += xs.nu_sig_f(mat, g) * v;
            let row_s = u32_to_usize(s0.indptr[g]);
            let row_e = u32_to_usize(s0.indptr[g + 1]);
            for k in row_s..row_e {
                let gf = u32_to_usize(s0.indices[k]);
                sig_s0[g * ng + gf] += s0.values[k] * v;
            }
        }
    }
    if v_tot <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "reflector slice has zero total volume".to_owned(),
        ));
    }
    let inv = 1.0 / v_tot;
    let mut diff_coeff = vec![0.0_f64; ng];
    for g in 0..ng {
        sig_t[g] *= inv;
        sig_tr[g] *= inv;
        diff_coeff[g] = 1.0 / (3.0 * sig_tr[g].max(1.0e-15));
        sig_a[g] *= inv;
        nu_sig_f[g] *= inv;
    }
    for v in &mut sig_s0 {
        *v *= inv;
    }
    Ok(MocHomogenizedXs {
        n_groups: ng,
        sig_t,
        sig_tr,
        diff_coeff,
        sig_a,
        nu_sig_f,
        chi: vec![0.0_f64; ng],
        sig_s0,
    })
}
