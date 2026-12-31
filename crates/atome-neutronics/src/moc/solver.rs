// SPDX-License-Identifier: MIT

//! Multi-group 2D Method of Characteristics (MOC) fixed-source and eigenvalue solver
//! using Tabuchi-Yamamoto 3-point polar quadrature, an L1-resident machine-precision
//! `1 - exp(-tau)` optical attenuation lookup table (`MocExpLut`, `19.2 KiB` fixed),
//! deterministic `rayon` ray-chunk parallelism, and safeguarded Anderson(`m`) outer
//! fission-source acceleration.

use atome_data::MacroXsField;
use atome_kernel::anderson::{
    anderson_col_offset, anderson_depth, anderson_ring_col, anderson_ring_push,
};
use atome_kernel::cast::u32_to_usize;
use atome_nuclear_kernel::moc_rays::{MOC_EXP_LUT_INV_H, MocExpLut, global_moc_exp_lut};
use rayon::prelude::*;

use crate::error::NeutronicsError;
use crate::moc::geometry::{MocRay, MocRayTrace, PolarQuadrature};

// - constants section                                                                - //

/// Minimum ray count required to dispatch deterministic `rayon` chunk parallelism.
const PAR_RAY_THRESHOLD: usize = 64;

/// Default depth `m` for safeguarded Anderson(`m`) outer fission-source acceleration.
const DEFAULT_ANDERSON_DEPTH: usize = 4;

/// Maximum Anderson candidate step norm relative to the Picard residual norm.
const ANDERSON_SAFEGUARD_RATIO: f64 = 10.0;

// - structures section                                                               - //

/// Runtime controls for [`Moc2dSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MocSolverConfig {
    /// Polar quadrature set (defaults to Tabuchi-Yamamoto 3-point).
    pub polar: PolarQuadrature,
    /// Maximum outer power-iteration steps.
    pub max_outer: usize,
    /// Maximum inner fixed-source sweep iterations per group.
    pub max_inner: usize,
    /// Convergence tolerance on `|dk| / k` and relative fission-source change.
    pub tol_outer: f64,
    /// Convergence tolerance on relative scalar-flux change per inner sweep.
    pub tol_inner: f64,
    /// Safeguarded Anderson(`m`) history depth for outer fission-source acceleration
    /// (`0` disables Anderson and uses pure power iteration).
    pub anderson_depth: usize,
}

impl Default for MocSolverConfig {
    fn default() -> Self {
        Self {
            polar: PolarQuadrature::tabuchi_yamamoto_3(),
            max_outer: 300,
            max_inner: 40,
            tol_outer: 1.0e-8,
            tol_inner: 1.0e-9,
            anderson_depth: DEFAULT_ANDERSON_DEPTH,
        }
    }
}

/// Result of a multi-group 2D MOC eigenvalue solve.
#[derive(Clone, Debug, PartialEq)]
pub struct MocEigenSolution {
    /// Converged effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Converged FSR scalar fluxes in FSR-major layout `[fsr * n_groups + g]`.
    pub flux: Vec<f64>,
    /// Normalized pin powers (`mean == 1.0` over fissile pins; `len == pin_count`).
    pub pin_powers: Vec<f64>,
    /// Flux-volume-weighted homogenized cross sections over the whole 2D slice.
    pub homogenized: MocHomogenizedXs,
    /// Number of outer power iterations executed.
    pub outer_iters: usize,
    /// Final outer convergence residual (`max(|dk|/k, rel_fiss_change)`).
    pub residual: f64,
}

/// Flux-volume-weighted multi-group homogenized cross sections produced by 2D MOC.
#[derive(Clone, Debug, PartialEq)]
pub struct MocHomogenizedXs {
    /// Number of energy groups.
    pub n_groups: usize,
    /// Homogenized total cross sections `[cm^-1]`.
    pub sig_t: Vec<f64>,
    /// Homogenized transport cross sections `[cm^-1]`.
    pub sig_tr: Vec<f64>,
    /// Homogenized diffusion coefficients `1 / (3 * sig_tr)` `[cm]`.
    pub diff_coeff: Vec<f64>,
    /// Homogenized absorption cross sections `[cm^-1]`.
    pub sig_a: Vec<f64>,
    /// Homogenized neutron production cross sections `nu * sig_f` `[cm^-1]`.
    pub nu_sig_f: Vec<f64>,
    /// Homogenized prompt/total fission spectrum `chi`.
    pub chi: Vec<f64>,
    /// Homogenized dense isotropic scattering matrix `[g_to * n_groups + g_from]`.
    pub sig_s0: Vec<f64>,
}

/// Flat reusable scratch buffers allocated once per slice and reused across outer
/// iterations, inner group sweeps, and `2D/1D` coupling iterations.
///
/// Preserves warm cyclic ray boundary angular fluxes `psi_cur` (`[group][polar][ray][dir]`)
/// across calls to [`Moc2dSolver::solve_eigenvalue_with_workspace`], while avoiding any
/// `O(ng * n_segs * n_polar)` attenuation-table allocation.
pub(super) struct MocWorkspace {
    n_fsr: usize,
    ng: usize,
    n_rays: usize,
    n_polar: usize,
    /// Updated scalar flux for the active energy group (`len == n_fsr`).
    flux_new: Vec<f64>,
    /// Normalized volumetric fission source from the previous outer iteration (`len == n_fsr`).
    fiss_src: Vec<f64>,
    /// Unnormalized volumetric fission source from the current outer iteration (`len == n_fsr`).
    fiss_src_new: Vec<f64>,
    /// Per-FSR within-group self-scattering cross section `sig_s0[g -> g]` (`len == n_fsr`).
    self_scat: Vec<f64>,
    /// Fixed group source `(chi * fiss / k + in_scatter) / sig_t` (`len == n_fsr`).
    q_bar: Vec<f64>,
    /// Total isotropic source `q_bar + (self_scat * phi_g) / sig_t` (`len == n_fsr`).
    q_iter: Vec<f64>,
    /// Incoming cyclic ray boundary angular fluxes (`len == ng * n_polar * n_rays * 2`).
    psi_cur: Vec<f64>,
    /// Outgoing cyclic ray boundary angular fluxes swapped into `psi_cur`.
    psi_next: Vec<f64>,
    /// Reusable per-ray attenuation cache for the single-threaded path (`len == max_segs`).
    ray_ome_cache: Vec<[f64; 3]>,
    /// Deterministic per-chunk flux accumulators for parallel sweeps.
    par_flux_chunks: Vec<Vec<f64>>,
    /// Deterministic per-chunk outgoing boundary angular flux buffers.
    par_out_chunks: Vec<Vec<f64>>,
    /// Per-chunk reusable ray attenuation caches (`len == max_segs` per chunk).
    par_ome_caches: Vec<Vec<[f64; 3]>>,
    /// Warm `k_eff` retained from the previous solve on this workspace.
    last_keff: Option<f64>,
    /// Anderson(`m`) ring-buffer state for outer fission-source acceleration.
    aa: AndersonState,
}

/// Ring-buffer state for safeguarded Anderson(`m`) outer fission-source acceleration.
struct AndersonState {
    cap: usize,
    head: usize,
    len: usize,
    has_prev: bool,
    x_prev: Vec<f64>,
    f_prev: Vec<f64>,
    df_ring: Vec<f64>,
    dx_ring: Vec<f64>,
    f_cur: Vec<f64>,
    cand: Vec<f64>,
}

impl AndersonState {
    fn new(n_fsr: usize, cap: usize) -> Self {
        let vec_len = if cap > 0 { n_fsr } else { 0 };
        Self {
            cap,
            head: 0,
            len: 0,
            has_prev: false,
            x_prev: vec![0.0_f64; vec_len],
            f_prev: vec![0.0_f64; vec_len],
            df_ring: vec![0.0_f64; cap * n_fsr],
            dx_ring: vec![0.0_f64; cap * n_fsr],
            f_cur: vec![0.0_f64; vec_len],
            cand: vec![0.0_f64; vec_len],
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.has_prev = false;
    }

    /// Computes the next normalized fission source using safeguarded Anderson(`m`) when
    /// history is well-conditioned, or returns `false` to keep the unaccelerated Picard
    /// iterate `picard`. Always updates `(x_prev, f_prev)` for the next outer iteration.
    #[allow(
        clippy::too_many_lines,
        reason = "ring update, tiny normal-equation solve, and positivity/norm safeguard"
    )]
    fn accelerate(
        &mut self,
        x_cur: &[f64],
        picard: &[f64],
        regions: &[crate::moc::geometry::MocFsrRegion],
    ) -> bool {
        let cap = self.cap;
        let n = x_cur.len();
        if cap == 0 || n == 0 {
            return false;
        }
        let mut f_norm_sq = 0.0_f64;
        for i in 0..n {
            let fi = picard[i] - x_cur[i];
            self.f_cur[i] = fi;
            f_norm_sq += fi * fi;
        }
        if !self.has_prev {
            self.x_prev.copy_from_slice(x_cur);
            self.f_prev.copy_from_slice(&self.f_cur);
            self.has_prev = true;
            return false;
        }

        let (slot, next_head, next_len) = anderson_ring_push(self.head, self.len, cap);
        let Some(write_off) = anderson_col_offset(slot, n, cap) else {
            self.x_prev.copy_from_slice(x_cur);
            self.f_prev.copy_from_slice(&self.f_cur);
            return false;
        };
        for i in 0..n {
            self.dx_ring[write_off + i] = x_cur[i] - self.x_prev[i];
            self.df_ring[write_off + i] = self.f_cur[i] - self.f_prev[i];
        }
        self.head = next_head;
        self.len = next_len;
        self.x_prev.copy_from_slice(x_cur);
        self.f_prev.copy_from_slice(&self.f_cur);

        let m_k = anderson_depth(self.len, cap);
        if m_k == 0 {
            return false;
        }

        let mut offsets = Vec::with_capacity(m_k);
        for age in 0..m_k {
            let col = anderson_ring_col(self.head, self.len, cap, age);
            let Some(off) = anderson_col_offset(col, n, cap) else {
                return false;
            };
            offsets.push(off);
        }

        // Assemble tiny m_k x m_k normal equations: A_ij = <df_i, df_j>, b_i = <df_i, f_cur>.
        let mut a_mat = vec![0.0_f64; m_k * m_k];
        let mut b_vec = vec![0.0_f64; m_k];
        for i in 0..m_k {
            let df_i = &self.df_ring[offsets[i]..offsets[i] + n];
            let mut bi = 0.0_f64;
            for k in 0..n {
                bi += df_i[k] * self.f_cur[k];
            }
            b_vec[i] = bi;
            for j in i..m_k {
                let df_j = &self.df_ring[offsets[j]..offsets[j] + n];
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += df_i[k] * df_j[k];
                }
                a_mat[i * m_k + j] = dot;
                a_mat[j * m_k + i] = dot;
            }
        }

        let Some(gamma) = solve_normal_equations(&mut a_mat, &mut b_vec, m_k) else {
            return false;
        };

        self.cand.copy_from_slice(picard);
        for (j, &g_j) in gamma.iter().enumerate() {
            let dx_j = &self.dx_ring[offsets[j]..offsets[j] + n];
            let df_j = &self.df_ring[offsets[j]..offsets[j] + n];
            for k in 0..n {
                self.cand[k] -= g_j * (dx_j[k] + df_j[k]);
            }
        }

        // Safeguard: reject non-finite, negative, zero-norm, or wildly extrapolating steps.
        let mut step_diff_sq = 0.0_f64;
        let mut vol_sum = 0.0_f64;
        for (k, reg) in regions.iter().enumerate().take(n) {
            let v = self.cand[k];
            if !v.is_finite() || v < 0.0 {
                return false;
            }
            let d = v - picard[k];
            step_diff_sq += d * d;
            vol_sum += v * reg.geom_volume;
        }
        if !vol_sum.is_finite() || vol_sum <= 0.0 {
            return false;
        }
        let max_step_sq =
            ANDERSON_SAFEGUARD_RATIO * ANDERSON_SAFEGUARD_RATIO * f_norm_sq.max(1.0e-30);
        if !step_diff_sq.is_finite() || step_diff_sq > max_step_sq {
            return false;
        }
        let inv_vol = 1.0 / vol_sum;
        for v in &mut self.cand {
            *v *= inv_vol;
        }
        true
    }
}

impl MocWorkspace {
    fn matches_dims(
        &self,
        n_fsr: usize,
        ng: usize,
        n_rays: usize,
        n_polar: usize,
        m_aa: usize,
    ) -> bool {
        self.n_fsr == n_fsr
            && self.ng == ng
            && self.n_rays == n_rays
            && self.n_polar == n_polar
            && self.aa.cap == m_aa
    }
}

/// Multi-group 2D MOC eigenvalue solver bound to a precomputed [`MocRayTrace`].
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
/// use atome_neutronics::moc::{
///     Moc2dSolver, MocLatticeSpec, MocPinCellSpec, MocSolverConfig,
///     build_cyclic_ray_trace,
/// };
///
/// let spec = MocLatticeSpec {
///     nx: 1,
///     ny: 1,
///     pitch: 1.26,
///     pins: vec![MocPinCellSpec::homogeneous(1.26, 0)],
///     n_azim_half: 4,
///     ray_spacing_req: 0.15,
///     reflective: true,
/// };
/// let trace = build_cyclic_ray_trace(&spec)?;
/// let mut st = MacroXsState::zeros(1, 0);
/// st.sig_t = vec![0.40];
/// st.sig_tr = vec![0.40];
/// st.sig_t2 = vec![0.40];
/// st.d0 = vec![1.0 / 1.20];
/// st.d2 = vec![1.0 / 2.80];
/// st.sig_a = vec![0.10];
/// st.nu_sig_f = vec![0.12];
/// st.chi = vec![1.0];
/// st.chi_p = vec![1.0];
/// st.inv_vel = vec![1.0e-8];
/// st.sig_s0 = Arc::new(CsrMatrixF64 {
///     n_rows: 1,
///     n_cols: 1,
///     indptr: vec![0, 1],
///     indices: vec![0],
///     values: vec![0.30],
/// });
/// let xs = MacroXsField::from_single_state(1, 1, 0, st)?;
/// let sol = Moc2dSolver::new(&trace, MocSolverConfig::default()).solve_eigenvalue(&xs, None)?;
/// assert!((sol.keff - 1.2).abs() < 1.0e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Moc2dSolver<'a> {
    trace: &'a MocRayTrace,
    cfg: MocSolverConfig,
}

// - implementations section                                                          - //

impl<'a> Moc2dSolver<'a> {
    // constructors
    /// Creates a new 2D MOC solver over `trace` with configuration `cfg`.
    #[must_use]
    pub const fn new(trace: &'a MocRayTrace, cfg: MocSolverConfig) -> Self {
        Self { trace, cfg }
    }

    /// Allocates reusable scratch buffers once per solve (or per axial slice in `2D/1D`).
    fn alloc_workspace(&self, ng: usize) -> MocWorkspace {
        let n_fsr = self.trace.n_fsr;
        let n_rays = self.trace.rays.len();
        let n_polar = self.cfg.polar.sin_theta.len();
        let psi_len = n_rays * 2 * n_polar * ng;
        let max_segs = self
            .trace
            .ray_offsets
            .windows(2)
            .map(|w| u32_to_usize(w[1].saturating_sub(w[0])))
            .max()
            .unwrap_or(0);
        let (par_flux_chunks, par_out_chunks, par_ome_caches) =
            if n_rays >= PAR_RAY_THRESHOLD {
                let n_chunks = par_chunk_count(n_rays);
                let chunk_size = n_rays.div_ceil(n_chunks);
                let fluxes = (0..n_chunks).map(|_| vec![0.0_f64; n_fsr]).collect();
                let outs = (0..n_chunks)
                    .map(|c| {
                        let r_start = c * chunk_size;
                        let r_end = (r_start + chunk_size).min(n_rays);
                        vec![0.0_f64; r_end.saturating_sub(r_start) * 2 * n_polar]
                    })
                    .collect();
                let caches = (0..n_chunks)
                    .map(|_| vec![[0.0_f64; 3]; max_segs])
                    .collect();
                (fluxes, outs, caches)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
        MocWorkspace {
            n_fsr,
            ng,
            n_rays,
            n_polar,
            flux_new: vec![0.0_f64; n_fsr],
            fiss_src: vec![0.0_f64; n_fsr],
            fiss_src_new: vec![0.0_f64; n_fsr],
            self_scat: vec![0.0_f64; n_fsr],
            q_bar: vec![0.0_f64; n_fsr],
            q_iter: vec![0.0_f64; n_fsr],
            psi_cur: vec![0.0_f64; psi_len],
            psi_next: vec![0.0_f64; psi_len],
            ray_ome_cache: vec![[0.0_f64; 3]; max_segs],
            par_flux_chunks,
            par_out_chunks,
            par_ome_caches,
            last_keff: None,
            aa: AndersonState::new(n_fsr, self.cfg.anderson_depth),
        }
    }

    /// Precomputes `O(ng * n_fsr)` per-group total cross sections, inverse total cross
    /// sections, and combined `1 / (sig_t * geom_volume)` factors — zero `exp_m1` calls and
    /// zero segment-sized attenuation tables.
    fn precompute_fsr_xs(
        &self,
        xs: &MacroXsField,
        extra_abs: Option<&[f64]>,
    ) -> Result<[Vec<f64>; 3], NeutronicsError> {
        let n_fsr = self.trace.n_fsr;
        let ng = xs.n_groups;
        let mut sig_t_all = vec![0.0_f64; ng * n_fsr];
        let mut inv_sig_t_all = vec![0.0_f64; ng * n_fsr];
        let mut inv_sig_t_vol_all = vec![0.0_f64; ng * n_fsr];

        for g in 0..ng {
            let st_row = &mut sig_t_all[g * n_fsr..(g + 1) * n_fsr];
            let ist_row = &mut inv_sig_t_all[g * n_fsr..(g + 1) * n_fsr];
            let istv_row = &mut inv_sig_t_vol_all[g * n_fsr..(g + 1) * n_fsr];
            for (fsr, reg) in self.trace.regions.iter().enumerate() {
                let mat = reg.material_id;
                let ext = extra_abs.map_or(0.0, |e| e[fsr * ng + g]);
                let sig_t = xs.sig_t(mat, g) + ext;
                if !sig_t.is_finite() || sig_t <= 0.0 {
                    return Err(NeutronicsError::InvalidInput(format!(
                        "Moc2dSolver non-positive total XS {sig_t} at fsr={fsr}, group={g}"
                    )));
                }
                st_row[fsr] = sig_t;
                let inv_st = 1.0 / sig_t;
                ist_row[fsr] = inv_st;
                istv_row[fsr] = inv_st / reg.geom_volume;
            }
        }
        Ok([sig_t_all, inv_sig_t_all, inv_sig_t_vol_all])
    }

    // functions
    /// Solves the multi-group 2D MOC eigenvalue problem with optional per-FSR buckling/leakage
    /// cross-section increment `extra_abs` (`[fsr * n_groups + g]`, e.g. from `2D/1D` coupling).
    ///
    /// Material cross sections in `xs` are indexed by `MocFsrRegion::material_id`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if inputs are invalid, cross sections are non-finite or
    /// non-positive, the problem is non-fissile, or power iteration fails to converge.
    pub fn solve_eigenvalue(
        &self,
        xs: &MacroXsField,
        extra_abs: Option<&[f64]>,
    ) -> Result<MocEigenSolution, NeutronicsError> {
        let mut ws = None;
        self.solve_eigenvalue_with_workspace(xs, extra_abs, None, &mut ws, true)
    }

    /// Solves the multi-group 2D MOC eigenvalue problem reusing an optional persistent
    /// [`MocWorkspace`] (preserving warm cyclic ray boundary fluxes `psi_cur`) and an
    /// optional initial scalar flux guess `init_flux` (`len == n_fsr * n_groups`).
    ///
    /// Setting `parallel_rays = false` avoids nested `rayon` contention when the caller is
    /// already solving independent axial slices in parallel (`Moc2d1dSolver`).
    #[allow(
        clippy::too_many_lines,
        reason = "validates dimensions, reuses workspace, and drives safeguarded Anderson outer loop"
    )]
    pub(super) fn solve_eigenvalue_with_workspace(
        &self,
        xs: &MacroXsField,
        extra_abs: Option<&[f64]>,
        init_flux: Option<&[f64]>,
        ws_slot: &mut Option<MocWorkspace>,
        parallel_rays: bool,
    ) -> Result<MocEigenSolution, NeutronicsError> {
        let n_fsr = self.trace.n_fsr;
        let ng = xs.n_groups;
        let n_rays = self.trace.rays.len();
        let n_polar = self.cfg.polar.sin_theta.len();
        if ng == 0 || n_fsr == 0 {
            return Err(NeutronicsError::InvalidInput(
                "Moc2dSolver requires n_fsr >= 1 and n_groups >= 1".to_owned(),
            ));
        }
        if self
            .cfg
            .polar
            .sin_theta
            .iter()
            .any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(NeutronicsError::InvalidInput(
                "Moc2dSolver polar sin_theta must be finite and > 0".to_owned(),
            ));
        }
        if let Some(ext) = extra_abs
            && ext.len() != n_fsr * ng
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "Moc2dSolver extra_abs len ({}) != n_fsr * n_groups ({})",
                ext.len(),
                n_fsr * ng
            )));
        }
        let max_mat = self
            .trace
            .regions
            .iter()
            .map(|r| r.material_id)
            .max()
            .unwrap_or(0);
        if max_mat >= xs.n_cells {
            return Err(NeutronicsError::InvalidInput(format!(
                "Moc2dSolver material_id {max_mat} >= xs.n_cells ({})",
                xs.n_cells
            )));
        }

        let needs_alloc = ws_slot.as_ref().is_none_or(|w| {
            !w.matches_dims(n_fsr, ng, n_rays, n_polar, self.cfg.anderson_depth)
        });
        if needs_alloc {
            *ws_slot = Some(self.alloc_workspace(ng));
        }
        let Some(ws) = ws_slot.as_mut() else {
            return Err(NeutronicsError::InvalidInput(
                "Moc2dSolver failed to initialize workspace".to_owned(),
            ));
        };
        ws.aa.reset();

        let (mut flux, warm_start) = match init_flux {
            Some(guess)
                if guess.len() == n_fsr * ng
                    && guess.iter().all(|v| v.is_finite() && *v >= 0.0) =>
            {
                (guess.to_vec(), true)
            }
            _ => {
                ws.psi_cur.fill(0.0);
                (vec![1.0_f64; n_fsr * ng], false)
            }
        };
        let [sig_t_all, inv_sig_t_all, inv_sig_t_vol_all] =
            self.precompute_fsr_xs(xs, extra_abs)?;

        let mut fiss_total = self.compute_fission_source(xs, &flux, &mut ws.fiss_src);
        if fiss_total <= 0.0 || !fiss_total.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "Moc2dSolver system is non-fissile (zero fission source)".to_owned(),
            ));
        }
        let inv_f0 = 1.0 / fiss_total;
        for v in &mut ws.fiss_src {
            *v *= inv_f0;
        }
        let mut keff = if warm_start {
            ws.last_keff
                .filter(|&k| k.is_finite() && k > 0.0)
                .unwrap_or(1.0_f64)
        } else {
            1.0_f64
        };
        let mut outer_iters = 0_usize;
        let mut residual = f64::INFINITY;

        for iter in 0..self.cfg.max_outer {
            outer_iters = iter + 1;
            self.solve_all_groups_inner(
                xs,
                keff,
                &sig_t_all,
                &inv_sig_t_all,
                &inv_sig_t_vol_all,
                &mut flux,
                ws,
                parallel_rays,
            );

            fiss_total = self.compute_fission_source(xs, &flux, &mut ws.fiss_src_new);
            if fiss_total <= 0.0 || !fiss_total.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "Moc2dSolver fission source collapsed".to_owned(),
                ));
            }
            let keff_new = keff * fiss_total;
            let inv_f = 1.0 / fiss_total;
            let mut max_rel_f = 0.0_f64;
            for (old, new) in ws.fiss_src.iter().zip(ws.fiss_src_new.iter_mut()) {
                let norm_new = *new * inv_f;
                *new = norm_new;
                let diff = (norm_new - *old).abs();
                let scale = norm_new.abs().max(old.abs()).max(1.0e-15);
                max_rel_f = max_rel_f.max(diff / scale);
            }
            // Scale flux and angular boundary fluxes consistently with normalized source.
            for f in &mut flux {
                *f *= inv_f;
            }
            for p in &mut ws.psi_cur {
                *p *= inv_f;
            }
            let dk_rel = (keff_new - keff).abs() / keff_new.abs().max(1.0e-15);
            keff = keff_new;
            residual = dk_rel.max(max_rel_f);
            if residual <= self.cfg.tol_outer {
                ws.fiss_src.copy_from_slice(&ws.fiss_src_new);
                break;
            }

            if iter == 0 {
                // Keep one pure Picard step before filling Anderson history so cold-start
                // `psi_cur = 0` boundary transients do not pollute early differences.
                ws.aa.reset();
                ws.fiss_src.copy_from_slice(&ws.fiss_src_new);
                continue;
            }
            let used_aa =
                ws.aa
                    .accelerate(&ws.fiss_src, &ws.fiss_src_new, &self.trace.regions);
            if used_aa {
                ws.fiss_src.copy_from_slice(&ws.aa.cand);
            } else {
                ws.fiss_src.copy_from_slice(&ws.fiss_src_new);
            }
        }

        if residual > self.cfg.tol_outer || !keff.is_finite() || keff <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "Moc2dSolver did not converge in {} iterations (residual={residual:.3e})",
                self.cfg.max_outer
            )));
        }
        ws.last_keff = Some(keff);

        let pin_powers = self.compute_pin_powers(xs, &flux);
        let homogenized = self.homogenize_xs(xs, &flux)?;
        Ok(MocEigenSolution {
            keff,
            flux,
            pin_powers,
            homogenized,
            outer_iters,
            residual,
        })
    }

    /// Computes unnormalized volumetric fission production `sum_g nu_sig_f[g] * flux[fsr, g]`
    /// and returns the core-integrated fission source.
    fn compute_fission_source(
        &self,
        xs: &MacroXsField,
        flux: &[f64],
        fiss_src: &mut [f64],
    ) -> f64 {
        let ng = xs.n_groups;
        let mut total = 0.0_f64;
        for (fsr, reg) in self.trace.regions.iter().enumerate() {
            let mat = reg.material_id;
            let mut sum = 0.0_f64;
            for g in 0..ng {
                sum += xs.nu_sig_f(mat, g) * flux[fsr * ng + g];
            }
            fiss_src[fsr] = sum;
            total += sum * reg.geom_volume;
        }
        total
    }

    /// Performs Gauss-Seidel energy sweeps over all groups for a fixed fission source,
    /// evaluating `1 - exp(-tau)` on the fly via the L1-resident [`MocExpLut`].
    #[allow(
        clippy::too_many_arguments,
        reason = "internal MOC workspace reuse avoids per-outer heap allocations"
    )]
    fn solve_all_groups_inner(
        &self,
        xs: &MacroXsField,
        keff: f64,
        sig_t_all: &[f64],
        inv_sig_t_all: &[f64],
        inv_sig_t_vol_all: &[f64],
        flux: &mut [f64],
        ws: &mut MocWorkspace,
        parallel_rays: bool,
    ) {
        let n_fsr = self.trace.n_fsr;
        let ng = xs.n_groups;
        let n_rays = self.trace.rays.len();
        let n_polar = self.cfg.polar.sin_theta.len();
        let inv_k = 1.0 / keff;
        let g_stride = n_rays * 2 * n_polar;
        let lut = global_moc_exp_lut();

        for g in 0..ng {
            let sig_t_g = &sig_t_all[g * n_fsr..(g + 1) * n_fsr];
            let ist_g = &inv_sig_t_all[g * n_fsr..(g + 1) * n_fsr];
            let istv_g = &inv_sig_t_vol_all[g * n_fsr..(g + 1) * n_fsr];
            for (fsr, reg) in self.trace.regions.iter().enumerate() {
                let mat = reg.material_id;
                let s0 = xs.sig_s0_cell(mat);
                let row_s = u32_to_usize(s0.indptr[g]);
                let row_e = u32_to_usize(s0.indptr[g + 1]);
                let mut scat_self = 0.0_f64;
                let mut scat_other = 0.0_f64;
                for k in row_s..row_e {
                    let g_from = u32_to_usize(s0.indices[k]);
                    let val = s0.values[k];
                    if g_from == g {
                        scat_self += val;
                    } else {
                        scat_other += val * flux[fsr * ng + g_from];
                    }
                }
                ws.self_scat[fsr] = scat_self * ist_g[fsr];
                ws.q_bar[fsr] =
                    (xs.chi(mat, g) * inv_k * ws.fiss_src[fsr] + scat_other) * ist_g[fsr];
            }

            let mut psi_slice = &mut ws.psi_cur[g * g_stride..(g + 1) * g_stride];
            let mut psi_tmp = &mut ws.psi_next[g * g_stride..(g + 1) * g_stride];
            let mut swapped = false;
            for _inner in 0..self.cfg.max_inner {
                for fsr in 0..n_fsr {
                    ws.q_iter[fsr] =
                        ws.q_bar[fsr] + ws.self_scat[fsr] * flux[fsr * ng + g];
                }
                self.sweep_group_once(
                    lut,
                    sig_t_g,
                    istv_g,
                    &ws.q_iter,
                    psi_slice,
                    psi_tmp,
                    &mut ws.flux_new,
                    &mut ws.ray_ome_cache,
                    &mut ws.par_flux_chunks,
                    &mut ws.par_out_chunks,
                    &mut ws.par_ome_caches,
                    parallel_rays,
                );
                std::mem::swap(&mut psi_slice, &mut psi_tmp);
                swapped = !swapped;
                let mut max_rel = 0.0_f64;
                for fsr in 0..n_fsr {
                    let old = flux[fsr * ng + g];
                    let new = ws.flux_new[fsr];
                    let diff = (new - old).abs();
                    let denom = new.abs().max(old.abs()).max(1.0e-15);
                    max_rel = max_rel.max(diff / denom);
                    flux[fsr * ng + g] = new;
                }
                if max_rel <= self.cfg.tol_inner {
                    break;
                }
            }
            if swapped {
                // Keep latest angular boundary fluxes in `ws.psi_cur` for the next outer step.
                psi_tmp.copy_from_slice(psi_slice);
            }
        }
    }

    /// Executes one full forward+backward 2D MOC transport sweep across flat CSR ray
    /// segments using the L1-resident [`MocExpLut`] on the fly and deterministic `rayon`
    /// ray-chunk parallelism when `n_rays >= 64`.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "zero-table on-the-fly polar-fused LUT sweep with deterministic chunk reduction"
    )]
    fn sweep_group_once(
        &self,
        lut: &MocExpLut,
        sig_t: &[f64],
        inv_sig_t_vol: &[f64],
        q_bar: &[f64],
        psi_cur: &[f64],
        psi_next: &mut [f64],
        flux_out: &mut [f64],
        ray_ome_cache: &mut [[f64; 3]],
        par_flux_chunks: &mut [Vec<f64>],
        par_out_chunks: &mut [Vec<f64>],
        par_ome_caches: &mut [Vec<[f64; 3]>],
        parallel_rays: bool,
    ) {
        let n_fsr = self.trace.n_fsr;
        let n_rays = self.trace.rays.len();
        let n_polar = self.cfg.polar.sin_theta.len();
        let ray_offsets = &self.trace.ray_offsets;
        let seg_fsr_ids = &self.trace.seg_fsr_ids;
        let seg_lengths = &self.trace.seg_lengths;
        flux_out.fill(0.0);

        if n_polar == 3 {
            let sin_t = self.cfg.polar.sin_theta;
            let weights = self.cfg.polar.weights;
            let inv_s_scaled = [
                MOC_EXP_LUT_INV_H / sin_t[0],
                MOC_EXP_LUT_INV_H / sin_t[1],
                MOC_EXP_LUT_INV_H / sin_t[2],
            ];
            let wp = [
                weights[0] * sin_t[0],
                weights[1] * sin_t[1],
                weights[2] * sin_t[2],
            ];
            let p1_off = n_rays * 2;
            let p2_off = n_rays * 4;

            if parallel_rays && n_rays >= PAR_RAY_THRESHOLD && !par_flux_chunks.is_empty()
            {
                let n_chunks = par_flux_chunks.len();
                let chunk_size = n_rays.div_ceil(n_chunks);
                let rays = &self.trace.rays;

                par_flux_chunks
                    .par_iter_mut()
                    .zip(par_out_chunks.par_iter_mut())
                    .zip(par_ome_caches.par_iter_mut())
                    .enumerate()
                    .for_each(|(c_idx, ((local_flux, local_out), ome_cache))| {
                        local_flux.fill(0.0);
                        let r_start = c_idx * chunk_size;
                        let r_end = (r_start + chunk_size).min(n_rays);
                        for (loc_r, r_idx) in (r_start..r_end).enumerate() {
                            let ray = &rays[r_idx];
                            let out_vals = sweep_ray_ty3(
                                lut,
                                r_idx,
                                ray.weight,
                                n_rays,
                                ray_offsets,
                                seg_fsr_ids,
                                seg_lengths,
                                sig_t,
                                q_bar,
                                psi_cur,
                                inv_s_scaled,
                                wp,
                                ome_cache,
                                local_flux,
                            );
                            let dst = &mut local_out[loc_r * 6..loc_r * 6 + 6];
                            dst.copy_from_slice(&out_vals);
                        }
                    });

                // Deterministic chunk-order flux reduction and outgoing boundary scatter.
                for (c_idx, (local_flux, local_out)) in par_flux_chunks
                    .iter()
                    .zip(par_out_chunks.iter())
                    .enumerate()
                {
                    for fsr in 0..n_fsr {
                        flux_out[fsr] += local_flux[fsr];
                    }
                    let r_start = c_idx * chunk_size;
                    let r_end = (r_start + chunk_size).min(n_rays);
                    for (loc_r, r_idx) in (r_start..r_end).enumerate() {
                        let ray = &rays[r_idx];
                        let ov = &local_out[loc_r * 6..loc_r * 6 + 6];
                        let f_out = ray.fwd_next_ray * 2 + usize::from(ray.fwd_next_dir);
                        if ray.fwd_vacuum {
                            psi_next[f_out] = 0.0;
                            psi_next[p1_off + f_out] = 0.0;
                            psi_next[p2_off + f_out] = 0.0;
                        } else {
                            psi_next[f_out] = ov[0];
                            psi_next[p1_off + f_out] = ov[1];
                            psi_next[p2_off + f_out] = ov[2];
                        }
                        let b_out = ray.bwd_next_ray * 2 + usize::from(ray.bwd_next_dir);
                        if ray.bwd_vacuum {
                            psi_next[b_out] = 0.0;
                            psi_next[p1_off + b_out] = 0.0;
                            psi_next[p2_off + b_out] = 0.0;
                        } else {
                            psi_next[b_out] = ov[3];
                            psi_next[p1_off + b_out] = ov[4];
                            psi_next[p2_off + b_out] = ov[5];
                        }
                    }
                }
            } else {
                for (r_idx, ray) in self.trace.rays.iter().enumerate() {
                    let ov = sweep_ray_ty3(
                        lut,
                        r_idx,
                        ray.weight,
                        n_rays,
                        ray_offsets,
                        seg_fsr_ids,
                        seg_lengths,
                        sig_t,
                        q_bar,
                        psi_cur,
                        inv_s_scaled,
                        wp,
                        ray_ome_cache,
                        flux_out,
                    );
                    let f_out = ray.fwd_next_ray * 2 + usize::from(ray.fwd_next_dir);
                    if ray.fwd_vacuum {
                        psi_next[f_out] = 0.0;
                        psi_next[p1_off + f_out] = 0.0;
                        psi_next[p2_off + f_out] = 0.0;
                    } else {
                        psi_next[f_out] = ov[0];
                        psi_next[p1_off + f_out] = ov[1];
                        psi_next[p2_off + f_out] = ov[2];
                    }
                    let b_out = ray.bwd_next_ray * 2 + usize::from(ray.bwd_next_dir);
                    if ray.bwd_vacuum {
                        psi_next[b_out] = 0.0;
                        psi_next[p1_off + b_out] = 0.0;
                        psi_next[p2_off + b_out] = 0.0;
                    } else {
                        psi_next[b_out] = ov[3];
                        psi_next[p1_off + b_out] = ov[4];
                        psi_next[p2_off + b_out] = ov[5];
                    }
                }
            }
        } else {
            sweep_generic_polar(
                lut,
                &self.trace.rays,
                ray_offsets,
                seg_fsr_ids,
                seg_lengths,
                sig_t,
                q_bar,
                &self.cfg.polar.sin_theta,
                &self.cfg.polar.weights,
                psi_cur,
                psi_next,
                flux_out,
            );
        }

        for fsr in 0..n_fsr {
            flux_out[fsr] = q_bar[fsr] + flux_out[fsr] * inv_sig_t_vol[fsr];
        }
    }

    /// Computes 4-side assembly discontinuity factor estimates `[west, east, south, north]`
    /// per energy group from the outermost pin-cell ring fluxes divided by the slice-mean
    /// scalar flux.
    #[must_use]
    pub fn compute_surface_adfs(&self, flux: &[f64], n_groups: usize) -> Vec<[f64; 4]> {
        let nx = self.trace.nx;
        let ny = self.trace.ny;
        let mut avg = vec![0.0_f64; n_groups];
        let mut vol_tot = 0.0_f64;
        let mut side_sum = vec![[0.0_f64; 4]; n_groups];
        let mut side_vol = [0.0_f64; 4];
        for (fsr, reg) in self.trace.regions.iter().enumerate() {
            let v = reg.geom_volume;
            vol_tot += v;
            for g in 0..n_groups {
                avg[g] += flux[fsr * n_groups + g] * v;
            }
            if let Some(pid) = reg.pin_id {
                let ix = pid % nx;
                let iy = pid / nx;
                let on_side = [ix == 0, ix + 1 == nx, iy == 0, iy + 1 == ny];
                for s in 0..4 {
                    if on_side[s] {
                        side_vol[s] += v;
                        for g in 0..n_groups {
                            side_sum[g][s] += flux[fsr * n_groups + g] * v;
                        }
                    }
                }
            }
        }
        let mut adfs = vec![[1.0_f64; 4]; n_groups];
        for g in 0..n_groups {
            let mean_g = if vol_tot > 0.0 { avg[g] / vol_tot } else { 0.0 };
            if mean_g > 1.0e-30 {
                for s in 0..4 {
                    if side_vol[s] > 0.0 {
                        adfs[g][s] =
                            ((side_sum[g][s] / side_vol[s]) / mean_g).max(1.0e-6);
                    }
                }
            }
        }
        adfs
    }

    /// Computes normalized pin powers (`mean == 1.0` across fissile pins).
    fn compute_pin_powers(&self, xs: &MacroXsField, flux: &[f64]) -> Vec<f64> {
        let ng = xs.n_groups;
        let mut powers = vec![0.0_f64; self.trace.pin_count];
        for (fsr, reg) in self.trace.regions.iter().enumerate() {
            let Some(pid) = reg.pin_id else {
                continue;
            };
            let mat = reg.material_id;
            let mut p_density = 0.0_f64;
            for g in 0..ng {
                p_density += xs.nu_sig_f(mat, g) * flux[fsr * ng + g];
            }
            powers[pid] += p_density * reg.geom_volume;
        }
        let fissile_count = powers.iter().filter(|&&p| p > 0.0).count();
        let total: f64 = powers.iter().sum();
        if fissile_count > 0 && total > 0.0 {
            let norm = usize_to_f64_solver(fissile_count) / total;
            for p in &mut powers {
                *p *= norm;
            }
        }
        powers
    }

    /// Computes flux-volume-weighted homogenized cross sections over the full 2D slice.
    fn homogenize_xs(
        &self,
        xs: &MacroXsField,
        flux: &[f64],
    ) -> Result<MocHomogenizedXs, NeutronicsError> {
        let ng = xs.n_groups;
        let mut fvol = vec![0.0_f64; ng];
        let mut sig_t = vec![0.0_f64; ng];
        let mut sig_tr = vec![0.0_f64; ng];
        let mut sig_a = vec![0.0_f64; ng];
        let mut nu_sig_f = vec![0.0_f64; ng];
        let mut chi_num = vec![0.0_f64; ng];
        let mut sig_s0 = vec![0.0_f64; ng * ng];
        let mut fiss_total = 0.0_f64;

        for (fsr, reg) in self.trace.regions.iter().enumerate() {
            let mat = reg.material_id;
            let s0 = xs.sig_s0_cell(mat);
            let v = reg.geom_volume;
            let mut f_reg = 0.0_f64;
            for g in 0..ng {
                let w = flux[fsr * ng + g] * v;
                fvol[g] += w;
                sig_t[g] += xs.sig_t(mat, g) * w;
                sig_tr[g] += xs.sig_tr(mat, g) * w;
                sig_a[g] += xs.sig_a(mat, g) * w;
                let nsf = xs.nu_sig_f(mat, g);
                nu_sig_f[g] += nsf * w;
                f_reg += nsf * w;

                let row_s = u32_to_usize(s0.indptr[g]);
                let row_e = u32_to_usize(s0.indptr[g + 1]);
                for k in row_s..row_e {
                    let g_from = u32_to_usize(s0.indices[k]);
                    let w_from = flux[fsr * ng + g_from] * v;
                    sig_s0[g * ng + g_from] += s0.values[k] * w_from;
                }
            }
            fiss_total += f_reg;
            for (g, chi_g) in chi_num.iter_mut().enumerate().take(ng) {
                *chi_g += xs.chi(mat, g) * f_reg;
            }
        }

        let mut diff_coeff = vec![0.0_f64; ng];
        let mut chi = vec![0.0_f64; ng];
        for g in 0..ng {
            if fvol[g] <= 0.0 || !fvol[g].is_finite() {
                return Err(NeutronicsError::InvalidInput(format!(
                    "Moc2dSolver zero or non-finite group-{g} integrated flux for homogenization"
                )));
            }
            let inv = 1.0 / fvol[g];
            sig_t[g] *= inv;
            sig_tr[g] *= inv;
            diff_coeff[g] = 1.0 / (3.0 * sig_tr[g].max(1.0e-15));
            sig_a[g] *= inv;
            nu_sig_f[g] *= inv;
            chi[g] = if fiss_total > 0.0 {
                chi_num[g] / fiss_total
            } else {
                0.0
            };
        }
        for g_to in 0..ng {
            for g_from in 0..ng {
                sig_s0[g_to * ng + g_from] /= fvol[g_from];
            }
        }

        Ok(MocHomogenizedXs {
            n_groups: ng,
            sig_t,
            sig_tr,
            diff_coeff,
            sig_a,
            nu_sig_f,
            chi,
            sig_s0,
        })
    }
}

// - functions section                                                                - //

/// Returns the deterministic parallel chunk count for `n_rays >= PAR_RAY_THRESHOLD`.
///
/// Uses `2 * n_threads` chunks (capped at `n_rays / 32`) so faster cores steal work from
/// slower efficiency cores while keeping deterministic chunk-order reduction negligible.
#[inline]
#[must_use]
fn par_chunk_count(n_rays: usize) -> usize {
    let max_by_rays = (n_rays / 32).max(1);
    let target = rayon::current_num_threads().max(1) * 2;
    target.min(max_by_rays)
}

/// Fused 3-polar Tabuchi-Yamamoto forward+backward sweep along a single ray evaluating
/// `1 - exp(-tau)` on the fly via the L1-resident [`MocExpLut`] during the forward pass
/// and reusing the `O(max_segs_per_ray)` ray-local attenuation slice for the backward pass.
///
/// Returns outgoing angular fluxes `[pf0, pf1, pf2, pb0, pb1, pb2]`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "register-resident inner ray kernel avoids struct indirection overhead"
)]
fn sweep_ray_ty3(
    lut: &MocExpLut,
    r_idx: usize,
    ray_weight: f64,
    n_rays: usize,
    ray_offsets: &[u32],
    seg_fsr_ids: &[u32],
    seg_lengths: &[f64],
    sig_t: &[f64],
    q_bar: &[f64],
    psi_cur: &[f64],
    inv_s: [f64; 3],
    wp: [f64; 3],
    ome_cache: &mut [[f64; 3]],
    flux_out: &mut [f64],
) -> [f64; 6] {
    let w0 = wp[0] * ray_weight;
    let w1 = wp[1] * ray_weight;
    let w2 = wp[2] * ray_weight;
    let start = u32_to_usize(ray_offsets[r_idx]);
    let end = u32_to_usize(ray_offsets[r_idx + 1]);
    let fsrs = &seg_fsr_ids[start..end];
    let lens = &seg_lengths[start..end];
    let omes = &mut ome_cache[..fsrs.len()];
    let p1_off = n_rays * 2;
    let p2_off = n_rays * 4;

    // Forward direction (+Omega): evaluate the 3 polar attenuations once per segment.
    let f_in = r_idx * 2;
    let mut pf0 = psi_cur[f_in];
    let mut pf1 = psi_cur[p1_off + f_in];
    let mut pf2 = psi_cur[p2_off + f_in];
    for ((&fsr_u32, &seg_len), ome) in fsrs.iter().zip(lens).zip(omes.iter_mut()) {
        let fsr = u32_to_usize(fsr_u32);
        let base_tau = sig_t[fsr] * seg_len;
        let e0 = lut.eval_scaled(base_tau * inv_s[0]);
        let e1 = lut.eval_scaled(base_tau * inv_s[1]);
        let e2 = lut.eval_scaled(base_tau * inv_s[2]);
        *ome = [e0, e1, e2];
        let q = q_bar[fsr];
        let d0 = (pf0 - q) * e0;
        let d1 = (pf1 - q) * e1;
        let d2 = (pf2 - q) * e2;
        pf0 -= d0;
        pf1 -= d1;
        pf2 -= d2;
        flux_out[fsr] += d0 * w0 + d1 * w1 + d2 * w2;
    }

    // Backward direction (-Omega): reuse the ray-local attenuation slice (zero LUT calls).
    let b_in = f_in + 1;
    let mut pb0 = psi_cur[b_in];
    let mut pb1 = psi_cur[p1_off + b_in];
    let mut pb2 = psi_cur[p2_off + b_in];
    for (&fsr_u32, ome) in fsrs.iter().rev().zip(omes.iter().rev()) {
        let fsr = u32_to_usize(fsr_u32);
        let q = q_bar[fsr];
        let d0 = (pb0 - q) * ome[0];
        let d1 = (pb1 - q) * ome[1];
        let d2 = (pb2 - q) * ome[2];
        pb0 -= d0;
        pb1 -= d1;
        pb2 -= d2;
        flux_out[fsr] += d0 * w0 + d1 * w1 + d2 * w2;
    }

    [pf0, pf1, pf2, pb0, pb1, pb2]
}

/// Generic `n_polar` fallback sweep evaluating `1 - exp(-tau)` on the fly via [`MocExpLut`].
#[allow(
    clippy::too_many_arguments,
    reason = "fallback sweep mirrors fused fast path without precomputed attenuation tables"
)]
fn sweep_generic_polar(
    lut: &MocExpLut,
    rays: &[MocRay],
    ray_offsets: &[u32],
    seg_fsr_ids: &[u32],
    seg_lengths: &[f64],
    sig_t: &[f64],
    q_bar: &[f64],
    sin_theta: &[f64],
    weights: &[f64],
    psi_cur: &[f64],
    psi_next: &mut [f64],
    flux_out: &mut [f64],
) {
    let n_rays = rays.len();
    for (p_idx, (&sin_t, &w_p)) in sin_theta.iter().zip(weights).enumerate() {
        let p_off = p_idx * n_rays * 2;
        let inv_sin_scaled = MOC_EXP_LUT_INV_H / sin_t;
        let w_polar = w_p * sin_t;
        for (r_idx, ray) in rays.iter().enumerate() {
            let w_seg = w_polar * ray.weight;
            let start = u32_to_usize(ray_offsets[r_idx]);
            let end = u32_to_usize(ray_offsets[r_idx + 1]);
            let fsrs = &seg_fsr_ids[start..end];
            let lens = &seg_lengths[start..end];

            let mut psi_f = psi_cur[p_off + r_idx * 2];
            for (&fsr_u32, &seg_len) in fsrs.iter().zip(lens) {
                let fsr = u32_to_usize(fsr_u32);
                let ome = lut.eval_scaled(sig_t[fsr] * seg_len * inv_sin_scaled);
                let delta_psi = (psi_f - q_bar[fsr]) * ome;
                psi_f -= delta_psi;
                flux_out[fsr] += delta_psi * w_seg;
            }
            psi_next[p_off + ray.fwd_next_ray * 2 + usize::from(ray.fwd_next_dir)] =
                if ray.fwd_vacuum { 0.0 } else { psi_f };

            let mut psi_b = psi_cur[p_off + r_idx * 2 + 1];
            for (&fsr_u32, &seg_len) in fsrs.iter().rev().zip(lens.iter().rev()) {
                let fsr = u32_to_usize(fsr_u32);
                let ome = lut.eval_scaled(sig_t[fsr] * seg_len * inv_sin_scaled);
                let delta_psi = (psi_b - q_bar[fsr]) * ome;
                psi_b -= delta_psi;
                flux_out[fsr] += delta_psi * w_seg;
            }
            psi_next[p_off + ray.bwd_next_ray * 2 + usize::from(ray.bwd_next_dir)] =
                if ray.bwd_vacuum { 0.0 } else { psi_b };
        }
    }
}

/// Solves a tiny regularized `m x m` linear system `A x = b` via Gaussian elimination with
/// partial pivoting, returning `None` when ill-conditioned or non-finite.
fn solve_normal_equations(a: &mut [f64], b: &mut [f64], m: usize) -> Option<Vec<f64>> {
    let mut diag_max = 0.0_f64;
    for i in 0..m {
        let d = a[i * m + i];
        if !d.is_finite() {
            return None;
        }
        diag_max = diag_max.max(d.abs());
    }
    if diag_max <= 1.0e-30 {
        return None;
    }
    let reg = 1.0e-12 * diag_max;
    for i in 0..m {
        a[i * m + i] += reg;
    }

    for k in 0..m {
        let mut piv_row = k;
        let mut piv_abs = a[k * m + k].abs();
        for i in (k + 1)..m {
            let v = a[i * m + k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }
        if !piv_abs.is_finite() || piv_abs <= 1.0e-18 * diag_max {
            return None;
        }
        if piv_row != k {
            for j in k..m {
                a.swap(k * m + j, piv_row * m + j);
            }
            b.swap(k, piv_row);
        }
        let piv = a[k * m + k];
        for i in (k + 1)..m {
            let factor = a[i * m + k] / piv;
            a[i * m + k] = 0.0;
            for j in (k + 1)..m {
                a[i * m + j] -= factor * a[k * m + j];
            }
            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0_f64; m];
    for i in (0..m).rev() {
        let mut s = b[i];
        for j in (i + 1)..m {
            s -= a[i * m + j] * x[j];
        }
        let xi = s / a[i * m + i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

/// Exact `usize` to `f64` conversion avoiding `as` casts.
#[inline]
#[must_use]
fn usize_to_f64_solver(n: usize) -> f64 {
    let hi = u32::try_from(n >> 32).unwrap_or(0);
    let lo = u32::try_from(n & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}
