// SPDX-License-Identifier: MIT

//! Generalized Perturbation Theory (GPT), exact discrete-adjoint `k_eff` sensitivities,
//! sandwich uncertainty propagation, and Generalized Linear Least Squares (GLLS) data
//! assimilation built on verified sparse-adjoint primitives (`atome_kernel::sparse_adjoint`).
//!
//! # Examples
//!
//! ```
//! use atome_neutronics::gpt::{GllsConfig, run_glls_assimilation, sandwich_variance};
//!
//! let sens = vec![0.80, -0.35, 0.15, 0.90];
//! let c_x = vec![1.6e-3, 0.0, 0.0, 2.5e-3];
//! let c_r = sandwich_variance(2, 2, &sens, &c_x)?;
//! assert!(c_r[0] > 0.0 && c_r[3] > 0.0);
//! let c_e = vec![1.6e-5, 0.0, 0.0, 1.6e-5];
//! let res = run_glls_assimilation(2, 2, &sens, &c_x, &c_e, &[0.02, -0.01], GllsConfig::default())?;
//! assert!(res.mean_variance_ratio < 0.2);
//! # Ok::<(), atome_neutronics::NeutronicsError>(())
//! ```

use atome_data::CsrMatrixF64;
use atome_kernel::cast::u32_to_usize;
use atome_kernel::sparse_adjoint::{
    csr_spmv_f64, csr_transpose_pattern_and_perm, csr_transpose_values,
    implicit_linear_solve_adjoint_vjp_f64,
};

use crate::error::NeutronicsError;

// - structures section                                                               - //

/// Definition of a linear flux response ratio `R(phi) = <s1, phi> / <s2, phi>`.
#[derive(Clone, Debug, PartialEq)]
pub struct GptResponseRatio {
    /// Numerator reaction-rate weight vector `s1`.
    pub num_weights: Vec<f64>,
    /// Denominator reaction-rate weight vector `s2`.
    pub den_weights: Vec<f64>,
}

/// Perturbation descriptor for a single macroscopic parameter `sigma` affecting
/// `M`, `F`, and optionally the numerator/denominator vectors `s1`, `s2`.
#[derive(Clone, Debug, PartialEq)]
pub struct GptParameterPert {
    /// Human-readable parameter name (e.g. `"sig_a_g1_r0"`).
    pub name: String,
    /// Nominal parameter value `sigma`.
    pub value: f64,
    /// Derivative entries `dM / dsigma` aligned with `M.values` (`len == M.values.len()`).
    pub dm_values: Vec<f64>,
    /// Derivative entries `dF / dsigma` aligned with `F.values` (`len == F.values.len()`).
    pub df_values: Vec<f64>,
    /// Optional numerator weight derivative `ds1 / dsigma` (`len == n` if present).
    pub ds1: Option<Vec<f64>>,
    /// Optional denominator weight derivative `ds2 / dsigma` (`len == n` if present).
    pub ds2: Option<Vec<f64>>,
}

/// Output of a singular generalized-adjoint GPT solve for one response ratio.
#[derive(Clone, Debug, PartialEq)]
pub struct GptResult {
    /// Nominal response ratio value `R(phi) = <s1, phi> / <s2, phi>`.
    pub response_value: f64,
    /// Generalized adjoint vector `Gamma*` orthogonal to `F * phi`.
    pub gamma_star: Vec<f64>,
    /// Orthogonality check `|<Gamma*, F phi>| / (||Gamma*||_2 ||F phi||_2)`.
    pub orthogonality_err: f64,
    /// Normalized residual of `(M^T - (1/k) F^T) Gamma* = S*`.
    pub residual: f64,
    /// Number of deflated GMRES iterations executed.
    pub iters: usize,
    /// Relative sensitivity `(dR/R) / (dsigma/sigma)` per input parameter (direct + indirect).
    pub total_sensitivities: Vec<f64>,
    /// Direct-effect component of each relative sensitivity.
    pub direct_sensitivities: Vec<f64>,
    /// Indirect flux-perturbation component of each relative sensitivity.
    pub indirect_sensitivities: Vec<f64>,
}

/// Configuration for Generalized Linear Least Squares (`GLLS`) assimilation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GllsConfig {
    /// Tikhonov jitter added to the innovation matrix diagonal for stability (`>= 0`).
    pub diagonal_jitter: f64,
}

impl Default for GllsConfig {
    fn default() -> Self {
        Self {
            diagonal_jitter: 1.0e-14,
        }
    }
}

/// Output of a `GLLS` nuclear-data adjustment / assimilation step.
#[derive(Clone, Debug, PartialEq)]
pub struct GllsResult {
    /// Posterior relative parameter shift `dx_post = (x_post - x_prior) / x_prior`.
    pub dx_post: Vec<f64>,
    /// Posterior parameter covariance `C_post` (row-major `p x p`).
    pub c_post: Vec<f64>,
    /// Posterior relative response residuals `d_post = d - S * dx_post`.
    pub residual_post: Vec<f64>,
    /// Prior chi-squared statistic `d^T (S C_x S^T + C_e)^{-1} d`.
    pub chi2_prior: f64,
    /// Posterior experimental residual chi-squared `d_post^T C_e^{-1} d_post`.
    pub chi2_exp_post: f64,
    /// Prior experimental residual chi-squared `d^T C_e^{-1} d`.
    pub chi2_exp_prior: f64,
    /// Posterior parameter penalty chi-squared `dx_post^T C_x^{-1} dx_post`.
    pub chi2_param_post: f64,
    /// Mean diagonal ratio `C_post[i,i] / C_x[i,i]` (`< 1.0` when data reduces variance).
    pub mean_variance_ratio: f64,
}

// - functions section                                                                - //

/// Inner product `<a, b>`.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Euclidean norm `||a||_2`.
#[inline]
fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Computes exact CSR matrix transpose `(M^T)` via verified sparse-adjoint primitives
/// (`atome_kernel::sparse_adjoint`).
///
/// # Examples
///
/// ```
/// use atome_data::CsrMatrixF64;
/// use atome_neutronics::gpt::transpose_csr_c58;
///
/// let m = CsrMatrixF64 {
///     n_rows: 2,
///     n_cols: 2,
///     indptr: vec![0, 1, 3],
///     indices: vec![1, 0, 1],
///     values: vec![2.5, -1.0, 4.0],
/// };
/// let mt = transpose_csr_c58(&m)?;
/// assert_eq!(mt.entry(1, 0), 2.5);
/// assert_eq!(mt.entry(0, 1), -1.0);
/// # Ok::<(), atome_neutronics::NeutronicsError>(())
/// ```
///
/// # Errors
/// Returns [`NeutronicsError`] if `mat` fails CSR structural validation.
pub fn transpose_csr_c58(mat: &CsrMatrixF64) -> Result<CsrMatrixF64, NeutronicsError> {
    let nr = u32_to_usize(mat.n_rows);
    let nc = u32_to_usize(mat.n_cols);
    let (t_indptr, t_indices, perm) =
        csr_transpose_pattern_and_perm(nr, nc, &mat.indptr, &mat.indices)?;
    let t_values = csr_transpose_values(&mat.values, &perm)?;
    Ok(CsrMatrixF64 {
        n_rows: mat.n_cols,
        n_cols: mat.n_rows,
        indptr: t_indptr,
        indices: t_indices,
        values: t_values,
    })
}

/// Computes exact discrete-adjoint relative `k_eff` sensitivity
/// `S_sigma = -sigma * k * <phi*, (dM/dsigma - (1/k) dF/dsigma) phi> / <phi*, F phi>`
/// for each perturbation in `perts`, using the verified sparse-adjoint implicit VJP
/// [`implicit_linear_solve_adjoint_vjp_f64`].
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions mismatch, `keff <= 0`, `M`/`F` fail CSR
/// validation, or the adjoint denominator `<phi*, F phi>` is zero or non-finite.
pub fn compute_keff_sensitivities_gpt(
    loss_m: &CsrMatrixF64,
    fiss_f: &CsrMatrixF64,
    keff: f64,
    phi: &[f64],
    phi_star: &[f64],
    perts: &[GptParameterPert],
) -> Result<Vec<f64>, NeutronicsError> {
    let n = u32_to_usize(loss_m.n_rows);
    if loss_m.n_cols != loss_m.n_rows
        || fiss_f.n_rows != loss_m.n_rows
        || fiss_f.n_cols != loss_m.n_rows
    {
        return Err(NeutronicsError::InvalidInput(
            "compute_keff_sensitivities_gpt requires square matching M and F".to_owned(),
        ));
    }
    if phi.len() != n || phi_star.len() != n {
        return Err(NeutronicsError::InvalidInput(
            "compute_keff_sensitivities_gpt flux length mismatch".to_owned(),
        ));
    }
    if !keff.is_finite() || keff <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "compute_keff_sensitivities_gpt keff must be finite and > 0".to_owned(),
        ));
    }

    let mut f_phi = vec![0.0_f64; n];
    csr_spmv_f64(
        n,
        n,
        &fiss_f.indptr,
        &fiss_f.indices,
        &fiss_f.values,
        phi,
        &mut f_phi,
    )?;
    let denom = dot(phi_star, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "compute_keff_sensitivities_gpt zero or non-finite <phi*, F phi>".to_owned(),
        ));
    }

    // Verified implicit VJP yields `-phi_star[r] * phi[c]` for every nonzero of `M` and `F`,
    // matching the exact discrete adjoint sensitivity without re-solving per parameter.
    let vjp_m = implicit_linear_solve_adjoint_vjp_f64(
        n,
        n,
        &loss_m.indptr,
        &loss_m.indices,
        phi,
        phi_star,
    )?;
    let vjp_f = implicit_linear_solve_adjoint_vjp_f64(
        n,
        n,
        &fiss_f.indptr,
        &fiss_f.indices,
        phi,
        phi_star,
    )?;

    let inv_k = 1.0 / keff;
    let inv_denom = 1.0 / denom;
    let mut sens = Vec::with_capacity(perts.len());
    for p in perts {
        if p.dm_values.len() != loss_m.values.len()
            || p.df_values.len() != fiss_f.values.len()
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "perturbation '{}' derivative length mismatch",
                p.name
            )));
        }
        // vjp_m = -phi*[r]*phi[c], so dot(vjp_m, dM) = -<phi*, dM phi>.
        let neg_dm_term = dot(&vjp_m, &p.dm_values);
        let neg_df_term = dot(&vjp_f, &p.df_values);
        let s_val = p.value * keff * (neg_dm_term - inv_k * neg_df_term) * inv_denom;
        sens.push(s_val);
    }
    Ok(sens)
}

/// Solves the singular generalized adjoint system `(M^T - (1/k) F^T) Gamma* = S*`
/// with fundamental-mode deflation `<Gamma*, F phi> = 0` and computes exact total
/// (direct + indirect) relative sensitivities of `R = <s1, phi> / <s2, phi>` via
/// verified sparse-adjoint CSR primitives (`atome_kernel::sparse_adjoint`).
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions mismatch, denominators vanish, or deflated
/// GMRES fails to converge.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit forward/adjoint eigenpair, response, and solver tolerances"
)]
pub fn solve_gpt_response_ratio_sensitivity(
    loss_m: &CsrMatrixF64,
    fiss_f: &CsrMatrixF64,
    keff: f64,
    phi: &[f64],
    phi_star: &[f64],
    response: &GptResponseRatio,
    perts: &[GptParameterPert],
    tol: f64,
    max_iters: usize,
) -> Result<GptResult, NeutronicsError> {
    let n = u32_to_usize(loss_m.n_rows);
    if loss_m.n_cols != loss_m.n_rows
        || fiss_f.n_rows != loss_m.n_rows
        || fiss_f.n_cols != loss_m.n_rows
    {
        return Err(NeutronicsError::InvalidInput(
            "solve_gpt_response_ratio_sensitivity requires square matching M and F"
                .to_owned(),
        ));
    }
    if phi.len() != n
        || phi_star.len() != n
        || response.num_weights.len() != n
        || response.den_weights.len() != n
    {
        return Err(NeutronicsError::InvalidInput(
            "solve_gpt_response_ratio_sensitivity vector length mismatch".to_owned(),
        ));
    }
    if !keff.is_finite() || keff <= 0.0 || !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "solve_gpt_response_ratio_sensitivity invalid keff or tol".to_owned(),
        ));
    }

    // Precompute CSR transposes once so every GMRES iteration performs gather SpMV
    // (`csr_spmv_f64`) with sequential row writes instead of indirect scatter-add.
    let mt = transpose_csr_c58(loss_m)?;
    let ft = transpose_csr_c58(fiss_f)?;

    let r_num = dot(&response.num_weights, phi);
    let r_den = dot(&response.den_weights, phi);
    if !r_num.is_finite()
        || !r_den.is_finite()
        || r_num.abs() <= 1.0e-30
        || r_den.abs() <= 1.0e-30
    {
        return Err(NeutronicsError::InvalidInput(
            "GPT response ratio numerator or denominator is zero/non-finite".to_owned(),
        ));
    }
    let response_value = r_num / r_den;

    // Generalized adjoint source S* = s1 / <s1, phi> - s2 / <s2, phi> satisfies <S*, phi> = 0.
    let mut s_star = vec![0.0_f64; n];
    for i in 0..n {
        s_star[i] = response.num_weights[i] / r_num - response.den_weights[i] / r_den;
    }

    let mut f_phi = vec![0.0_f64; n];
    csr_spmv_f64(
        n,
        n,
        &fiss_f.indptr,
        &fiss_f.indices,
        &fiss_f.values,
        phi,
        &mut f_phi,
    )?;
    let denom = dot(phi_star, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "GPT zero or non-finite <phi*, F phi>".to_owned(),
        ));
    }

    let (gamma_star, residual, iters) = solve_singular_adjoint_gmres(
        &mt, &ft, keff, &f_phi, phi_star, denom, &s_star, tol, max_iters,
    )?;

    let orth_denom = (norm2(&gamma_star) * norm2(&f_phi)).max(1.0e-30);
    let orthogonality_err = dot(&gamma_star, &f_phi).abs() / orth_denom;

    // Indirect VJP via verified sparse-adjoint primitive: `vjp[k] = -gamma_star[r_k] * phi[c_k]`.
    let vjp_m = implicit_linear_solve_adjoint_vjp_f64(
        n,
        n,
        &loss_m.indptr,
        &loss_m.indices,
        phi,
        &gamma_star,
    )?;
    let vjp_f = implicit_linear_solve_adjoint_vjp_f64(
        n,
        n,
        &fiss_f.indptr,
        &fiss_f.indices,
        phi,
        &gamma_star,
    )?;

    let inv_k = 1.0 / keff;
    let mut direct_sens = Vec::with_capacity(perts.len());
    let mut indirect_sens = Vec::with_capacity(perts.len());
    let mut total_sens = Vec::with_capacity(perts.len());
    for p in perts {
        if p.dm_values.len() != loss_m.values.len()
            || p.df_values.len() != fiss_f.values.len()
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "GPT perturbation '{}' derivative length mismatch",
                p.name
            )));
        }
        let d_num = p.ds1.as_ref().map_or(0.0, |v| dot(v, phi) / r_num);
        let d_den = p.ds2.as_ref().map_or(0.0, |v| dot(v, phi) / r_den);
        let s_dir = p.value * (d_num - d_den);
        let s_ind =
            p.value * (dot(&vjp_m, &p.dm_values) - inv_k * dot(&vjp_f, &p.df_values));
        direct_sens.push(s_dir);
        indirect_sens.push(s_ind);
        total_sens.push(s_dir + s_ind);
    }

    Ok(GptResult {
        response_value,
        gamma_star,
        orthogonality_err,
        residual,
        iters,
        total_sensitivities: total_sens,
        direct_sensitivities: direct_sens,
        indirect_sensitivities: indirect_sens,
    })
}

/// Applies `(M^T - (1/k) F^T) v + ((F phi) <v, F phi>) / <phi*, F phi>` using precomputed,
/// pre-validated CSR transposes (`mt`, `ft`) and caller-supplied scratch buffers (zero heap
/// allocations and zero redundant per-iteration CSR re-validation).
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "reuses precomputed transpose CSR matrices and scratch vectors inside GMRES"
)]
fn apply_deflated_adjoint(
    mt: &CsrMatrixF64,
    ft: &CsrMatrixF64,
    inv_k: f64,
    f_phi: &[f64],
    inv_denom: f64,
    v: &[f64],
    out: &mut [f64],
) {
    let n = v.len();
    let scale_f = dot(v, f_phi) * inv_denom;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        let ms = u32_to_usize(mt.indptr[i]);
        let me = u32_to_usize(mt.indptr[i + 1]);
        let mut acc_m = 0.0_f64;
        for (&col, &val) in mt.indices[ms..me].iter().zip(&mt.values[ms..me]) {
            acc_m += val * v[u32_to_usize(col)];
        }
        let fs = u32_to_usize(ft.indptr[i]);
        let fe = u32_to_usize(ft.indptr[i + 1]);
        let mut acc_f = 0.0_f64;
        for (&col, &val) in ft.indices[fs..fe].iter().zip(&ft.values[fs..fe]) {
            acc_f += val * v[u32_to_usize(col)];
        }
        *dst = acc_m - inv_k * acc_f + scale_f * f_phi[i];
    }
}

/// Projects `v` to satisfy `<v, F phi> = 0` by subtracting a multiple of `phi*`.
#[inline]
fn project_orthogonal(v: &mut [f64], f_phi: &[f64], phi_star: &[f64], inv_denom: f64) {
    let coeff = dot(v, f_phi) * inv_denom;
    for (vi, &ps) in v.iter_mut().zip(phi_star) {
        *vi -= coeff * ps;
    }
}

/// Flat reusable Krylov storage allocated once per restarted deflated-GMRES solve.
///
/// Stores the Arnoldi basis `basis` contiguously as `(restart + 1)` vectors of length `n`
/// and the upper Hessenberg matrix `h` as row-major `(restart + 1) x restart`, eliminating
/// per-restart and per-inner-step heap allocations across every gather-only CSR transpose `SpMV`.
struct GmresWorkspace {
    /// Operator output `A * x` (`len == n`).
    ax: Vec<f64>,
    /// Residual vector `rhs - A * x` (`len == n`).
    r: Vec<f64>,
    /// Flat row-major Arnoldi basis vectors `[j * n .. (j + 1) * n]` (`len == (restart + 1) * n`).
    basis: Vec<f64>,
    /// Flat row-major upper Hessenberg matrix `[i * restart + j]` (`len == (restart + 1) * restart`).
    h: Vec<f64>,
    /// Givens rotation cosines (`len == restart`).
    cs: Vec<f64>,
    /// Givens rotation sines (`len == restart`).
    sn: Vec<f64>,
    /// Rotated residual RHS vector (`len == restart + 1`).
    g: Vec<f64>,
    /// Back-substituted Hessenberg coefficients (`len == restart`).
    y: Vec<f64>,
}

impl GmresWorkspace {
    fn new(n: usize, restart: usize) -> Self {
        Self {
            ax: vec![0.0_f64; n],
            r: vec![0.0_f64; n],
            basis: vec![0.0_f64; (restart + 1) * n],
            h: vec![0.0_f64; (restart + 1) * restart],
            cs: vec![0.0_f64; restart],
            sn: vec![0.0_f64; restart],
            g: vec![0.0_f64; restart + 1],
            y: vec![0.0_f64; restart],
        }
    }

    /// Applies prior Givens rotations to column `j` and annihilates entry `(j + 1, j)`.
    fn apply_givens(&mut self, j: usize, restart: usize) {
        for i in 0..j {
            let h_ij = self.h[i * restart + j];
            let h_i1j = self.h[(i + 1) * restart + j];
            self.h[i * restart + j] = self.cs[i] * h_ij + self.sn[i] * h_i1j;
            self.h[(i + 1) * restart + j] = -self.sn[i] * h_ij + self.cs[i] * h_i1j;
        }
        let h_jj = self.h[j * restart + j];
        let h_j1j = self.h[(j + 1) * restart + j];
        let r_len = h_jj.hypot(h_j1j);
        if r_len > 1.0e-30 {
            self.cs[j] = h_jj / r_len;
            self.sn[j] = h_j1j / r_len;
            self.h[j * restart + j] = r_len;
            self.h[(j + 1) * restart + j] = 0.0;
            let g_tmp = self.cs[j] * self.g[j] + self.sn[j] * self.g[j + 1];
            self.g[j + 1] = -self.sn[j] * self.g[j] + self.cs[j] * self.g[j + 1];
            self.g[j] = g_tmp;
        }
    }

    /// Solves the upper-triangular Hessenberg system and updates `x` in place.
    fn update_solution(&mut self, x: &mut [f64], k_done: usize, restart: usize) {
        let n = x.len();
        for i in (0..k_done).rev() {
            let mut sum = self.g[i];
            for col in i + 1..k_done {
                sum -= self.h[i * restart + col] * self.y[col];
            }
            let diag = self.h[i * restart + i];
            self.y[i] = if diag.abs() > 1.0e-30 {
                sum / diag
            } else {
                0.0
            };
        }
        for (j, &yj) in self.y[..k_done].iter().enumerate() {
            let bj = &self.basis[j * n..(j + 1) * n];
            for (xi, &bk) in x.iter_mut().zip(bj) {
                *xi += yj * bk;
            }
        }
    }
}

/// Solves `(M^T - (1/k) F^T + rank1) Gamma* = S*` via restarted GMRES using flat reused
/// Krylov storage (zero allocations per restart or inner step).
///
/// The rank-1 term `(F phi) (F phi)^T / <phi*, F phi>` removes the fundamental-mode null
/// space while leaving `<Gamma*, F phi> = 0` invariant: testing the equation against `phi`
/// gives `<phi, F phi> * <Gamma*, F phi> / <phi*, F phi> = <S*, phi> = 0`, which forces
/// `<Gamma*, F phi> = 0` identically whenever `<phi, F phi> != 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "restarted GMRES solver with explicit deflation vectors"
)]
fn solve_singular_adjoint_gmres(
    mt: &CsrMatrixF64,
    ft: &CsrMatrixF64,
    keff: f64,
    f_phi: &[f64],
    phi_star: &[f64],
    denom: f64,
    rhs: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, f64, usize), NeutronicsError> {
    let n = rhs.len();
    let (inv_k, inv_denom, b_norm) = (1.0 / keff, 1.0 / denom, norm2(rhs));
    if b_norm <= 1.0e-30 {
        return Ok((vec![0.0_f64; n], 0.0, 0));
    }
    let restart = n.clamp(1, 40);
    let mut x = vec![0.0_f64; n];
    let mut ws = GmresWorkspace::new(n, restart);
    let mut total_iters = 0_usize;
    let mut rel_res = f64::INFINITY;

    mt.validate("gpt_mt")?;
    ft.validate("gpt_ft")?;

    while total_iters < max_iters {
        apply_deflated_adjoint(mt, ft, inv_k, f_phi, inv_denom, &x, &mut ws.ax);
        for i in 0..n {
            ws.r[i] = rhs[i] - ws.ax[i];
        }
        let beta = norm2(&ws.r);
        rel_res = beta / b_norm;
        if rel_res <= tol {
            break;
        }

        let m = restart.min(max_iters - total_iters);
        let inv_beta = 1.0 / beta;
        for (dst, &rv) in ws.basis[..n].iter_mut().zip(&ws.r) {
            *dst = rv * inv_beta;
        }
        ws.h.fill(0.0);
        ws.g[..=m].fill(0.0);
        ws.g[0] = beta;
        let mut k_done = 0_usize;

        for j in 0..m {
            let (prev_basis, rest_basis) = ws.basis.split_at_mut((j + 1) * n);
            let bj = &prev_basis[j * n..(j + 1) * n];
            let w = &mut rest_basis[..n];
            apply_deflated_adjoint(mt, ft, inv_k, f_phi, inv_denom, bj, w);
            for i in 0..=j {
                let bi = &prev_basis[i * n..(i + 1) * n];
                let hij = dot(w, bi);
                ws.h[i * restart + j] = hij;
                for (wk, &bk) in w.iter_mut().zip(bi) {
                    *wk -= hij * bk;
                }
            }
            let h_next = norm2(w);
            ws.h[(j + 1) * restart + j] = h_next;
            if h_next > 1.0e-15 {
                let inv_h = 1.0 / h_next;
                for wk in w.iter_mut() {
                    *wk *= inv_h;
                }
            } else {
                w.fill(0.0);
            }

            ws.apply_givens(j, restart);
            k_done = j + 1;
            total_iters += 1;
            rel_res = ws.g[j + 1].abs() / b_norm;
            if rel_res <= tol || h_next <= 1.0e-15 {
                break;
            }
        }

        ws.update_solution(&mut x, k_done, restart);
        project_orthogonal(&mut x, f_phi, phi_star, inv_denom);
        if rel_res <= tol {
            break;
        }
    }

    if rel_res > tol || !x.iter().all(|v| v.is_finite()) {
        return Err(NeutronicsError::NonConverged(format!(
            "GPT deflated GMRES did not converge (rel_res={rel_res:.3e}, iters={total_iters})"
        )));
    }
    Ok((x, rel_res, total_iters))
}

/// Evaluates the sandwich uncertainty propagation covariance `C_r = S * C_x * S^T`.
///
/// - `sens`: row-major `n_resp x n_params` relative sensitivity matrix `S`.
/// - `c_x`: row-major `n_params x n_params` relative parameter covariance matrix `C_x`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on dimension mismatch or non-finite input.
pub fn sandwich_variance(
    n_resp: usize,
    n_params: usize,
    sens: &[f64],
    c_x: &[f64],
) -> Result<Vec<f64>, NeutronicsError> {
    if sens.len() != n_resp * n_params || c_x.len() != n_params * n_params {
        return Err(NeutronicsError::InvalidInput(
            "sandwich_variance matrix dimension mismatch".to_owned(),
        ));
    }
    if sens.iter().chain(c_x).any(|v| !v.is_finite()) {
        return Err(NeutronicsError::InvalidInput(
            "sandwich_variance encountered non-finite input".to_owned(),
        ));
    }
    let sc = matmul(n_resp, n_params, n_params, sens, c_x);
    Ok(matmul_nt(n_resp, n_params, n_resp, &sc, sens))
}

/// Performs Generalized Linear Least Squares (`GLLS`) nuclear-data assimilation:
/// computes posterior shift `dx_post`, posterior covariance `C_post`, residuals, and `chi^2`.
///
/// # Errors
/// Returns [`NeutronicsError`] on dimension mismatch, non-finite inputs, or singular covariance.
pub fn run_glls_assimilation(
    n_resp: usize,
    n_params: usize,
    sens: &[f64],
    c_x: &[f64],
    c_e: &[f64],
    residual_d: &[f64],
    cfg: GllsConfig,
) -> Result<GllsResult, NeutronicsError> {
    if n_resp == 0 || n_params == 0 {
        return Err(NeutronicsError::InvalidInput(
            "run_glls_assimilation requires n_resp >= 1 and n_params >= 1".to_owned(),
        ));
    }
    if sens.len() != n_resp * n_params
        || c_x.len() != n_params * n_params
        || c_e.len() != n_resp * n_resp
        || residual_d.len() != n_resp
    {
        return Err(NeutronicsError::InvalidInput(
            "run_glls_assimilation dimension mismatch".to_owned(),
        ));
    }
    if sens
        .iter()
        .chain(c_x)
        .chain(c_e)
        .chain(residual_d)
        .any(|v| !v.is_finite())
    {
        return Err(NeutronicsError::InvalidInput(
            "run_glls_assimilation encountered non-finite input".to_owned(),
        ));
    }

    // Compute S * C_x once and reuse for both innovation V and posterior C_post.
    let s_cx = matmul(n_resp, n_params, n_params, sens, c_x);
    let mut v_mat = matmul_nt(n_resp, n_params, n_resp, &s_cx, sens);
    for (v, &e) in v_mat.iter_mut().zip(c_e) {
        *v += e;
    }
    for i in 0..n_resp {
        v_mat[i * n_resp + i] += cfg.diagonal_jitter;
    }

    // Factorize V, C_e, and C_x directly (SPD Cholesky fast path with LU fallback) instead of
    // forming three dense Gauss-Jordan matrix inverses.
    let v_fac = DenseFactor::factorize(n_resp, &v_mat)?;
    let ce_fac = DenseFactor::factorize(n_resp, c_e)?;
    let cx_fac = DenseFactor::factorize(n_params, c_x)?;

    // When C_x is symmetric, (C_x * S^T)[k, j] == (S * C_x)[j, k], avoiding an O(p^2 m) matmul.
    // Solve `V^T * G^T = (C_x * S^T)^T` column-by-column into row-major `gain` (`p x m`).
    let cx_sym = is_matrix_symmetric(n_params, c_x);
    let cx_st_opt = if cx_sym {
        None
    } else {
        Some(matmul_nt(n_params, n_params, n_resp, c_x, sens))
    };
    let mut gain = vec![0.0_f64; n_params * n_resp];
    let mut rhs_col = vec![0.0_f64; n_resp];
    for i in 0..n_params {
        match cx_st_opt.as_deref() {
            None => {
                for j in 0..n_resp {
                    rhs_col[j] = s_cx[j * n_params + i];
                }
            }
            Some(cx_st) => {
                rhs_col.copy_from_slice(&cx_st[i * n_resp..(i + 1) * n_resp]);
            }
        }
        v_fac.solve_transpose_into(&rhs_col, &mut gain[i * n_resp..(i + 1) * n_resp]);
    }

    let mut dx_post = vec![0.0_f64; n_params];
    matvec_into(n_params, n_resp, &gain, residual_d, &mut dx_post);

    // Posterior covariance C_post = C_x - K * (S * C_x).
    let mut c_post = matmul(n_params, n_resp, n_params, &gain, &s_cx);
    for (dst, &prior) in c_post.iter_mut().zip(c_x) {
        *dst = prior - *dst;
    }

    // Posterior residual d_post = d - S * dx_post.
    let mut residual_post = vec![0.0_f64; n_resp];
    matvec_into(n_resp, n_params, sens, &dx_post, &mut residual_post);
    for (dst, &d) in residual_post.iter_mut().zip(residual_d) {
        *dst = d - *dst;
    }

    let mut tmp_r = vec![0.0_f64; n_resp];
    v_fac.solve_into(residual_d, &mut tmp_r);
    let chi2_prior = dot(residual_d, &tmp_r);
    ce_fac.solve_into(residual_d, &mut tmp_r);
    let chi2_exp_prior = dot(residual_d, &tmp_r);
    ce_fac.solve_into(&residual_post, &mut tmp_r);
    let chi2_exp_post = dot(&residual_post, &tmp_r);

    let mut tmp_p = vec![0.0_f64; n_params];
    cx_fac.solve_into(&dx_post, &mut tmp_p);
    let chi2_param_post = dot(&dx_post, &tmp_p);

    let mut ratio_sum = 0.0_f64;
    let mut ratio_cnt = 0_usize;
    for i in 0..n_params {
        let diag_prior = c_x[i * n_params + i];
        if diag_prior > 0.0 {
            ratio_sum += c_post[i * n_params + i] / diag_prior;
            ratio_cnt += 1;
        }
    }
    let mean_variance_ratio = if ratio_cnt > 0 {
        ratio_sum / usize_to_f64_gpt(ratio_cnt)
    } else {
        1.0
    };

    Ok(GllsResult {
        dx_post,
        c_post,
        residual_post,
        chi2_prior,
        chi2_exp_post,
        chi2_exp_prior,
        chi2_param_post,
        mean_variance_ratio,
    })
}

/// Dense row-major matrix multiplication `C = A * B` (`m x k` times `k x n`).
fn matmul(m: usize, k: usize, n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut c[i * n..(i + 1) * n];
            for (cj, &bpj) in c_row.iter_mut().zip(b_row) {
                *cj += aip * bpj;
            }
        }
    }
    c
}

/// Dense row-major matrix multiplication `C = A * B^T` (`m x k` times `(n x k)^T`)
/// without allocating a transposed copy of `B`.
fn matmul_nt(m: usize, k: usize, n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            c[i * n + j] = dot(a_row, &b[j * k..(j + 1) * k]);
        }
    }
    c
}

/// Dense row-major matrix-vector product `out = A * x` writing into a caller buffer.
#[inline]
fn matvec_into(m: usize, n: usize, a: &[f64], x: &[f64], out: &mut [f64]) {
    for (i, yi) in out[..m].iter_mut().enumerate() {
        *yi = dot(&a[i * n..(i + 1) * n], x);
    }
}

/// Checks exact symmetry of a row-major `n x n` matrix.
fn is_matrix_symmetric(n: usize, mat: &[f64]) -> bool {
    for i in 0..n {
        for j in (i + 1)..n {
            if (mat[i * n + j] - mat[j * n + i]).abs()
                > 1.0e-15 * mat[i * n + j].abs().max(1.0)
            {
                return false;
            }
        }
    }
    true
}

/// Dense `n x n` direct linear-system factorization using SPD Cholesky (`L L^T`, ~6x fewer flops
/// than Gauss-Jordan inversion) with automatic partial-pivoting LU fallback for general matrices.
enum DenseFactor {
    /// Lower-triangular Cholesky factor `L` (`n x n`, row-major).
    Cholesky { n: usize, l: Vec<f64> },
    /// Partial-pivoting LU factorization `P A = L U` packed in `lu` (`n x n`, row-major).
    Lu {
        n: usize,
        lu: Vec<f64>,
        piv: Vec<usize>,
    },
}

impl DenseFactor {
    fn factorize(n: usize, mat: &[f64]) -> Result<Self, NeutronicsError> {
        if is_matrix_symmetric(n, mat)
            && let Some(l) = try_cholesky(n, mat)
        {
            return Ok(Self::Cholesky { n, l });
        }
        let mut lu = mat.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut piv_row = col;
            let mut piv_abs = lu[col * n + col].abs();
            for r in (col + 1)..n {
                let cand = lu[r * n + col].abs();
                if cand > piv_abs {
                    piv_abs = cand;
                    piv_row = r;
                }
            }
            if !piv_abs.is_finite() || piv_abs <= 1.0e-30 {
                return Err(NeutronicsError::InvalidInput(
                    "GLLS factorization encountered singular or ill-conditioned matrix"
                        .to_owned(),
                ));
            }
            if piv_row != col {
                piv.swap(col, piv_row);
                for k in 0..n {
                    lu.swap(col * n + k, piv_row * n + k);
                }
            }
            let inv_piv = 1.0 / lu[col * n + col];
            for r in (col + 1)..n {
                let factor = lu[r * n + col] * inv_piv;
                lu[r * n + col] = factor;
                let (col_slice, r_slice) = {
                    let (lo, hi) = lu.split_at_mut(r * n);
                    (&lo[col * n + col + 1..(col + 1) * n], &mut hi[col + 1..n])
                };
                for (rv, &cv) in r_slice.iter_mut().zip(col_slice) {
                    *rv -= factor * cv;
                }
            }
        }
        Ok(Self::Lu { n, lu, piv })
    }

    /// Solves `A * out = rhs` into caller buffer `out` (`len == n`).
    fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Cholesky { n, l } => {
                let n = *n;
                // Forward solve L y = rhs
                for i in 0..n {
                    let row = &l[i * n..i * n + i];
                    let sum: f64 = row.iter().zip(&out[..i]).map(|(&a, &b)| a * b).sum();
                    out[i] = (rhs[i] - sum) / l[i * n + i];
                }
                // Backward solve L^T x = y
                for i in (0..n).rev() {
                    let mut sum = out[i];
                    for r in (i + 1)..n {
                        sum -= l[r * n + i] * out[r];
                    }
                    out[i] = sum / l[i * n + i];
                }
            }
            Self::Lu { n, lu, piv } => {
                let n = *n;
                for i in 0..n {
                    let mut sum = rhs[piv[i]];
                    let row = &lu[i * n..i * n + i];
                    for (&lij, &yj) in row.iter().zip(&out[..i]) {
                        sum -= lij * yj;
                    }
                    out[i] = sum;
                }
                for i in (0..n).rev() {
                    let mut sum = out[i];
                    for c in (i + 1)..n {
                        sum -= lu[i * n + c] * out[c];
                    }
                    out[i] = sum / lu[i * n + i];
                }
            }
        }
    }

    /// Solves `A^T * out = rhs` into caller buffer `out` (`len == n`).
    fn solve_transpose_into(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Cholesky { .. } => self.solve_into(rhs, out),
            Self::Lu { n, lu, piv } => {
                let n = *n;
                // Solve U^T z = rhs
                let mut z = vec![0.0_f64; n];
                for i in 0..n {
                    let mut sum = rhs[i];
                    for r in 0..i {
                        sum -= lu[r * n + i] * z[r];
                    }
                    z[i] = sum / lu[i * n + i];
                }
                // Solve L^T w = z
                for i in (0..n).rev() {
                    let mut sum = z[i];
                    for r in (i + 1)..n {
                        sum -= lu[r * n + i] * z[r];
                    }
                    z[i] = sum;
                }
                // Apply P^T: out[piv[i]] = z[i]
                for i in 0..n {
                    out[piv[i]] = z[i];
                }
            }
        }
    }
}

/// Strict SPD Cholesky factorization `A = L L^T` returning lower-triangular `L`, or `None` if
/// any pivot is non-positive/ill-conditioned.
fn try_cholesky(n: usize, mat: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        let ri = i * n;
        for j in 0..=i {
            let rj = j * n;
            let mut sum = mat[ri + j];
            for k in 0..j {
                sum -= l[ri + k] * l[rj + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-30 {
                    return None;
                }
                l[ri + i] = sum.sqrt();
            } else {
                l[ri + j] = sum / l[rj + j];
            }
        }
    }
    Some(l)
}

/// Exact `usize` to `f64` conversion avoiding `as` casts.
#[inline]
fn usize_to_f64_gpt(n: usize) -> f64 {
    let hi = u32::try_from(n >> 32).unwrap_or(0);
    let lo = u32::try_from(n & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "GPT/GLLS tests enforce strict quantitative accuracy vs FD and Monte Carlo"
)]
mod tests {
    use super::*;

    /// Deterministic 2-group, 2-region (core + blanket) coupled CSR eigenproblem.
    fn build_two_region_system(
        sig_a_0: f64,
        nu_sf_1: f64,
        d_couple: f64,
    ) -> (CsrMatrixF64, CsrMatrixF64) {
        // Unknowns: [g0_r0, g1_r0, g0_r1, g1_r1].
        let loss_m = CsrMatrixF64 {
            n_rows: 4,
            n_cols: 4,
            indptr: vec![0, 2, 5, 7, 10],
            indices: vec![
                0, 2, // row 0
                0, 1, 3, // row 1
                0, 2, // row 2
                1, 2, 3, // row 3
            ],
            values: vec![
                0.22 + d_couple,
                -d_couple,
                -0.030,
                sig_a_0 + 0.08 + d_couple,
                -0.5 * d_couple,
                -d_couple,
                0.26 + d_couple,
                -0.5 * d_couple,
                -0.022,
                0.11 + d_couple,
            ],
        };
        let fiss_f = CsrMatrixF64 {
            n_rows: 4,
            n_cols: 4,
            indptr: vec![0, 2, 2, 4, 4],
            indices: vec![0, 1, 2, 3],
            values: vec![0.025, nu_sf_1, 0.015, 0.085],
        };
        (loss_m, fiss_f)
    }

    /// Solves the dominant eigenpair `(k_eff, phi)` of `M phi = (1/k) F phi` by power iteration.
    fn solve_fwd_eigenpair(
        loss_m: &CsrMatrixF64,
        fiss_f: &CsrMatrixF64,
    ) -> (f64, Vec<f64>) {
        let n = u32_to_usize(loss_m.n_rows);
        let mut m_dense = vec![0.0_f64; n * n];
        for r in 0..n {
            for k in u32_to_usize(loss_m.indptr[r])..u32_to_usize(loss_m.indptr[r + 1]) {
                m_dense[r * n + u32_to_usize(loss_m.indices[k])] = loss_m.values[k];
            }
        }
        let m_fac = DenseFactor::factorize(n, &m_dense).expect("factorize M");
        let mut phi = vec![1.0_f64; n];
        let mut f_phi = vec![0.0_f64; n];
        let mut next = vec![0.0_f64; n];
        let mut k = 1.0_f64;
        for _ in 0..400 {
            csr_spmv_f64(
                n,
                n,
                &fiss_f.indptr,
                &fiss_f.indices,
                &fiss_f.values,
                &phi,
                &mut f_phi,
            )
            .unwrap();
            m_fac.solve_into(&f_phi, &mut next);
            let nrm = norm2(&next);
            let k_new = nrm;
            for (p, &v) in phi.iter_mut().zip(&next) {
                *p = v / nrm;
            }
            if (k_new - k).abs() < 1.0e-14 {
                k = k_new;
                break;
            }
            k = k_new;
        }
        (k, phi)
    }

    /// Solves the dominant discrete adjoint eigenpair `(k*, phi*)` of `M^T phi* = (1/k) F^T phi*`.
    fn solve_adj_eigenpair(
        loss_m: &CsrMatrixF64,
        fiss_f: &CsrMatrixF64,
    ) -> (f64, Vec<f64>) {
        let mt = transpose_csr_c58(loss_m).expect("transpose M");
        let ft = transpose_csr_c58(fiss_f).expect("transpose F");
        solve_fwd_eigenpair(&mt, &ft)
    }

    #[test]
    fn gpt_keff_and_ratio_match_central_fd() {
        let sig_a_0 = 0.085;
        let nu_sf_1 = 0.195;
        let d_couple = 0.035;
        let (loss_m, fiss_f) = build_two_region_system(sig_a_0, nu_sf_1, d_couple);
        let (keff, phi) = solve_fwd_eigenpair(&loss_m, &fiss_f);
        let (k_adj, phi_star) = solve_adj_eigenpair(&loss_m, &fiss_f);
        assert!((keff - k_adj).abs() / keff < 1.0e-12);

        let mut dm_siga = vec![0.0_f64; loss_m.values.len()];
        dm_siga[3] = 1.0; // row 1, col 1: sig_a_0
        let mut df_nusf = vec![0.0_f64; fiss_f.values.len()];
        df_nusf[1] = 1.0; // row 0, col 1: nu_sf_1

        let perts = vec![
            GptParameterPert {
                name: "sig_a_0".to_owned(),
                value: sig_a_0,
                dm_values: dm_siga,
                df_values: vec![0.0; fiss_f.values.len()],
                ds1: None,
                ds2: None,
            },
            GptParameterPert {
                name: "nu_sf_1".to_owned(),
                value: nu_sf_1,
                dm_values: vec![0.0; loss_m.values.len()],
                df_values: df_nusf,
                ds1: None,
                ds2: None,
            },
        ];

        let s_keff = compute_keff_sensitivities_gpt(
            &loss_m, &fiss_f, keff, &phi, &phi_star, &perts,
        )
        .expect("keff GPT sensitivities");

        let response = GptResponseRatio {
            num_weights: vec![0.0, 1.0, 0.0, 0.0], // thermal flux in core
            den_weights: vec![0.0, 0.0, 0.0, 1.0], // thermal flux in blanket
        };
        let gpt = solve_gpt_response_ratio_sensitivity(
            &loss_m, &fiss_f, keff, &phi, &phi_star, &response, &perts, 1.0e-12, 200,
        )
        .expect("GPT ratio solve");
        assert!(
            gpt.orthogonality_err < 1.0e-11,
            "Gamma* not orthogonal to F*phi: {:.3e}",
            gpt.orthogonality_err
        );

        let eps = 1.0e-5;
        let eval_obs = |sa: f64, nsf: f64| -> (f64, f64) {
            let (m, f) = build_two_region_system(sa, nsf, d_couple);
            let (k, p) = solve_fwd_eigenpair(&m, &f);
            let r = dot(&response.num_weights, &p) / dot(&response.den_weights, &p);
            (k, r)
        };

        let (kp0, rp0) = eval_obs(sig_a_0 * (1.0 + eps), nu_sf_1);
        let (km0, rm0) = eval_obs(sig_a_0 * (1.0 - eps), nu_sf_1);
        let fd_k_0 = ((kp0 - km0) / (2.0 * eps)) / keff;
        let fd_r_0 = ((rp0 - rm0) / (2.0 * eps)) / gpt.response_value;

        let (kp1, rp1) = eval_obs(sig_a_0, nu_sf_1 * (1.0 + eps));
        let (km1, rm1) = eval_obs(sig_a_0, nu_sf_1 * (1.0 - eps));
        let fd_k_1 = ((kp1 - km1) / (2.0 * eps)) / keff;
        let fd_r_1 = ((rp1 - rm1) / (2.0 * eps)) / gpt.response_value;

        for (label, got, want) in [
            ("k_eff / sig_a_0", s_keff[0], fd_k_0),
            ("k_eff / nu_sf_1", s_keff[1], fd_k_1),
            ("ratio / sig_a_0", gpt.total_sensitivities[0], fd_r_0),
            ("ratio / nu_sf_1", gpt.total_sensitivities[1], fd_r_1),
        ] {
            let rel_err = (got - want).abs() / want.abs().max(1.0e-12);
            assert!(
                rel_err < 1.0e-4,
                "{label} GPT={got:.8e} vs FD={want:.8e} rel_err={rel_err:.3e}"
            );
        }
    }

    /// Deterministic `SplitMix64` PRNG for reproducible Monte Carlo UQ verification.
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_uniform(&mut self) -> f64 {
            let hi = self.next_u64() >> 11;
            let hi_u32 = u32::try_from(hi >> 21).unwrap_or(0);
            let lo_u32 = u32::try_from(hi & 0x1F_FFFF).unwrap_or(0);
            (f64::from(hi_u32) * 2_097_152.0 + f64::from(lo_u32))
                / 9_007_199_254_740_992.0
        }
        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_uniform().max(1.0e-15);
            let u2 = self.next_uniform();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn sandwich_uncertainty_matches_monte_carlo() {
        // 2 responses, 3 correlated parameters.
        let sens = vec![
            -0.45, 0.80, -0.15, // response 0
            0.25, -0.30, 0.55, // response 1
        ];
        // Prior covariance C_x = L * L^T (guaranteed SPD).
        let l_chol = vec![
            0.030, 0.000, 0.000, //
            -0.012, 0.025, 0.000, //
            0.008, 0.010, 0.020, //
        ];
        let mut l_t = vec![0.0_f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                l_t[c * 3 + r] = l_chol[r * 3 + c];
            }
        }
        let c_x = matmul(3, 3, 3, &l_chol, &l_t);
        let c_r = sandwich_variance(2, 3, &sens, &c_x).expect("sandwich");
        let std0_ana = c_r[0].sqrt();
        let std1_ana = c_r[3].sqrt();

        let n_samples = 200_000_usize;
        let mut rng = SplitMix64(0x2026_1225_ABCD_EF01);
        let mut sum0 = 0.0_f64;
        let mut sum1 = 0.0_f64;
        let mut sq0 = 0.0_f64;
        let mut sq1 = 0.0_f64;
        let mut dx = [0.0_f64; 3];
        let mut dr = [0.0_f64; 2];
        for _ in 0..n_samples {
            let z = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
            matvec_into(3, 3, &l_chol, &z, &mut dx);
            matvec_into(2, 3, &sens, &dx, &mut dr);
            sum0 += dr[0];
            sum1 += dr[1];
            sq0 += dr[0] * dr[0];
            sq1 += dr[1] * dr[1];
        }
        let inv_n = 1.0 / usize_to_f64_gpt(n_samples);
        let std0_mc = (sq0 * inv_n - (sum0 * inv_n).powi(2)).sqrt();
        let std1_mc = (sq1 * inv_n - (sum1 * inv_n).powi(2)).sqrt();

        let err0 = (std0_mc - std0_ana).abs() / std0_ana;
        let err1 = (std1_mc - std1_ana).abs() / std1_ana;
        assert!(
            err0 < 0.01,
            "resp0 MC={std0_mc:.6} vs ana={std0_ana:.6} err={err0:.4}"
        );
        assert!(
            err1 < 0.01,
            "resp1 MC={std1_mc:.6} vs ana={std1_ana:.6} err={err1:.4}"
        );
    }

    #[test]
    fn glls_reduces_posterior_variance_and_matches_true() {
        let sens = vec![
            0.80, -0.35, // exp 0
            0.15, 0.90, // exp 1
            -0.55, 0.45, // exp 2
        ];
        let c_x = vec![0.04_f64 * 0.04, 0.0, 0.0, 0.05_f64 * 0.05];
        let c_e = vec![
            0.004_f64 * 0.004,
            0.0,
            0.0, //
            0.0,
            0.004_f64 * 0.004,
            0.0, //
            0.0,
            0.0,
            0.004_f64 * 0.004, //
        ];
        let true_dx = vec![0.025, -0.018];
        let mut residual_d = vec![0.0_f64; 3];
        matvec_into(3, 2, &sens, &true_dx, &mut residual_d);

        let res = run_glls_assimilation(
            3,
            2,
            &sens,
            &c_x,
            &c_e,
            &residual_d,
            GllsConfig::default(),
        )
        .expect("GLLS assimilation");

        assert!(
            res.mean_variance_ratio < 0.1,
            "posterior variance ratio too high: {}",
            res.mean_variance_ratio
        );
        assert!(res.chi2_exp_post < 0.01 * res.chi2_exp_prior);
        for (i, (&got, &want)) in res.dx_post.iter().zip(&true_dx).enumerate() {
            assert!(
                (got - want).abs() < 2.0e-3,
                "param {i} posterior {got:.6} far from true {want:.6}"
            );
        }
        assert!(res.chi2_prior.is_finite() && res.chi2_param_post >= 0.0);
    }
}
