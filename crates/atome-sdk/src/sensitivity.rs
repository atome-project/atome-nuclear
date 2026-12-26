// SPDX-License-Identifier: MIT

//! Generalized Perturbation Theory (`GPT`), sandwich uncertainty propagation,
//! Generalized Linear Least Squares (`GLLS`) assimilation, and analytical-vs-BEPU
//! verification helpers.
//!
//! ## Workflow Pipeline
//!
//! 1. **Sensitivity coefficients ([`GptSensitivityDriver`]):** evaluates exact
//!    discrete-adjoint `k_eff` sensitivities and deflated-GMRES response-ratio
//!    sensitivities (`R = <s1, phi> / <s2, phi>`) via verified sparse-adjoint CSR
//!    operators (`atome_kernel::sparse_adjoint`).
//! 2. **Analytical uncertainty propagation:** propagates prior nuclear-data covariance
//!    `C_x` through the sandwich rule `C_r = S C_x S^T` ([`GptSensitivityDriver::propagate_uncertainty`]).
//! 3. **Data assimilation ([`run_glls`]):** assimilates integral experiment residuals `d`
//!    and experimental covariance `C_e` to compute posterior shifts `dx_post`, reduced
//!    covariance `C_post`, and prior/posterior `chi^2` diagnostics.
//! 4. **Monte Carlo cross-check ([`compare_analytical_vs_bepu`]):** verifies analytical
//!    standard deviations against non-parametric 95/95 Wilks [`BepuDriver`] ensembles.

use atome_data::CsrMatrixF64;
use atome_neutronics::gpt::{
    GllsConfig, GptParameterPert, GptResponseRatio, GptResult,
    compute_keff_sensitivities_gpt, run_glls_assimilation, sandwich_variance,
    solve_gpt_response_ratio_sensitivity,
};

use crate::bepu::{BepuDriver, WilksSummary};
use crate::error::{Result, SdkError};

// - structures section                                                               - //

/// High-level sensitivity and sandwich-uncertainty driver wrapping
/// [`atome_neutronics::gpt`].
///
/// When built with `features = ["cuda"]`, carries an explicit `use_cuda` dispatch hint
/// for downstream GPU-backed sensitivity workflows while executing the verified host
/// discrete-adjoint CSR operators (`atome_kernel::sparse_adjoint`) by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GptSensitivityDriver {
    /// Optional GPU dispatch preference (present when `features = ["cuda"]`).
    #[cfg(feature = "cuda")]
    pub use_cuda: bool,
}

impl GptSensitivityDriver {
    // constructors
    /// Creates a new host-backed [`GptSensitivityDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "cuda")]
            use_cuda: false,
        }
    }

    /// Creates a [`GptSensitivityDriver`] configured with a CUDA dispatch flag.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn with_cuda(use_cuda: bool) -> Self {
        Self { use_cuda }
    }

    // functions
    /// Returns whether CUDA dispatch is requested on this driver.
    #[inline]
    #[must_use]
    pub const fn uses_cuda(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.use_cuda
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Computes exact discrete-adjoint relative `k_eff` sensitivities for `perts`.
    ///
    /// # Errors
    /// Returns [`SdkError::Neutronics`] if operator dimensions mismatch, `keff <= 0`, or
    /// the adjoint denominator vanishes.
    pub fn keff_sensitivities(
        &self,
        loss_m: &CsrMatrixF64,
        fiss_f: &CsrMatrixF64,
        keff: f64,
        phi: &[f64],
        phi_star: &[f64],
        perts: &[GptParameterPert],
    ) -> Result<Vec<f64>> {
        let _ = self;
        let sens =
            compute_keff_sensitivities_gpt(loss_m, fiss_f, keff, phi, phi_star, perts)?;
        Ok(sens)
    }

    /// Solves the singular generalized adjoint system `(M^T - (1/k) F^T) Gamma* = S*`
    /// and returns total (direct + indirect) relative sensitivities of `response`.
    ///
    /// # Errors
    /// Returns [`SdkError::Neutronics`] if inputs fail validation or deflated GMRES does
    /// not converge.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors atome_neutronics::gpt::solve_gpt_response_ratio_sensitivity directly"
    )]
    pub fn response_ratio_sensitivity(
        &self,
        loss_m: &CsrMatrixF64,
        fiss_f: &CsrMatrixF64,
        keff: f64,
        phi: &[f64],
        phi_star: &[f64],
        response: &GptResponseRatio,
        perts: &[GptParameterPert],
        tol: f64,
        max_iters: usize,
    ) -> Result<GptResult> {
        let _ = self;
        let res = solve_gpt_response_ratio_sensitivity(
            loss_m, fiss_f, keff, phi, phi_star, response, perts, tol, max_iters,
        )?;
        Ok(res)
    }

    /// Propagates relative parameter covariance `c_x` into response covariance
    /// `C_r = S C_x S^T` via the sandwich rule.
    ///
    /// # Examples
    ///
    /// ```
    /// use atome_sdk::GptSensitivityDriver;
    ///
    /// let driver = GptSensitivityDriver::new();
    /// let c_r = driver.propagate_uncertainty(1, 2, &[0.5, -0.5], &[4.0e-4, 0.0, 0.0, 4.0e-4])?;
    /// assert!((c_r[0] - 2.0e-4).abs() < 1.0e-15);
    /// # Ok::<(), atome_sdk::SdkError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`SdkError::Neutronics`] on dimension mismatch or non-finite input.
    pub fn propagate_uncertainty(
        &self,
        n_resp: usize,
        n_params: usize,
        sens: &[f64],
        c_x: &[f64],
    ) -> Result<Vec<f64>> {
        let _ = self;
        let c_r = sandwich_variance(n_resp, n_params, sens, c_x)?;
        Ok(c_r)
    }
}

/// Configuration for [`run_glls`] Generalized Linear Least Squares data assimilation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GllsAssimilationConfig {
    /// Non-negative diagonal jitter added to the innovation covariance `S C_x S^T + C_e`.
    pub diagonal_jitter: f64,
}

impl Default for GllsAssimilationConfig {
    // required functions
    fn default() -> Self {
        let base = GllsConfig::default();
        Self {
            diagonal_jitter: base.diagonal_jitter,
        }
    }
}

/// Result of a [`run_glls`] nuclear-data assimilation step.
#[derive(Clone, Debug, PartialEq)]
pub struct GllsAssimilationResult {
    /// Posterior relative parameter shift `(x_post - x_prior) / x_prior`.
    pub dx_post: Vec<f64>,
    /// Posterior parameter covariance `C_post` (row-major `p x p`).
    pub c_post: Vec<f64>,
    /// Posterior relative response residuals `d - S * dx_post`.
    pub residual_post: Vec<f64>,
    /// Prior total chi-squared `d^T (S C_x S^T + C_e)^{-1} d`.
    pub chi2_prior: f64,
    /// Prior experimental residual chi-squared `d^T C_e^{-1} d`.
    pub chi2_exp_prior: f64,
    /// Posterior experimental residual chi-squared `d_post^T C_e^{-1} d_post`.
    pub chi2_exp_post: f64,
    /// Posterior parameter penalty chi-squared `dx_post^T C_x^{-1} dx_post`.
    pub chi2_param_post: f64,
    /// Mean diagonal variance ratio `C_post[i,i] / C_x[i,i]`.
    pub mean_variance_ratio: f64,
}

/// Comparison between analytical sandwich uncertainty (`sqrt(S C_x S^T)`) and a Monte
/// Carlo [`BepuDriver`] ensemble.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticalVsBepuComparison {
    /// Number of Monte Carlo / BEPU replica samples evaluated.
    pub n_samples: usize,
    /// Analytical standard deviation `sqrt(analytical_variance)`.
    pub analytical_std: f64,
    /// Empirical sample standard deviation from [`BepuDriver::summarize_wilks_95_95`].
    pub bepu_std: f64,
    /// Relative disagreement `|bepu_std - analytical_std| / analytical_std`.
    pub rel_disagreement: f64,
    /// Relative tolerance requested (e.g. `0.01` for `1%`).
    pub tolerance: f64,
    /// `true` iff `rel_disagreement < tolerance`.
    pub within_tolerance: bool,
    /// Full 95/95 Wilks summary over `bepu_samples`.
    pub bepu_summary: WilksSummary,
}

// - functions section                                                                - //

/// Executes Generalized Linear Least Squares (`GLLS`) nuclear-data assimilation.
///
/// # Examples
///
/// ```
/// use atome_sdk::{GllsAssimilationConfig, run_glls};
///
/// let sens = vec![0.80, -0.35, 0.15, 0.90];
/// let c_x = vec![1.6e-3, 0.0, 0.0, 2.5e-3];
/// let c_e = vec![1.6e-5, 0.0, 0.0, 1.6e-5];
/// let residual_d = vec![0.02, -0.01];
/// let res = run_glls(2, 2, &sens, &c_x, &c_e, &residual_d, GllsAssimilationConfig::default())?;
/// assert!(res.mean_variance_ratio < 0.2);
/// # Ok::<(), atome_sdk::SdkError>(())
/// ```
///
/// # Errors
/// Returns [`SdkError::InvalidSpec`] if `cfg.diagonal_jitter` is negative/non-finite or
/// [`SdkError::Neutronics`] on dimension mismatch or singular covariance matrices.
pub fn run_glls(
    n_resp: usize,
    n_params: usize,
    sens: &[f64],
    c_x: &[f64],
    c_e: &[f64],
    residual_d: &[f64],
    cfg: GllsAssimilationConfig,
) -> Result<GllsAssimilationResult> {
    if !cfg.diagonal_jitter.is_finite() || cfg.diagonal_jitter < 0.0 {
        return Err(SdkError::InvalidSpec(format!(
            "GllsAssimilationConfig diagonal_jitter must be finite and >= 0 (got {})",
            cfg.diagonal_jitter
        )));
    }
    let raw = run_glls_assimilation(
        n_resp,
        n_params,
        sens,
        c_x,
        c_e,
        residual_d,
        GllsConfig {
            diagonal_jitter: cfg.diagonal_jitter,
        },
    )?;
    Ok(GllsAssimilationResult {
        dx_post: raw.dx_post,
        c_post: raw.c_post,
        residual_post: raw.residual_post,
        chi2_prior: raw.chi2_prior,
        chi2_exp_prior: raw.chi2_exp_prior,
        chi2_exp_post: raw.chi2_exp_post,
        chi2_param_post: raw.chi2_param_post,
        mean_variance_ratio: raw.mean_variance_ratio,
    })
}

/// Compares analytical sandwich variance `S C_x S^T` against a Monte Carlo
/// [`BepuDriver`] ensemble, reporting their relative standard-deviation disagreement.
///
/// # Examples
///
/// ```
/// use atome_sdk::{GptSensitivityDriver, compare_analytical_vs_bepu};
///
/// let driver = GptSensitivityDriver::new();
/// let sens = vec![0.5, -0.5];
/// let c_x = vec![4.0e-4, 0.0, 0.0, 4.0e-4];
/// let c_r = driver.propagate_uncertainty(1, 2, &sens, &c_x)?;
/// // Two-point symmetric ensemble matching variance c_r[0] = 2e-4 (N >= 93 for Wilks).
/// let n = 100_usize;
/// let sigma = c_r[0].sqrt();
/// let amp = sigma * (((n - 1) as f64) / (n as f64)).sqrt();
/// let samples: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { amp } else { -amp }).collect();
/// let cmp = compare_analytical_vs_bepu(c_r[0], &samples, 0.01)?;
/// assert!(cmp.within_tolerance);
/// # Ok::<(), atome_sdk::SdkError>(())
/// ```
///
/// # Errors
/// Returns [`SdkError::InvalidSpec`] if `analytical_variance` is not strictly positive and
/// finite, `rel_tol` is not strictly positive and finite, or `bepu_samples` fails
/// [`BepuDriver::summarize_wilks_95_95`] validation.
pub fn compare_analytical_vs_bepu(
    analytical_variance: f64,
    bepu_samples: &[f64],
    rel_tol: f64,
) -> Result<AnalyticalVsBepuComparison> {
    if !analytical_variance.is_finite() || analytical_variance <= 0.0 {
        return Err(SdkError::InvalidSpec(format!(
            "analytical_variance must be finite and > 0 (got {analytical_variance})"
        )));
    }
    if !rel_tol.is_finite() || rel_tol <= 0.0 {
        return Err(SdkError::InvalidSpec(format!(
            "rel_tol must be finite and > 0 (got {rel_tol})"
        )));
    }
    let bepu_summary = BepuDriver::summarize_wilks_95_95(bepu_samples)?;
    let analytical_std = analytical_variance.sqrt();
    let bepu_std = bepu_summary.std_dev;
    let rel_disagreement = (bepu_std - analytical_std).abs() / analytical_std;
    let within_tolerance = rel_disagreement < rel_tol;
    Ok(AnalyticalVsBepuComparison {
        n_samples: bepu_summary.n_replicas,
        analytical_std,
        bepu_std,
        rel_disagreement,
        tolerance: rel_tol,
        within_tolerance,
        bepu_summary,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic `SplitMix64` PRNG for reproducible Monte Carlo BEPU verification.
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
    fn analytical_sandwich_agrees_with_bepu_within_one_percent() -> Result<()> {
        let driver = GptSensitivityDriver::new();
        assert!(!driver.uses_cuda());

        // Correlated 3-parameter covariance C_x = L * L^T.
        let sens = vec![-0.45, 0.80, -0.15];
        let l_chol = [
            [0.030, 0.000, 0.000],
            [-0.012, 0.025, 0.000],
            [0.008, 0.010, 0.020],
        ];
        let mut c_x = vec![0.0_f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                c_x[r * 3 + c] = (0..3).map(|k| l_chol[r][k] * l_chol[c][k]).sum();
            }
        }
        let c_r = driver.propagate_uncertainty(1, 3, &sens, &c_x)?;

        let n_samples = 150_000_usize;
        let mut rng = SplitMix64(0x51A7_E021_99C3_B7D1);
        let mut samples = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            let z = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
            let dx = [
                l_chol[0][0] * z[0],
                l_chol[1][0] * z[0] + l_chol[1][1] * z[1],
                l_chol[2][0] * z[0] + l_chol[2][1] * z[1] + l_chol[2][2] * z[2],
            ];
            samples.push(sens[0] * dx[0] + sens[1] * dx[1] + sens[2] * dx[2]);
        }

        let cmp = compare_analytical_vs_bepu(c_r[0], &samples, 0.01)?;
        assert!(
            cmp.within_tolerance,
            "analytical std={:.6} vs BEPU std={:.6} rel={:.4}",
            cmp.analytical_std, cmp.bepu_std, cmp.rel_disagreement
        );
        Ok(())
    }

    #[test]
    fn gpt_keff_sensitivity_and_glls_assimilation() -> Result<()> {
        let driver = GptSensitivityDriver::new();
        // Simple 1-group scalar eigenproblem: M = [0.25], F = [0.25], k = 1.0, phi = phi* = [1.0].
        let loss_m = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.25],
        };
        let fiss_f = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.25],
        };
        let perts = vec![
            GptParameterPert {
                name: "sig_a".to_string(),
                value: 0.25,
                dm_values: vec![1.0],
                df_values: vec![0.0],
                ds1: None,
                ds2: None,
            },
            GptParameterPert {
                name: "nu_sig_f".to_string(),
                value: 0.25,
                dm_values: vec![0.0],
                df_values: vec![1.0],
                ds1: None,
                ds2: None,
            },
        ];
        let s_k =
            driver.keff_sensitivities(&loss_m, &fiss_f, 1.0, &[1.0], &[1.0], &perts)?;
        assert!((s_k[0] + 1.0).abs() < 1.0e-12);
        assert!((s_k[1] - 1.0).abs() < 1.0e-12);

        let sens = vec![0.80, -0.35, 0.15, 0.90, -0.55, 0.45];
        let c_x = vec![1.6e-3, 0.0, 0.0, 2.5e-3];
        let c_e = vec![1.6e-5, 0.0, 0.0, 0.0, 1.6e-5, 0.0, 0.0, 0.0, 1.6e-5];
        let true_dx = [0.02, -0.015];
        let residual_d = vec![
            sens[0] * true_dx[0] + sens[1] * true_dx[1],
            sens[2] * true_dx[0] + sens[3] * true_dx[1],
            sens[4] * true_dx[0] + sens[5] * true_dx[1],
        ];
        let res = run_glls(
            3,
            2,
            &sens,
            &c_x,
            &c_e,
            &residual_d,
            GllsAssimilationConfig::default(),
        )?;
        assert!(res.mean_variance_ratio < 0.1);
        assert!((res.dx_post[0] - true_dx[0]).abs() < 2.0e-3);
        assert!((res.dx_post[1] - true_dx[1]).abs() < 2.0e-3);
        Ok(())
    }
}
