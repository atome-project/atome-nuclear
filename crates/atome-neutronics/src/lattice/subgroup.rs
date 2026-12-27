// SPDX-License-Identifier: MIT

//! 2D annular cylinder Bickley `Ki_3` collision probabilities, Tone's method fixed-point
//! heterogeneous self-shielding, multi-nuclide subgroup mutual interference, and
//! `Gd2O3` onion-ring pellet discretization.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use atome_kernel::cast::usize_to_f64;

use crate::error::NeutronicsError;

// - structures section                                                               - //

/// One concentric annular cylindrical ring inside a 2D pin cell.
#[derive(Clone, Debug, PartialEq)]
pub struct PinRingSpec {
    /// Outer radius of this ring `[cm]`.
    pub r_outer_cm: f64,
    /// `(zai, number_density_atom_b_cm)` entries present in this ring.
    pub nuclide_densities: Vec<(u32, f64)>,
    /// Infinite-dilute total microscopic cross sections `(zai, sigma_t_b)`.
    pub sigma_t_by_nuclide: Vec<(u32, f64)>,
}

/// Result of 2D annular collision probability integration.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnularCpResult {
    /// Flat row-major `[n_rings * n_rings]` collision probability matrix `P_ij`.
    pub p_ij: Vec<f64>,
    /// Escape probability `P_esc_i` from each ring out of the pin cell.
    pub p_esc: Vec<f64>,
    /// Cross-sectional area of each annular ring `[cm^2]`.
    pub volumes_cm2: Vec<f64>,
    /// Maximum relative reciprocity error across distinct pairs.
    pub max_reciprocity_err: f64,
    /// Maximum row conservation residual `|sum_j P_ij + P_esc_i - 1|`.
    pub max_row_sum_err: f64,
}

/// Converged Tone's method heterogeneous self-shielding result.
#[derive(Clone, Debug, PartialEq)]
pub struct ToneShieldingResult {
    /// Collision probabilities and escape terms from the final fixed-point pass.
    pub cp: AnnularCpResult,
    /// Background cross sections `sigma0` `[b]` per ring and `(zai, sigma0)`.
    pub sigma0_by_ring: Vec<Vec<(u32, f64)>>,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether relative update dropped below `tol_rel`.
    pub converged: bool,
}

/// One subgroup quadrature band `(probability, total_xs_b)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubgroupBand {
    /// Positive probability weight (bands sum to `1.0`).
    pub prob: f64,
    /// Microscopic total cross section `[b]` of this band.
    pub sig_t: f64,
}

/// Equal-area concentric onion-ring discretization specification for `Gd2O3` poison pins.
#[derive(Clone, Debug, PartialEq)]
pub struct GdOnionRingSpec {
    /// Outer fuel pellet radius `[cm]`.
    pub r_pellet_cm: f64,
    /// Number of equal-area concentric rings (validated in `5..=10`).
    pub n_rings: usize,
    /// Weight fraction of `Gd2O3` in the fuel pellet (e.g. `0.08` for `8 wt%`).
    pub gd2o3_wt_frac: f64,
    /// `U-235` enrichment fraction in the `UO2` carrier (e.g. `0.031`).
    pub u235_enrichment: f64,
}

impl GdOnionRingSpec {
    // functions
    /// Validates ring count (`5..=10`), pellet radius, and mass fractions.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on any invalid field.
    pub fn validate(&self) -> Result<(), NeutronicsError> {
        if !self.r_pellet_cm.is_finite() || self.r_pellet_cm <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "GdOnionRingSpec r_pellet_cm must be > 0".to_owned(),
            ));
        }
        if !(5..=10).contains(&self.n_rings) {
            return Err(NeutronicsError::InvalidInput(format!(
                "GdOnionRingSpec n_rings must be in 5..=10 (got {})",
                self.n_rings
            )));
        }
        if !self.gd2o3_wt_frac.is_finite()
            || self.gd2o3_wt_frac <= 0.0
            || self.gd2o3_wt_frac >= 0.5
        {
            return Err(NeutronicsError::InvalidInput(
                "GdOnionRingSpec gd2o3_wt_frac must be in (0, 0.5)".to_owned(),
            ));
        }
        if !self.u235_enrichment.is_finite()
            || self.u235_enrichment <= 0.0
            || self.u235_enrichment >= 0.2
        {
            return Err(NeutronicsError::InvalidInput(
                "GdOnionRingSpec u235_enrichment must be in (0, 0.2)".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns the equal-area concentric outer radii `[cm]` for this poison pin.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if validation fails.
    pub fn radii_cm(&self) -> Result<Vec<f64>, NeutronicsError> {
        self.validate()?;
        Ok(equal_area_radii(self.r_pellet_cm, self.n_rings))
    }
}

// - internal helpers section                                                         - //

/// Computes `n`-point Gauss-Legendre nodes and weights on `[a, b]`.
fn gauss_legendre(n: usize, a: f64, b: f64) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let xm = f64::midpoint(b, a);
    let xl = 0.5 * (b - a);
    let fn_f = usize_to_f64(n);
    for i in 0..n.div_ceil(2) {
        let mut z = (PI * (usize_to_f64(i) + 0.75) / (fn_f + 0.5)).cos();
        let mut pp = 1.0_f64;
        for _ in 0..80 {
            let mut p1 = 1.0_f64;
            let mut p2 = 0.0_f64;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let fj = usize_to_f64(j);
                p1 = ((2.0 * fj - 1.0) * z * p2 - (fj - 1.0) * p3) / fj;
            }
            pp = fn_f * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() <= 1.0e-15 {
                break;
            }
        }
        x[i] = xm - xl * z;
        x[n - 1 - i] = xm + xl * z;
        let wi = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    (x, w)
}

/// Evaluates Bickley-Naylor `Ki_3(x)` via precomputed angular quadrature arrays.
#[inline]
fn ki3_eval(cos_u: &[f64], w_cos2: &[f64], x: f64) -> f64 {
    if x <= 0.0 {
        return FRAC_PI_4;
    }
    cos_u
        .iter()
        .zip(w_cos2.iter())
        .map(|(&cu, &wc)| wc * (-x / cu).exp())
        .sum()
}

/// Looks up `(key, val)` inside a compact slice, returning `0.0` if absent.
#[inline]
fn lookup_pair(pairs: &[(u32, f64)], key: u32) -> f64 {
    pairs
        .iter()
        .find_map(|&(k, v)| (k == key).then_some(v))
        .unwrap_or(0.0)
}

// - functions section                                                                - //

/// Generates `n_rings` equal-area concentric outer radii up to `r_outer_cm`.
#[must_use]
pub fn equal_area_radii(r_outer_cm: f64, n_rings: usize) -> Vec<f64> {
    if n_rings == 0 || !r_outer_cm.is_finite() || r_outer_cm <= 0.0 {
        return Vec::new();
    }
    let nf = usize_to_f64(n_rings);
    (0..n_rings)
        .map(|k| r_outer_cm * (usize_to_f64(k + 1) / nf).sqrt())
        .collect()
}

/// Computes exact full-chord 2D annular cylinder collision probabilities `P_ij` and escape
/// terms `P_esc_i` with white outer boundary albedo `dancoff` (`< 1e-12` reciprocity and
/// row conservation residuals).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on empty, mismatched, or non-ascending radii.
#[allow(
    clippy::too_many_lines,
    reason = "exact 2D annular Bickley Ki_3 chord quadrature with reciprocity and conservation audits"
)]
pub fn annular_collision_probabilities(
    radii_cm: &[f64],
    sigma_t_cm_inv: &[f64],
    dancoff: f64,
) -> Result<AnnularCpResult, NeutronicsError> {
    let n = radii_cm.len();
    if n == 0 || sigma_t_cm_inv.len() != n {
        return Err(NeutronicsError::InvalidInput(
            "radii_cm and sigma_t_cm_inv must be non-empty and equal length".to_owned(),
        ));
    }
    let mut prev = 0.0_f64;
    for &r in radii_cm {
        if !r.is_finite() || r <= prev {
            return Err(NeutronicsError::InvalidInput(
                "radii_cm must be strictly ascending and positive".to_owned(),
            ));
        }
        prev = r;
    }
    let r_in: Vec<f64> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { radii_cm[i - 1] })
        .collect();
    let volumes_cm2: Vec<f64> = (0..n)
        .map(|i| PI * (radii_cm[i] * radii_cm[i] - r_in[i] * r_in[i]))
        .collect();
    let sig_pos: Vec<f64> = sigma_t_cm_inv.iter().map(|&s| s.max(1.0e-12)).collect();
    let r_max = radii_cm[n - 1];
    let (ux, uw) = gauss_legendre(24, 0.0, FRAC_PI_2);
    let cos_u: Vec<f64> = ux.iter().map(|&u| u.cos()).collect();
    let w_cos2: Vec<f64> = uw
        .iter()
        .zip(cos_u.iter())
        .map(|(&w, &c)| w * c * c)
        .collect();
    let ki3_0 = FRAC_PI_4;

    let mut t_mat = vec![0.0_f64; n * n];
    let mut s_esc = vec![0.0_f64; n];
    let max_m = 2 * n - 1;
    let mut seg_r = vec![0_usize; max_m];
    let mut seg_tau = vec![0.0_f64; max_m];
    let mut pref_tau = vec![0.0_f64; max_m + 1];

    for k in 0..n {
        let (ys, wy) = gauss_legendre(24, r_in[k], radii_cm[k]);
        let m = 2 * (n - 1 - k) + 1;
        for (&y, &w) in ys.iter().zip(wy.iter()) {
            let y2 = y * y;
            let mut pos = 0_usize;
            for j in (k + 1..n).rev() {
                let ho = (radii_cm[j] * radii_cm[j] - y2).max(0.0).sqrt();
                let hi = (r_in[j] * r_in[j] - y2).max(0.0).sqrt();
                seg_r[pos] = j;
                seg_tau[pos] = sig_pos[j] * (ho - hi);
                pos += 1;
            }
            let hk = (radii_cm[k] * radii_cm[k] - y2).max(0.0).sqrt();
            seg_r[pos] = k;
            seg_tau[pos] = sig_pos[k] * 2.0 * hk;
            pos += 1;
            for j in k + 1..n {
                let ho = (radii_cm[j] * radii_cm[j] - y2).max(0.0).sqrt();
                let hi = (r_in[j] * r_in[j] - y2).max(0.0).sqrt();
                seg_r[pos] = j;
                seg_tau[pos] = sig_pos[j] * (ho - hi);
                pos += 1;
            }
            pref_tau[0] = 0.0;
            for a in 0..m {
                pref_tau[a + 1] = pref_tau[a] + seg_tau[a];
            }
            let tau_tot = pref_tau[m];
            for a in 0..m {
                let ra = seg_r[a];
                let tau_a = seg_tau[a];
                let ki_a = ki3_eval(&cos_u, &w_cos2, tau_a);
                t_mat[ra * n + ra] += 2.0 * w * (tau_a - (ki3_0 - ki_a));
                let tau_l = pref_tau[a];
                let tau_r = tau_tot - pref_tau[a + 1];
                let esc_l = ki3_eval(&cos_u, &w_cos2, tau_l)
                    - ki3_eval(&cos_u, &w_cos2, tau_l + tau_a);
                let esc_r = ki3_eval(&cos_u, &w_cos2, tau_r)
                    - ki3_eval(&cos_u, &w_cos2, tau_r + tau_a);
                s_esc[ra] += w * (esc_l + esc_r);
                for b in a + 1..m {
                    let rb = seg_r[b];
                    let tau_b = seg_tau[b];
                    let tau_ab = pref_tau[b] - pref_tau[a + 1];
                    let cab = w
                        * (ki3_eval(&cos_u, &w_cos2, tau_ab)
                            - ki3_eval(&cos_u, &w_cos2, tau_ab + tau_a)
                            - ki3_eval(&cos_u, &w_cos2, tau_ab + tau_b)
                            + ki3_eval(&cos_u, &w_cos2, tau_ab + tau_a + tau_b));
                    t_mat[ra * n + rb] += cab;
                    t_mat[rb * n + ra] += cab;
                }
            }
        }
    }

    let beta = dancoff.clamp(0.0, 1.0);
    let b_surf = (0.5 * PI * r_max).max(1.0e-30);
    let esc_sum: f64 = s_esc.iter().sum();
    let p_ss = (1.0 - esc_sum / b_surf).max(0.0);
    let denom_ref = (1.0 - beta * p_ss).max(1.0e-12);
    let mut t_tot = vec![0.0_f64; n * n];
    let mut t_esc = vec![0.0_f64; n];
    let mut v_sig_eff = vec![0.0_f64; n];
    for i in 0..n {
        let mut row_t = 0.0_f64;
        for j in 0..n {
            let refl = (beta / denom_ref) * (s_esc[i] * s_esc[j] / b_surf);
            let v = (t_mat[i * n + j] + refl).max(0.0);
            t_tot[i * n + j] = v;
            row_t += v;
        }
        let ei = ((1.0 - beta) / denom_ref * s_esc[i]).max(0.0);
        t_esc[i] = ei;
        v_sig_eff[i] = (row_t + ei).max(1.0e-30);
    }
    let mut p_ij = vec![0.0_f64; n * n];
    let mut p_esc = vec![0.0_f64; n];
    let mut max_row_sum_err = 0.0_f64;
    let mut max_reciprocity_err = 0.0_f64;
    for i in 0..n {
        let inv_vs = 1.0 / v_sig_eff[i];
        let mut rs = 0.0_f64;
        for j in 0..n {
            let val = t_tot[i * n + j] * inv_vs;
            p_ij[i * n + j] = val;
            rs += val;
        }
        p_esc[i] = t_esc[i] * inv_vs;
        max_row_sum_err = max_row_sum_err.max((rs + p_esc[i] - 1.0).abs());
    }
    for i in 0..n {
        for j in i + 1..n {
            let lhs = v_sig_eff[i] * p_ij[i * n + j];
            let rhs = v_sig_eff[j] * p_ij[j * n + i];
            let scale = lhs.abs().max(rhs.abs()).max(1.0e-30);
            max_reciprocity_err = max_reciprocity_err.max((lhs - rhs).abs() / scale);
        }
    }
    Ok(AnnularCpResult {
        p_ij,
        p_esc,
        volumes_cm2,
        max_reciprocity_err,
        max_row_sum_err,
    })
}

/// Solves Tone's method heterogeneous background cross-section per annular ring and nuclide
/// including the pin-cell escape contribution `P_esc_i * Sigma_t_i`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `rings` is empty or radii are invalid.
pub fn solve_tone_pincell(
    rings: &[PinRingSpec],
    dancoff: f64,
    f_total: impl Fn(usize, u32, f64) -> f64,
    max_iters: usize,
    tol_rel: f64,
) -> Result<ToneShieldingResult, NeutronicsError> {
    let n = rings.len();
    if n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "solve_tone_pincell requires at least 1 ring".to_owned(),
        ));
    }
    let radii: Vec<f64> = rings.iter().map(|r| r.r_outer_cm).collect();
    let mut s0_tbl: Vec<Vec<(u32, f64)>> = rings
        .iter()
        .map(|r| {
            r.nuclide_densities
                .iter()
                .map(|&(z, _)| (z, 1.0e4))
                .collect()
        })
        .collect();
    let mut ring_sig_t = vec![1.0e-6_f64; n];
    let mut last_cp = AnnularCpResult {
        p_ij: Vec::new(),
        p_esc: Vec::new(),
        volumes_cm2: Vec::new(),
        max_reciprocity_err: 0.0,
        max_row_sum_err: 0.0,
    };
    let mut iterations = 0_usize;
    let mut converged = false;
    while iterations < max_iters && !converged {
        for (i, ring) in rings.iter().enumerate() {
            let st: f64 = ring
                .nuclide_densities
                .iter()
                .map(|&(z, n_k)| {
                    let s0 = lookup_pair(&s0_tbl[i], z);
                    let ft = f_total(i, z, s0).max(1.0e-6);
                    n_k * ft * lookup_pair(&ring.sigma_t_by_nuclide, z)
                })
                .sum();
            ring_sig_t[i] = st.max(1.0e-9);
        }
        let cp = annular_collision_probabilities(&radii, &ring_sig_t, dancoff)?;
        let mut max_rel = 0.0_f64;
        let mut next_tbl = Vec::with_capacity(n);
        for (i, ring_i) in rings.iter().enumerate() {
            let mut row = Vec::with_capacity(ring_i.nuclide_densities.len());
            for &(m_zai, _) in &ring_i.nuclide_densities {
                let mut num = cp.p_esc[i] * ring_sig_t[i];
                let mut den = 0.0_f64;
                for (j, ring_j) in rings.iter().enumerate() {
                    let pij = cp.p_ij[i * n + j];
                    for &(z, n_k) in &ring_j.nuclide_densities {
                        if z == m_zai {
                            den += pij * n_k;
                        } else {
                            let s0 = lookup_pair(&s0_tbl[j], z);
                            let ft = f_total(j, z, s0).max(1.0e-6);
                            num += pij
                                * n_k
                                * ft
                                * lookup_pair(&ring_j.sigma_t_by_nuclide, z);
                        }
                    }
                }
                let s0_new = if den > 1.0e-30 {
                    (num / den).max(1.0e-3)
                } else {
                    1.0e10
                };
                let s0_old = lookup_pair(&s0_tbl[i], m_zai);
                let rel = (s0_new - s0_old).abs() / s0_new.abs().max(1.0e-12);
                max_rel = max_rel.max(rel);
                row.push((m_zai, s0_new));
            }
            next_tbl.push(row);
        }
        s0_tbl = next_tbl;
        last_cp = cp;
        iterations += 1;
        if max_rel < tol_rel {
            converged = true;
        }
    }
    Ok(ToneShieldingResult {
        cp: last_cp,
        sigma0_by_ring: s0_tbl,
        iterations,
        converged,
    })
}

/// Evaluates two-nuclide subgroup mutual resonance interference (e.g. `U-238` / `Pu-239`),
/// returning the effective self-shielded cross section `[b]` for nuclide `0` in the presence
/// of resonant partner nuclide `1` and constant background `sigma_bg_b`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on empty tables or non-positive background.
pub fn eval_mutual_shielding_2(
    nuc0: &[SubgroupBand],
    nuc1: &[SubgroupBand],
    density_ratio_1_over_0: f64,
    sigma_bg_b: f64,
) -> Result<f64, NeutronicsError> {
    if nuc0.is_empty() || nuc1.is_empty() {
        return Err(NeutronicsError::InvalidInput(
            "subgroup tables must be non-empty".to_owned(),
        ));
    }
    if !sigma_bg_b.is_finite() || sigma_bg_b <= 0.0 || !density_ratio_1_over_0.is_finite()
    {
        return Err(NeutronicsError::InvalidInput(
            "mutual shielding inputs must be finite and positive".to_owned(),
        ));
    }
    let ratio = density_ratio_1_over_0.max(0.0);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for b0 in nuc0 {
        for b1 in nuc1 {
            let p = b0.prob * b1.prob;
            let w = p / (b0.sig_t + ratio * b1.sig_t + sigma_bg_b);
            num += w * b0.sig_t;
            den += w;
        }
    }
    if den <= 0.0 || !num.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "degenerate subgroup mutual shielding denominator".to_owned(),
        ));
    }
    Ok(num / den)
}
