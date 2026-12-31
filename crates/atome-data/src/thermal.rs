// SPDX-License-Identifier: MIT

//! Schema `3.0.0` bound thermal scattering tables (`MF=7` `S(alpha, beta)` multigroup CSR
//! transfers) and parameterized lattice branch tables (`BranchTable`) with multilinear
//! and monotone PCHIP interpolation.

use crate::error::DataError;
use crate::{CsrMatrixF64, MacroXsState};

// - structures section                                                               - //

/// Bound-kernel `MF=7` thermal scattering transfer data stored under
/// `/thermal_scattering/{name}/` in Schema `3.0.0` bundles.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalScatteringTable {
    /// Canonical moderator identifier (e.g. `"H_in_H2O"`, `"D_in_D2O"`, `"Graphite"`).
    pub name: String,
    /// Bound nuclide `ZAI` identifier (e.g. `10_010` for `H-1`).
    pub bound_zai: u32,
    /// Strictly ascending temperature grid `[K]`.
    pub temperatures_k: Vec<f64>,
    /// Upper thermal scattering cutoff energy `[eV]` (typically `4.0 eV`).
    pub e_max_ev: f64,
    /// `P0` CSR scattering transfer matrices per temperature (allows upscatter `dst < src`).
    pub scatter_l0_by_t: Vec<CsrMatrixF64>,
    /// `P1` CSR scattering transfer matrices per temperature.
    pub scatter_l1_by_t: Vec<CsrMatrixF64>,
}

impl ThermalScatteringTable {
    // functions
    /// Validates temperature monotonicity, cutoff positivity, and CSR matrix invariants.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidBundle`] if any grid or CSR table is malformed.
    pub fn validate(&self, n_groups: usize) -> Result<(), DataError> {
        if self.name.is_empty() {
            return Err(DataError::InvalidBundle(
                "ThermalScatteringTable name must be non-empty".to_owned(),
            ));
        }
        if self.temperatures_k.is_empty() {
            return Err(DataError::InvalidBundle(format!(
                "ThermalScatteringTable `{}` has empty temperature grid",
                self.name
            )));
        }
        for w in self.temperatures_k.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[0] <= 0.0 || w[1] <= w[0] {
                return Err(DataError::InvalidBundle(format!(
                    "ThermalScatteringTable `{}` temperatures must be strictly ascending > 0",
                    self.name
                )));
            }
        }
        if !self.e_max_ev.is_finite() || self.e_max_ev <= 0.0 {
            return Err(DataError::InvalidBundle(format!(
                "ThermalScatteringTable `{}` e_max_ev must be finite and > 0",
                self.name
            )));
        }
        let nt = self.temperatures_k.len();
        if self.scatter_l0_by_t.len() != nt || self.scatter_l1_by_t.len() != nt {
            return Err(DataError::InvalidBundle(format!(
                "ThermalScatteringTable `{}` CSR count must match temperatures_k len {nt}",
                self.name
            )));
        }
        for (ti, csr) in self.scatter_l0_by_t.iter().enumerate() {
            csr.validate(&format!("thermal_scattering/{}/l0_t{ti}", self.name))?;
            if csr.n_rows() != n_groups || csr.n_cols() != n_groups {
                return Err(DataError::InvalidBundle(format!(
                    "ThermalScatteringTable `{}` l0_t{ti} shape mismatch (expected {n_groups})",
                    self.name
                )));
            }
        }
        for (ti, csr) in self.scatter_l1_by_t.iter().enumerate() {
            csr.validate(&format!("thermal_scattering/{}/l1_t{ti}", self.name))?;
            if csr.n_rows() != n_groups || csr.n_cols() != n_groups {
                return Err(DataError::InvalidBundle(format!(
                    "ThermalScatteringTable `{}` l1_t{ti} shape mismatch (expected {n_groups})",
                    self.name
                )));
            }
        }
        Ok(())
    }

    /// Interpolates the `P0` scattering matrix linearly in temperature `[K]`, clamped at
    /// grid endpoints.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `temp_k` is non-finite or table is empty.
    pub fn interp_l0_at_temp(&self, temp_k: f64) -> Result<CsrMatrixF64, DataError> {
        if !temp_k.is_finite() || temp_k <= 0.0 || self.temperatures_k.is_empty() {
            return Err(DataError::InvalidInput(
                "invalid thermal scattering temperature query".to_owned(),
            ));
        }
        interp_csr_slice(&self.temperatures_k, &self.scatter_l0_by_t, temp_k)
    }

    /// Interpolates the `P1` scattering matrix linearly in temperature `[K]`, clamped at
    /// grid endpoints.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `temp_k` is non-finite or table is empty.
    pub fn interp_l1_at_temp(&self, temp_k: f64) -> Result<CsrMatrixF64, DataError> {
        if !temp_k.is_finite() || temp_k <= 0.0 || self.temperatures_k.is_empty() {
            return Err(DataError::InvalidInput(
                "invalid thermal scattering temperature query".to_owned(),
            ));
        }
        interp_csr_slice(&self.temperatures_k, &self.scatter_l1_by_t, temp_k)
    }
}

/// Reactor local thermal/depletion state coordinate indexing a [`BranchTable`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchState {
    /// Assembly exposure `[GWd/tHM]`.
    pub burnup_gwd_per_thm: f64,
    /// Effective Doppler fuel temperature `[K]`.
    pub fuel_temp_k: f64,
    /// Bulk moderator temperature `[K]`.
    pub mod_temp_k: f64,
    /// Moderator mass density `[g/cm^3]`.
    pub mod_density_g_cm3: f64,
    /// Soluble boron concentration `[ppm]`.
    pub boron_ppm: f64,
    /// Whether the assembly control rod bank is inserted.
    pub control_rod_inserted: bool,
}

impl BranchState {
    // functions
    /// Converts the continuous coordinates to a 5-element array for distance/interpolation.
    #[must_use]
    pub const fn as_coords(&self) -> [f64; 5] {
        [
            self.burnup_gwd_per_thm,
            self.fuel_temp_k,
            self.mod_temp_k,
            self.mod_density_g_cm3,
            self.boron_ppm,
        ]
    }
}

/// One homogenized lattice branch state point carrying macroscopic XS and 4-side ADFs.
#[derive(Clone, Debug, PartialEq)]
pub struct BranchPoint {
    /// Branch state coordinates.
    pub state: BranchState,
    /// Homogenized multi-group macroscopic cross sections for this state.
    pub homog_xs: MacroXsState,
    /// Assembly discontinuity factors `[West, East, South, North]` per energy group.
    pub adf_sides: Vec<[f64; 4]>,
}

/// Interpolation mode used by [`BranchTable::evaluate`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BranchInterpMode {
    /// Exact multilinear / inverse-distance blending across the nearest state points.
    Multilinear,
    /// Monotone shape-preserving Fritsch-Carlson PCHIP along the burnup axis with
    /// multilinear state-branch perturbation.
    #[default]
    PchipBurnup,
}

/// Parameterized lattice homogenization table produced across burnup and state branches.
#[derive(Clone, Debug, PartialEq)]
pub struct BranchTable {
    /// Human-readable assembly/fuel-type label (e.g. `"UO2_3.1_wt"`, `"Gd2O3_8pct"`).
    pub label: String,
    /// Energy group count of every stored [`BranchPoint`].
    pub n_groups: usize,
    /// Active interpolation scheme.
    pub interp_mode: BranchInterpMode,
    /// Stored branch state points.
    pub points: Vec<BranchPoint>,
}

impl BranchTable {
    // constructors
    /// Creates a new validated [`BranchTable`].
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `points` is empty or any point mismatches
    /// `n_groups`.
    pub fn try_new(
        label: String,
        n_groups: usize,
        interp_mode: BranchInterpMode,
        points: Vec<BranchPoint>,
    ) -> Result<Self, DataError> {
        if n_groups == 0 || points.is_empty() {
            return Err(DataError::InvalidInput(
                "BranchTable requires n_groups > 0 and non-empty points".to_owned(),
            ));
        }
        for (idx, pt) in points.iter().enumerate() {
            if pt.homog_xs.sig_t.len() != n_groups || pt.adf_sides.len() != n_groups {
                return Err(DataError::InvalidInput(format!(
                    "BranchTable `{label}` point {idx} group mismatch (expected {n_groups})"
                )));
            }
        }
        Ok(Self {
            label,
            n_groups,
            interp_mode,
            points,
        })
    }

    // functions
    /// Evaluates homogenized macroscopic XS and 4-side ADFs at `query` using either
    /// monotone PCHIP along burnup (for matching branch condition) or inverse-distance
    /// multilinear weighting across matching control-rod state points.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if no matching control-rod state exists or
    /// `query` contains non-finite values.
    #[allow(
        clippy::too_many_lines,
        reason = "exact lookup, separable tensor-product PCHIP, and Shepard fallback"
    )]
    pub fn evaluate(&self, query: &BranchState) -> Result<BranchPoint, DataError> {
        let qc = query.as_coords();
        if qc.iter().any(|v| !v.is_finite()) {
            return Err(DataError::InvalidInput(
                "BranchTable query contains non-finite coordinate".to_owned(),
            ));
        }
        let matching: Vec<&BranchPoint> = self
            .points
            .iter()
            .filter(|p| p.state.control_rod_inserted == query.control_rod_inserted)
            .collect();
        let pool = if matching.is_empty() {
            return Err(DataError::InvalidInput(format!(
                "BranchTable `{}` has no points with control_rod_inserted={}",
                self.label, query.control_rod_inserted
            )));
        } else {
            matching
        };

        // Fast exact match check.
        for &pt in &pool {
            let pc = pt.state.as_coords();
            let exact = pc
                .iter()
                .zip(qc.iter())
                .all(|(a, b)| (a - b).abs() <= 1.0e-12 * a.abs().max(1.0));
            if exact {
                return Ok(pt.clone());
            }
        }

        // Exact separable tensor-product interpolation: bracket the 4 non-burnup axes
        // (T_f, T_m, rho_m, boron), evaluate monotone Fritsch-Carlson PCHIP along burnup
        // at each distinct bracket corner, and blend with exact multilinear weights.
        if self.interp_mode == BranchInterpMode::PchipBurnup {
            let mut axes: [Vec<f64>; 4] =
                [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for &pt in &pool {
                let c = pt.state.as_coords();
                for a in 0..4 {
                    let v = c[a + 1];
                    if axes[a]
                        .iter()
                        .all(|&u| (u - v).abs() > 1.0e-9 * u.abs().max(1.0))
                    {
                        axes[a].push(v);
                    }
                }
            }
            for ax in &mut axes {
                ax.sort_by(f64::total_cmp);
            }
            let bracket_axis = |vals: &[f64], q: f64| -> [(f64, f64); 2] {
                let n = vals.len();
                if n <= 1 || q <= vals[0] {
                    return [(vals[0], 1.0), (vals[0], 0.0)];
                }
                if q >= vals[n - 1] {
                    return [(vals[n - 1], 1.0), (vals[n - 1], 0.0)];
                }
                let hi = vals.partition_point(|&v| v < q).min(n - 1);
                let lo = hi.saturating_sub(1);
                let t = ((q - vals[lo]) / (vals[hi] - vals[lo])).clamp(0.0, 1.0);
                [(vals[lo], 1.0 - t), (vals[hi], t)]
            };
            let b0 = bracket_axis(&axes[0], qc[1]);
            let b1 = bracket_axis(&axes[1], qc[2]);
            let b2 = bracket_axis(&axes[2], qc[3]);
            let b3 = bracket_axis(&axes[3], qc[4]);

            let mut corners: Vec<BranchPoint> = Vec::with_capacity(16);
            let mut corner_w: Vec<f64> = Vec::with_capacity(16);
            let mut complete = true;
            'outer: for &(v0, w0) in &b0 {
                if w0 <= 0.0 {
                    continue;
                }
                for &(v1, w1) in &b1 {
                    if w1 <= 0.0 {
                        continue;
                    }
                    for &(v2, w2) in &b2 {
                        if w2 <= 0.0 {
                            continue;
                        }
                        for &(v3, w3) in &b3 {
                            if w3 <= 0.0 {
                                continue;
                            }
                            let mut line: Vec<&BranchPoint> = pool
                                .iter()
                                .copied()
                                .filter(|p| {
                                    let c = p.state.as_coords();
                                    (c[1] - v0).abs() <= 1.0e-6 * v0.abs().max(1.0)
                                        && (c[2] - v1).abs() <= 1.0e-6 * v1.abs().max(1.0)
                                        && (c[3] - v2).abs() <= 1.0e-6 * v2.abs().max(1.0)
                                        && (c[4] - v3).abs() <= 1.0e-6 * v3.abs().max(1.0)
                                })
                                .collect();
                            if line.is_empty() {
                                complete = false;
                                break 'outer;
                            }
                            line.sort_by(|a, b| {
                                a.state
                                    .burnup_gwd_per_thm
                                    .total_cmp(&b.state.burnup_gwd_per_thm)
                            });
                            let xs: Vec<f64> =
                                line.iter().map(|p| p.state.burnup_gwd_per_thm).collect();
                            let pt_c = if line.len() >= 2
                                && xs.windows(2).all(|w| w[1] > w[0])
                            {
                                eval_pchip_line(query, &xs, &line, self.n_groups)
                            } else {
                                line[0].clone()
                            };
                            corners.push(pt_c);
                            corner_w.push(w0 * w1 * w2 * w3);
                        }
                    }
                }
            }
            if complete && !corners.is_empty() {
                let refs: Vec<&BranchPoint> = corners.iter().collect();
                return Ok(blend_branch_points(query, &refs, &corner_w, self.n_groups));
            }
        }

        // Normalized inverse-distance multilinear fallback across arbitrary scattered branches.
        let scales = [10.0_f64, 300.0, 20.0, 0.1, 500.0];
        let mut weights = Vec::with_capacity(pool.len());
        let mut w_sum = 0.0_f64;
        for &pt in &pool {
            let pc = pt.state.as_coords();
            let mut d2 = 0.0_f64;
            for k in 0..5 {
                let diff = (qc[k] - pc[k]) / scales[k];
                d2 += diff * diff;
            }
            let w = 1.0 / (d2 + 1.0e-18);
            weights.push(w);
            w_sum += w;
        }
        let inv_w = 1.0 / w_sum;
        for w in &mut weights {
            *w *= inv_w;
        }
        Ok(blend_branch_points(query, &pool, &weights, self.n_groups))
    }
}

// - internal helpers section                                                         - //

/// Interpolates two CSR matrices linearly over `temp_k` using endpoint clamping.
fn interp_csr_slice(
    temps: &[f64],
    mats: &[CsrMatrixF64],
    temp_k: f64,
) -> Result<CsrMatrixF64, DataError> {
    let n = temps.len();
    if n == 1 || temp_k <= temps[0] {
        return Ok(mats[0].clone());
    }
    if temp_k >= temps[n - 1] {
        return Ok(mats[n - 1].clone());
    }
    let mut lo = 0_usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if temps[mid] <= temp_k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = (temp_k - temps[lo]) / (temps[hi] - temps[lo]);
    let a = &mats[lo];
    let b = &mats[hi];
    if a.indptr == b.indptr && a.indices == b.indices {
        let values = a
            .values
            .iter()
            .zip(b.values.iter())
            .map(|(&va, &vb)| (1.0 - t) * va + t * vb)
            .collect();
        return Ok(CsrMatrixF64 {
            n_rows: a.n_rows,
            n_cols: a.n_cols,
            indptr: a.indptr.clone(),
            indices: a.indices.clone(),
            values,
        });
    }
    // Union sparsity fallback if temperature tables differ in structure.
    let ng = a.n_rows();
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for r in 0..ng {
        for c in 0..ng {
            let v = (1.0 - t) * a.entry(r, c) + t * b.entry(r, c);
            if v.abs() > 0.0 || r == c {
                indices.push(u32::try_from(c).map_err(|_| {
                    DataError::InvalidBundle(
                        "CSR column index exceeds u32::MAX".to_owned(),
                    )
                })?);
                values.push(v);
            }
        }
        indptr.push(u32::try_from(indices.len()).map_err(|_| {
            DataError::InvalidBundle("CSR nnz exceeds u32::MAX".to_owned())
        })?);
    }
    Ok(CsrMatrixF64 {
        n_rows: a.n_rows,
        n_cols: a.n_cols,
        indptr,
        indices,
        values,
    })
}

/// Evaluates monotone Fritsch-Carlson PCHIP at `x` on sorted knots `xs`, `ys`.
fn eval_pchip_scalar(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if n == 1 || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let mut d = vec![0.0_f64; n];
    if n == 2 {
        let m = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        return ys[0] + m * (x - xs[0]);
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut mk = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let hi = xs[i + 1] - xs[i];
        h.push(hi);
        mk.push((ys[i + 1] - ys[i]) / hi);
    }
    for i in 1..n - 1 {
        if mk[i - 1] * mk[i] > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / mk[i - 1] + w2 / mk[i]);
        }
    }
    d[0] = ((2.0 * h[0] + h[1]) * mk[0] - h[0] * mk[1]) / (h[0] + h[1]);
    if d[0] * mk[0] <= 0.0 {
        d[0] = 0.0;
    } else if d[0].abs() > 3.0 * mk[0].abs() {
        d[0] = 3.0 * mk[0];
    }
    d[n - 1] = ((2.0 * h[n - 2] + h[n - 3]) * mk[n - 2] - h[n - 2] * mk[n - 3])
        / (h[n - 2] + h[n - 3]);
    if d[n - 1] * mk[n - 2] <= 0.0 {
        d[n - 1] = 0.0;
    } else if d[n - 1].abs() > 3.0 * mk[n - 2].abs() {
        d[n - 1] = 3.0 * mk[n - 2];
    }
    let mut lo = 0_usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let hi_w = xs[hi] - xs[lo];
    let t = (x - xs[lo]) / hi_w;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * ys[lo] + h10 * hi_w * d[lo] + h01 * ys[hi] + h11 * hi_w * d[hi]
}

/// Evaluates a 1D burnup line of [`BranchPoint`]s via monotone PCHIP.
fn eval_pchip_line(
    query: &BranchState,
    xs: &[f64],
    line: &[&BranchPoint],
    ng: usize,
) -> BranchPoint {
    let x = query.burnup_gwd_per_thm;
    let mut homog_xs = line[0].homog_xs.clone();
    let interp_vec = |sel: fn(&MacroXsState) -> &[f64]| -> Vec<f64> {
        (0..ng)
            .map(|g| {
                let ys: Vec<f64> = line.iter().map(|p| sel(&p.homog_xs)[g]).collect();
                eval_pchip_scalar(xs, &ys, x)
            })
            .collect()
    };
    homog_xs.sig_t = interp_vec(|s| &s.sig_t);
    homog_xs.sig_tr = interp_vec(|s| &s.sig_tr);
    homog_xs.sig_t2 = interp_vec(|s| &s.sig_t2);
    homog_xs.d0 = interp_vec(|s| &s.d0);
    homog_xs.d2 = interp_vec(|s| &s.d2);
    homog_xs.sig_a = interp_vec(|s| &s.sig_a);
    homog_xs.nu_sig_f = interp_vec(|s| &s.nu_sig_f);
    let adf_sides = (0..ng)
        .map(|g| {
            let mut sides = [1.0_f64; 4];
            for (side, slot) in sides.iter_mut().enumerate() {
                let ys: Vec<f64> = line.iter().map(|p| p.adf_sides[g][side]).collect();
                *slot = eval_pchip_scalar(xs, &ys, x).max(1.0e-6);
            }
            sides
        })
        .collect();
    BranchPoint {
        state: *query,
        homog_xs,
        adf_sides,
    }
}

/// Blends `pool` branch points linearly with normalized `weights` summing to `1.0`.
fn blend_branch_points(
    query: &BranchState,
    pool: &[&BranchPoint],
    weights: &[f64],
    ng: usize,
) -> BranchPoint {
    let mut homog_xs = pool[0].homog_xs.clone();
    let blend_vec = |sel: fn(&MacroXsState) -> &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; ng];
        for (pt, &w) in pool.iter().zip(weights.iter()) {
            let src = sel(&pt.homog_xs);
            for (dst, &v) in out.iter_mut().zip(src.iter()) {
                *dst += w * v;
            }
        }
        out
    };
    homog_xs.sig_t = blend_vec(|s| &s.sig_t);
    homog_xs.sig_tr = blend_vec(|s| &s.sig_tr);
    homog_xs.sig_t2 = blend_vec(|s| &s.sig_t2);
    homog_xs.d0 = blend_vec(|s| &s.d0);
    homog_xs.d2 = blend_vec(|s| &s.d2);
    homog_xs.sig_a = blend_vec(|s| &s.sig_a);
    homog_xs.nu_sig_f = blend_vec(|s| &s.nu_sig_f);
    let mut adf_sides = vec![[0.0_f64; 4]; ng];
    for (pt, &w) in pool.iter().zip(weights.iter()) {
        for (dst, src) in adf_sides.iter_mut().zip(pt.adf_sides.iter()) {
            for k in 0..4 {
                dst[k] += w * src[k];
            }
        }
    }
    BranchPoint {
        state: *query,
        homog_xs,
        adf_sides,
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_table_pchip_burnup_exact_and_monotone() {
        let make_pt = |bu: f64, sa1: f64, adf0: f64| {
            let mut xs = MacroXsState::zeros(2, 1);
            xs.sig_t = vec![0.22, 0.85];
            xs.sig_tr = vec![0.22, 0.85];
            xs.sig_t2 = vec![0.22, 0.85];
            xs.d0 = vec![1.0 / 0.66, 1.0 / 2.55];
            xs.d2 = vec![1.0 / 1.54, 1.0 / 5.95];
            xs.sig_a = vec![0.01, sa1];
            xs.nu_sig_f = vec![0.008, 0.145];
            BranchPoint {
                state: BranchState {
                    burnup_gwd_per_thm: bu,
                    fuel_temp_k: 900.0,
                    mod_temp_k: 580.0,
                    mod_density_g_cm3: 0.72,
                    boron_ppm: 500.0,
                    control_rod_inserted: false,
                },
                homog_xs: xs,
                adf_sides: vec![[adf0; 4], [1.0; 4]],
            }
        };
        let tbl = BranchTable::try_new(
            "UO2_3.1".to_owned(),
            2,
            BranchInterpMode::PchipBurnup,
            vec![
                make_pt(0.0, 0.080, 0.96),
                make_pt(10.0, 0.095, 0.98),
                make_pt(20.0, 0.105, 1.00),
                make_pt(40.0, 0.118, 1.02),
            ],
        )
        .expect("valid branch table");
        let q = BranchState {
            burnup_gwd_per_thm: 15.0,
            fuel_temp_k: 900.0,
            mod_temp_k: 580.0,
            mod_density_g_cm3: 0.72,
            boron_ppm: 500.0,
            control_rod_inserted: false,
        };
        let out = tbl.evaluate(&q).expect("evaluate succeeds");
        assert!(out.homog_xs.sig_a[1] > 0.095 && out.homog_xs.sig_a[1] < 0.105);
        assert!(out.adf_sides[0][0] > 0.98 && out.adf_sides[0][0] < 1.00);
    }

    #[test]
    fn branch_table_tensor_product_pchip_is_exact_off_grid() {
        let mut pts = Vec::new();
        for &bu in &[0.0_f64, 15.0, 30.0, 60.0] {
            for &tf in &[600.0_f64, 900.0, 1200.0] {
                for &rho in &[0.65_f64, 0.78] {
                    for &boron in &[0.0_f64, 1200.0] {
                        let sa1 = 0.08
                            + 0.0005 * bu
                            + 1.0e-5 * tf
                            + 0.02 * rho
                            + 1.0e-5 * boron;
                        let mut xs = MacroXsState::zeros(2, 1);
                        xs.sig_t = vec![0.22, 0.85 + sa1];
                        xs.sig_tr = xs.sig_t.clone();
                        xs.sig_t2 = xs.sig_t.clone();
                        xs.d0 = vec![1.0 / 0.66, 1.0 / (3.0 * xs.sig_tr[1])];
                        xs.d2 = xs.d0.clone();
                        xs.sig_a = vec![0.01, sa1];
                        xs.nu_sig_f = vec![0.008, 0.145];
                        pts.push(BranchPoint {
                            state: BranchState {
                                burnup_gwd_per_thm: bu,
                                fuel_temp_k: tf,
                                mod_temp_k: 580.0,
                                mod_density_g_cm3: rho,
                                boron_ppm: boron,
                                control_rod_inserted: false,
                            },
                            homog_xs: xs,
                            adf_sides: vec![[1.0; 4]; 2],
                        });
                    }
                }
            }
        }
        let tbl = BranchTable::try_new(
            "UO2_rect".to_owned(),
            2,
            BranchInterpMode::PchipBurnup,
            pts,
        )
        .expect("valid rectilinear branch table");
        let q = BranchState {
            burnup_gwd_per_thm: 22.5,
            fuel_temp_k: 750.0,
            mod_temp_k: 580.0,
            mod_density_g_cm3: 0.72,
            boron_ppm: 600.0,
            control_rod_inserted: false,
        };
        let exact = 0.08
            + 0.0005 * q.burnup_gwd_per_thm
            + 1.0e-5 * q.fuel_temp_k
            + 0.02 * q.mod_density_g_cm3
            + 1.0e-5 * q.boron_ppm;
        let out = tbl.evaluate(&q).expect("evaluate tensor-product PCHIP");
        assert!(
            (out.homog_xs.sig_a[1] - exact).abs() < 1.0e-10,
            "got {}, expected {exact}",
            out.homog_xs.sig_a[1]
        );
    }
}
