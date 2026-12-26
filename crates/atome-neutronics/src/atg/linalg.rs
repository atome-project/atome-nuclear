// SPDX-License-Identifier: MIT

//! Dense linear algebra helpers (symmetric Jacobi eigendecomposition, parallel thin SVD,
//! and Frobenius `eps`-rank truncation) backing Arithmetic Tensor Geometry (`ATG`) analysis.

use atome_kernel::cast::usize_to_f64;
use rayon::prelude::*;

use crate::NeutronicsError;

// - constants section                                                                - //

/// Minimum `m * n` element count before switching Gram matrix accumulation to `rayon`.
const PAR_GRAM_THRESHOLD: usize = 65_536;
/// Maximum cyclic Jacobi sweeps over an `n x n` symmetric Gram matrix.
const JACOBI_MAX_SWEEPS: usize = 80;
/// Relative off-diagonal stopping tolerance for symmetric Jacobi diagonalization.
const JACOBI_REL_TOL: f64 = 1.0e-14;

// - structures section                                                               - //

/// Thin singular value decomposition `A = U * diag(s) * V^T` of a row-major `m x n` matrix.
#[derive(Clone, Debug)]
pub struct ThinSvd {
    /// Left singular vectors `U` (`m x k`, row-major).
    pub u: Vec<f64>,
    /// Singular values sorted descending (`len == k`).
    pub s: Vec<f64>,
    /// Right singular vectors `V^T` (`k x n`, row-major).
    pub vt: Vec<f64>,
    /// Number of rows `m`.
    pub m: usize,
    /// Number of columns `n`.
    pub n: usize,
    /// Retained thin rank `k = min(m, n)`.
    pub k: usize,
}

// - functions section                                                                - //

/// Euclidean (`L2` / Frobenius) norm of `v`.
#[must_use]
pub fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Relative `L2` error `||a - b||_2 / max(||a||_2, 1e-30)`.
#[must_use]
pub fn rel_l2_err(a: &[f64], b: &[f64]) -> f64 {
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    diff / l2_norm(a).max(1.0e-30)
}

/// Smallest truncation rank `r >= 1` whose discarded Frobenius tail is `<= rel_eps * ||s||_2`.
#[must_use]
pub fn eps_rank(sigmas: &[f64], rel_eps: f64) -> usize {
    if sigmas.is_empty() {
        return 1;
    }
    let eps = rel_eps.max(0.0);
    let total_sq: f64 = sigmas.iter().map(|s| s * s).sum();
    let thr_sq = (eps * eps) * total_sq;
    let mut tail_sq = 0.0_f64;
    let mut drop_count = 0_usize;
    for &s in sigmas.iter().rev() {
        let next = tail_sq + s * s;
        if next <= thr_sq {
            tail_sq = next;
            drop_count += 1;
        } else {
            break;
        }
    }
    sigmas.len().saturating_sub(drop_count).max(1)
}

/// Smallest truncation rank `r >= 1` whose discarded tail satisfies `tail <= abs_delta`.
/// Returns `(rank, discarded_tail_sq)`.
#[must_use]
pub(crate) fn delta_rank(sigmas: &[f64], abs_delta: f64) -> (usize, f64) {
    if sigmas.is_empty() {
        return (1, 0.0);
    }
    let thr_sq = abs_delta.max(0.0) * abs_delta.max(0.0);
    let mut tail_sq = 0.0_f64;
    let mut drop_count = 0_usize;
    for &s in sigmas.iter().rev() {
        let next = tail_sq + s * s;
        if next <= thr_sq {
            tail_sq = next;
            drop_count += 1;
        } else {
            break;
        }
    }
    (sigmas.len().saturating_sub(drop_count).max(1), tail_sq)
}

/// Symmetric cyclic Jacobi eigendecomposition returning eigenvalues sorted descending and
/// **row-major** eigenvectors `vt[col * n + row]` (each eigenvector is a contiguous row slice).
fn jacobi_sym_eigen_transposed(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    // Store V transposed (`vt[col * n + row]`) so every Jacobi rotation operates on two
    // contiguous length-`n` row slices instead of stride-`n` columns.
    let mut vt = vec![0.0_f64; n * n];
    for i in 0..n {
        vt[i * n + i] = 1.0;
    }
    let scale = a
        .iter()
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let tol = JACOBI_REL_TOL * scale;

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;

                // Update strictly upper-triangle entries only (`r < p`, `p < r < q`, `q < r`).
                for r in 0..p {
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    a[r * n + p] = c * arp - s * arq;
                    a[r * n + q] = s * arp + c * arq;
                }
                for r in (p + 1)..q {
                    let apr = a[p * n + r];
                    let arq = a[r * n + q];
                    a[p * n + r] = c * apr - s * arq;
                    a[r * n + q] = s * apr + c * arq;
                }
                if q + 1 < n {
                    let (lo, hi) = a.split_at_mut(q * n);
                    let row_p = &mut lo[p * n + q + 1..(p + 1) * n];
                    let row_q = &mut hi[q + 1..n];
                    for (ap, aq) in row_p.iter_mut().zip(row_q.iter_mut()) {
                        let old_p = *ap;
                        let old_q = *aq;
                        *ap = c * old_p - s * old_q;
                        *aq = s * old_p + c * old_q;
                    }
                }
                let (lo_v, hi_v) = vt.split_at_mut(q * n);
                let vp = &mut lo_v[p * n..(p + 1) * n];
                let vq = &mut hi_v[..n];
                for (ep, eq) in vp.iter_mut().zip(vq.iter_mut()) {
                    let old_p = *ep;
                    let old_q = *eq;
                    *ep = c * old_p - s * old_q;
                    *eq = s * old_p + c * old_q;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut evals = Vec::with_capacity(n);
    let mut sorted_vt = vec![0.0_f64; n * n];
    for (row_new, &(val, row_old)) in pairs.iter().enumerate() {
        evals.push(val.max(0.0));
        sorted_vt[row_new * n..(row_new + 1) * n]
            .copy_from_slice(&vt[row_old * n..(row_old + 1) * n]);
    }
    (evals, sorted_vt)
}

/// Symmetric cyclic Jacobi eigendecomposition of row-major `a` (`n x n`).
/// Returns eigenvalues sorted descending and column eigenvectors `v[row * n + col]`.
#[must_use]
pub fn jacobi_sym_eigen(a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (evals, vt) = jacobi_sym_eigen_transposed(a, n);
    let mut evecs = vec![0.0_f64; n * n];
    for col in 0..n {
        let row_src = &vt[col * n..(col + 1) * n];
        for (row, &val) in row_src.iter().enumerate() {
            evecs[row * n + col] = val;
        }
    }
    (evals, evecs)
}

/// Computes `A * A^T` (`m x m`) for row-major `a` (`m x n`).
fn gram_aat(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut gram = vec![0.0_f64; m * m];
    if m.saturating_mul(n) >= PAR_GRAM_THRESHOLD {
        gram.par_chunks_mut(m).enumerate().for_each(|(i, row_out)| {
            let row_i = &a[i * n..(i + 1) * n];
            for (j, slot) in row_out.iter_mut().enumerate().skip(i) {
                let row_j = &a[j * n..(j + 1) * n];
                *slot = row_i.iter().zip(row_j).map(|(x, y)| x * y).sum();
            }
        });
        for i in 0..m {
            for j in (i + 1)..m {
                gram[j * m + i] = gram[i * m + j];
            }
        }
    } else {
        for i in 0..m {
            let row_i = &a[i * n..(i + 1) * n];
            for j in i..m {
                let row_j = &a[j * n..(j + 1) * n];
                let sum: f64 = row_i.iter().zip(row_j).map(|(x, y)| x * y).sum();
                gram[i * m + j] = sum;
                gram[j * m + i] = sum;
            }
        }
    }
    gram
}

/// Computes `A^T * A` (`n x n`) for tall row-major `a` (`m x n`, `m > n`).
fn gram_ata(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let n_sq = n * n;
    if m.saturating_mul(n) >= PAR_GRAM_THRESHOLD {
        let chunk = m.div_ceil(rayon::current_num_threads().max(1)).max(64);
        let partial = a
            .par_chunks(chunk * n)
            .fold(
                || vec![0.0_f64; n_sq],
                |mut acc, rows| {
                    for row in rows.chunks_exact(n) {
                        for i in 0..n {
                            let ai = row[i];
                            if ai == 0.0 {
                                continue;
                            }
                            let dst = &mut acc[i * n + i..(i + 1) * n];
                            for (slot, &aj) in dst.iter_mut().zip(&row[i..]) {
                                *slot += ai * aj;
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0_f64; n_sq],
                |mut lhs, rhs| {
                    for (l, r) in lhs.iter_mut().zip(rhs) {
                        *l += r;
                    }
                    lhs
                },
            );
        let mut gram = partial;
        for i in 0..n {
            for j in (i + 1)..n {
                gram[j * n + i] = gram[i * n + j];
            }
        }
        gram
    } else {
        let mut gram = vec![0.0_f64; n_sq];
        for row in a.chunks_exact(n) {
            for i in 0..n {
                let ai = row[i];
                if ai == 0.0 {
                    continue;
                }
                for j in i..n {
                    gram[i * n + j] += ai * row[j];
                }
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                gram[j * n + i] = gram[i * n + j];
            }
        }
        gram
    }
}

/// Computes the exact thin SVD of row-major `a` (`m x n`) via symmetric Gram Jacobi.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on zero dimensions or length mismatch.
pub fn svd_thin(a: &[f64], m: usize, n: usize) -> Result<ThinSvd, NeutronicsError> {
    if m == 0 || n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "svd_thin requires m >= 1 and n >= 1".to_owned(),
        ));
    }
    let expected = m.checked_mul(n).ok_or_else(|| {
        NeutronicsError::InvalidInput("svd_thin shape overflow".to_owned())
    })?;
    if a.len() != expected {
        return Err(NeutronicsError::InvalidInput(format!(
            "svd_thin len {} != expected {expected}",
            a.len()
        )));
    }
    let k = m.min(n);
    if m <= n {
        let gram = gram_aat(a, m, n);
        let (evals, ut) = jacobi_sym_eigen_transposed(gram, m);
        let s: Vec<f64> = evals.iter().take(k).map(|&e| e.sqrt()).collect();
        let s_floor = 1.0e-15 * s[0].max(1.0e-30);
        let mut vt = vec![0.0_f64; k * n];
        for (r, &sr) in s.iter().enumerate() {
            if sr > s_floor {
                let inv_s = 1.0 / sr;
                let dst = &mut vt[r * n..(r + 1) * n];
                let u_col = &ut[r * m..(r + 1) * m];
                for (i, &u_ir) in u_col.iter().enumerate() {
                    let ui = u_ir * inv_s;
                    for (slot, &aij) in dst.iter_mut().zip(&a[i * n..(i + 1) * n]) {
                        *slot += ui * aij;
                    }
                }
            }
        }
        let mut u = vec![0.0_f64; m * m];
        for col in 0..m {
            let u_col = &ut[col * m..(col + 1) * m];
            for (row, &val) in u_col.iter().enumerate() {
                u[row * m + col] = val;
            }
        }
        Ok(ThinSvd { u, s, vt, m, n, k })
    } else {
        let gram = gram_ata(a, m, n);
        let (evals, vt) = jacobi_sym_eigen_transposed(gram, n);
        let s: Vec<f64> = evals.iter().take(k).map(|&e| e.sqrt()).collect();
        let s_floor = 1.0e-15 * s[0].max(1.0e-30);
        let mut u = vec![0.0_f64; m * k];
        if m.saturating_mul(n) >= PAR_GRAM_THRESHOLD {
            u.par_chunks_mut(k)
                .zip(a.par_chunks(n))
                .for_each(|(u_row, a_row)| {
                    for (r, &sr) in s.iter().enumerate() {
                        if sr > s_floor {
                            let inv_s = 1.0 / sr;
                            let v_row = &vt[r * n..(r + 1) * n];
                            let sum: f64 =
                                a_row.iter().zip(v_row).map(|(&x, &y)| x * y).sum();
                            u_row[r] = sum * inv_s;
                        }
                    }
                });
        } else {
            for (i, a_row) in a.chunks_exact(n).enumerate() {
                for (r, &sr) in s.iter().enumerate() {
                    if sr > s_floor {
                        let inv_s = 1.0 / sr;
                        let v_row = &vt[r * n..(r + 1) * n];
                        let sum: f64 =
                            a_row.iter().zip(v_row).map(|(&x, &y)| x * y).sum();
                        u[i * k + r] = sum * inv_s;
                    }
                }
            }
        }
        Ok(ThinSvd { u, s, vt, m, n, k })
    }
}

/// Computes the exact singular values of row-major `a` (`m x n`) without materializing the
/// larger factor matrix (fast path for bipartition `eps`-rank screening).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on zero dimensions or length mismatch.
pub(crate) fn singular_values_only(
    a: &[f64],
    m: usize,
    n: usize,
) -> Result<Vec<f64>, NeutronicsError> {
    if m == 0 || n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "singular_values_only requires m >= 1 and n >= 1".to_owned(),
        ));
    }
    let expected = m.checked_mul(n).ok_or_else(|| {
        NeutronicsError::InvalidInput("singular_values_only shape overflow".to_owned())
    })?;
    if a.len() != expected {
        return Err(NeutronicsError::InvalidInput(format!(
            "singular_values_only len {} != expected {expected}",
            a.len()
        )));
    }
    let k = m.min(n);
    let gram = if m <= n {
        gram_aat(a, m, n)
    } else {
        gram_ata(a, m, n)
    };
    let (evals, _) = jacobi_sym_eigen_transposed(gram, k);
    Ok(evals.into_iter().map(f64::sqrt).collect())
}

/// Deterministic Givens-generated orthogonal matrix `Q` (`d x d`, row-major).
#[must_use]
#[cfg_attr(not(test), allow(dead_code, reason = "used in tests"))]
pub(crate) fn deterministic_orthogonal(d: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.max(1);
    let mut next_u = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = usize::try_from(state >> 11).unwrap_or(0);
        let frac = usize_to_f64(bits) / usize_to_f64(1_usize << 53);
        2.0 * frac - 1.0
    };
    let mut q = vec![0.0_f64; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let theta = 1.7 * next_u();
            let (s, c) = theta.sin_cos();
            for row in 0..d {
                let qi = q[row * d + i];
                let qj = q[row * d + j];
                q[row * d + i] = c * qi - s * qj;
                q[row * d + j] = s * qi + c * qj;
            }
        }
    }
    q
}
