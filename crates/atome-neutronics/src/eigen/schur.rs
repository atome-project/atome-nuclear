// SPDX-License-Identifier: MIT

//! Small dense Hessenberg reduction, implicit QR real Schur decomposition, block swapping,
//! and upper-Schur eigenvector back-substitution for Krylov-Schur (`m <= 30`).

use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::krylov::dot;

// - small dense hessenberg and real schur helpers section                            - //

// - dense matrix type section                                                        - //

/// Contiguous row-major `n x n` dense matrix for small Krylov-Schur subspace operations.
#[derive(Clone, Debug)]
pub(super) struct DenseSq {
    pub(super) n: usize,
    pub(super) data: Vec<f64>,
}

impl DenseSq {
    // constructors
    /// Allocates an `n x n` zero matrix in one contiguous buffer.
    #[inline]
    pub(super) fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0_f64; n * n],
        }
    }

    /// Allocates an `n x n` identity matrix in one contiguous buffer.
    #[inline]
    pub(super) fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Wraps a contiguous row-major `n x n` slice into a [`DenseSq`].
    #[inline]
    pub(super) fn from_slice(n: usize, data: &[f64]) -> Self {
        debug_assert_eq!(data.len(), n * n);
        Self {
            n,
            data: data.to_vec(),
        }
    }

    // functions
    /// Returns matrix dimension `n`.
    #[inline]
    pub(super) fn dim(&self) -> usize {
        self.n
    }

    /// Returns entry `(r, c)`.
    #[inline]
    pub(super) fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.n + c]
    }

    /// Sets entry `(r, c)` to `val`.
    #[inline]
    pub(super) fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.n + c] = val;
    }

    /// Returns mutable reference to entry `(r, c)`.
    #[inline]
    pub(super) fn get_mut(&mut self, r: usize, c: usize) -> &mut f64 {
        &mut self.data[r * self.n + c]
    }

    /// Returns contiguous slice for row `r`.
    #[inline]
    pub(super) fn row(&self, r: usize) -> &[f64] {
        let off = r * self.n;
        &self.data[off..off + self.n]
    }

    /// Returns mutable contiguous slice for row `r`.
    #[inline]
    pub(super) fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let off = r * self.n;
        &mut self.data[off..off + self.n]
    }
}

/// Dense `(Q, T)` orthogonal-transform matrix pair returned by Hessenberg and real Schur reductions.
pub(super) type DensePair = (DenseSq, DenseSq);

// - arnoldi breakdown helpers section                                                - //

/// Writes a deterministic full-support unit vector orthogonal to flat column basis
/// `basis[0..k * n]` (each vector of length `n`) into `dst` for Arnoldi breakdown restarts.
pub(super) fn random_orthogonal_unit_into(
    basis: &[f64],
    n: usize,
    k: usize,
    dst: &mut [f64],
) {
    // Try dense full-support deterministic vectors first so we don't pick a ker(F) standard axis.
    for seed in 0_usize..8 {
        for (i, wi) in dst.iter_mut().enumerate().take(n) {
            *wi = (usize_to_f64(i + 1) * usize_to_f64(seed + 3) * 1.137_f64).sin() + 0.5;
        }
        for _pass in 0..2 {
            for j in 0..k {
                let b = &basis[j * n..(j + 1) * n];
                let proj = dot(dst, b);
                for (wi, &bi) in dst.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(dst, dst).sqrt();
        if nm > 1.0e-10 {
            let inv = 1.0 / nm;
            for wi in dst.iter_mut() {
                *wi *= inv;
            }
            return;
        }
    }
    // Full-rank deterministic basis fallback guaranteeing linear independence up to dimension n.
    for s in 0..n {
        dst.fill(0.0);
        dst[(k + s) % n] = 1.0;
        for _pass in 0..2 {
            for j in 0..k {
                let b = &basis[j * n..(j + 1) * n];
                let proj = dot(dst, b);
                for (wi, &bi) in dst.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(dst, dst).sqrt();
        if nm > 1.0e-10 {
            let inv = 1.0 / nm;
            for wi in dst.iter_mut() {
                *wi *= inv;
            }
            return;
        }
    }
    dst.fill(0.0);
    dst[k % n] = 1.0;
}

// - hessenberg reduction section                                                     - //

/// Reduces general square matrix `A` to upper Hessenberg `H = Q^T A Q` via Householder reflections.
#[allow(
    clippy::needless_range_loop,
    reason = "Householder panel reflections update explicit submatrix row/col ranges"
)]
pub(super) fn reduce_to_hessenberg(a: &DenseSq) -> DensePair {
    let n = a.dim();
    let mut h = a.clone();
    let mut q = DenseSq::identity(n);
    if n <= 2 {
        return (q, h);
    }

    let mut x = Vec::with_capacity(n);
    for k in 0..(n - 2) {
        let len = n - (k + 1);
        x.clear();
        for i in 0..len {
            x.push(h.get(k + 1 + i, k));
        }
        let norm_x = dot(&x, &x).sqrt();
        if norm_x <= 1.0e-30 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let v_norm_sq = dot(&x, &x);
        if v_norm_sq <= 1.0e-30 {
            continue;
        }
        let tau = 2.0 / v_norm_sq;

        // H <- (I - tau x x^T) H on rows k+1..n, cols k..n
        for col in k..n {
            let mut d = 0.0;
            for i in 0..len {
                d += x[i] * h.get(k + 1 + i, col);
            }
            let scale = tau * d;
            for i in 0..len {
                *h.get_mut(k + 1 + i, col) -= scale * x[i];
            }
        }
        // H <- H (I - tau x x^T) on rows 0..n, cols k+1..n
        for r in 0..n {
            let row = h.row_mut(r);
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            let scale = tau * d;
            for i in 0..len {
                row[k + 1 + i] -= scale * x[i];
            }
        }
        // Q <- Q (I - tau x x^T)
        for r in 0..n {
            let row = q.row_mut(r);
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            let scale = tau * d;
            for i in 0..len {
                row[k + 1 + i] -= scale * x[i];
            }
        }
    }
    for row_idx in 2..n {
        let row = h.row_mut(row_idx);
        for val in &mut row[..(row_idx - 1)] {
            *val = 0.0;
        }
    }
    (q, h)
}

/// Applies a length-3 Householder similarity reflection at row/column `k` to Hessenberg `h` and `q`.
#[inline]
#[allow(
    clippy::needless_range_loop,
    reason = "3-element Householder similarity transform indexes sliding row/column windows"
)]
pub(super) fn apply_householder_3(
    h: &mut DenseSq,
    q: &mut DenseSq,
    k: usize,
    lo: usize,
    v: [f64; 3],
) {
    let n = h.dim();
    let len = (n - k).min(3);
    let mut vn_sq = 0.0;
    for &vi in &v[..len] {
        vn_sq += vi * vi;
    }
    if vn_sq <= 1.0e-30 {
        return;
    }
    let tau = 2.0 / vn_sq;
    // Left apply on rows k..k+len, cols lo..n
    for col in lo..n {
        let mut d = 0.0;
        for i in 0..len {
            d += v[i] * h.get(k + i, col);
        }
        let scale = tau * d;
        for i in 0..len {
            *h.get_mut(k + i, col) -= scale * v[i];
        }
    }
    // Right apply on rows 0..hi_row, cols k..k+len
    let hi_row = (k + len + 1).min(n);
    for r in 0..hi_row {
        let row = h.row_mut(r);
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        let scale = tau * d;
        for i in 0..len {
            row[k + i] -= scale * v[i];
        }
    }
    for r in 0..n {
        let row = q.row_mut(r);
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        let scale = tau * d;
        for i in 0..len {
            row[k + i] -= scale * v[i];
        }
    }
}

// - francis qr schur section                                                         - //

/// Computes Frobenius norm `||H||_F`.
#[inline]
pub(super) fn schur_frobenius_norm(h: &DenseSq) -> f64 {
    dot(&h.data, &h.data).sqrt()
}

/// Returns `true` if subdiagonal entry `t[i + 1, i]` exceeds `1e-14` relative to local/global scale.
#[inline]
pub(super) fn is_subdiag_nonzero(t: &DenseSq, i: usize, t_norm: f64) -> bool {
    if i + 1 >= t.dim() {
        return false;
    }
    let scale = (t.get(i, i).abs() + t.get(i + 1, i + 1).abs())
        .max(t_norm)
        .max(1.0e-30);
    t.get(i + 1, i).abs() > 1.0e-14 * scale
}

/// Francis implicit double-shift QR yielding real Schur factorization `A * Q = Q * T`.
pub(super) fn real_schur_qr(a: &DenseSq) -> Result<DensePair, NeutronicsError> {
    let n = a.dim();
    if n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "empty Schur matrix".to_string(),
        ));
    }
    let (mut q, mut h) = reduce_to_hessenberg(a);
    let h_norm = schur_frobenius_norm(&h);
    let eps = f64::EPSILON;

    let mut p = n;
    let mut iters = 0usize;
    let max_qr_iters = 80 * n.max(1);

    while p > 2 && iters < max_qr_iters {
        iters += 1;
        // Scan upward for LAPACK DLAHQR-style deflation (safe on zero-eigenvalue clusters)
        let mut l = p - 1;
        while l > 0 {
            let s = (h.get(l - 1, l - 1).abs() + h.get(l, l).abs())
                .max(h_norm)
                .max(1.0e-30);
            if h.get(l, l - 1).abs() <= eps * s {
                h.set(l, l - 1, 0.0);
                break;
            }
            l -= 1;
        }
        if l == p - 1 {
            p -= 1;
            continue;
        }
        if l == p - 2 {
            p -= 2;
            continue;
        }

        // Wilkinson double shift from trailing 2x2 block of h[l..p, l..p]
        let (tr, det) = if iters.is_multiple_of(15) {
            // Exceptional shift to escape symmetry stagnation
            let w = h.get(p - 1, p - 2).abs() + h.get(p - 2, p - 3).abs();
            (1.5 * w, w * w)
        } else {
            let a11 = h.get(p - 2, p - 2);
            let a12 = h.get(p - 2, p - 1);
            let a21 = h.get(p - 1, p - 2);
            let a22 = h.get(p - 1, p - 1);
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h.get(l, l);
        let h01 = h.get(l, l + 1);
        let h10 = h.get(l + 1, l);
        let h11 = h.get(l + 1, l + 1);
        let h21 = h.get(l + 2, l + 1);

        let mut x = h00 * (h00 - tr) + h01 * h10 + det;
        let mut y = h10 * (h00 + h11 - tr);
        let mut z = h10 * h21;
        let scale = x.abs() + y.abs() + z.abs();
        if scale > 0.0 {
            x /= scale;
            y /= scale;
            z /= scale;
        }

        for k in l..(p - 1) {
            let mut v = [x, y, z];
            let nr = if k + 2 < p { 3 } else { 2 };
            let mut nm_sq = 0.0;
            for vi in v.iter().take(nr) {
                nm_sq += vi * vi;
            }
            let nm = nm_sq.sqrt();
            if nm > 1.0e-30 {
                let sgn = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sgn * nm;
                if nr == 2 {
                    v[2] = 0.0;
                }
                let col_lo = if k > l { k - 1 } else { l };
                apply_householder_3(&mut h, &mut q, k, col_lo, v);
            }
            if k + 1 < p - 1 {
                x = h.get(k + 1, k);
                y = h.get(k + 2, k);
                z = if k + 3 < p { h.get(k + 3, k) } else { 0.0 };
            }
        }
    }

    if p > 2 {
        return Err(NeutronicsError::NonConverged(format!(
            "real_schur_qr did not converge in {max_qr_iters} iterations (active p={p})"
        )));
    }

    // Zero strict lower entries and machine-epsilon subdiagonals before splitting real 2x2 blocks
    let final_norm = schur_frobenius_norm(&h);
    let subdiag_eps = 16.0 * eps;
    for i in 1..n {
        let s = (h.get(i - 1, i - 1).abs() + h.get(i, i).abs())
            .max(final_norm)
            .max(1.0e-30);
        if h.get(i, i - 1).abs() <= subdiag_eps * s {
            h.set(i, i - 1, 0.0);
        }
        let row = h.row_mut(i);
        for val in &mut row[..i.saturating_sub(1)] {
            *val = 0.0;
        }
    }
    split_real_2x2_blocks(&mut q, &mut h);
    Ok((q, h))
}

/// Converts any remaining 2x2 diagonal blocks with two real eigenvalues into upper triangular 1x1 blocks.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates across row and column slices"
)]
pub(super) fn split_real_2x2_blocks(q: &mut DenseSq, h: &mut DenseSq) {
    let n = h.dim();
    let h_norm = schur_frobenius_norm(h);
    let subdiag_eps = 16.0 * f64::EPSILON;
    for i in 0..n.saturating_sub(1) {
        let s = (h.get(i, i).abs() + h.get(i + 1, i + 1).abs())
            .max(h_norm)
            .max(1.0e-30);
        if h.get(i + 1, i).abs() <= subdiag_eps * s {
            h.set(i + 1, i, 0.0);
            continue;
        }
        let a = h.get(i, i);
        let b = h.get(i, i + 1);
        let e = h.get(i + 1, i);
        let d = h.get(i + 1, i + 1);
        let disc = (a - d) * (a - d) + 4.0 * b * e;
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let lam = 0.5 * (a + d + if a >= d { sqrt_disc } else { -sqrt_disc });
        let (x0, y0) = (b, lam - a);
        let (x1, y1) = (lam - d, e);
        let (x, y) = if x0 * x0 + y0 * y0 >= x1 * x1 + y1 * y1 {
            (x0, y0)
        } else {
            (x1, y1)
        };
        let rho = x.hypot(y);
        if rho <= 1.0e-30 {
            continue;
        }
        let c = x / rho;
        let s_rot = y / rho;
        for col in 0..n {
            let h0 = h.get(i, col);
            let h1 = h.get(i + 1, col);
            h.set(i, col, c * h0 + s_rot * h1);
            h.set(i + 1, col, -s_rot * h0 + c * h1);
        }
        for r in 0..n {
            let row = h.row_mut(r);
            let h0 = row[i];
            let h1 = row[i + 1];
            row[i] = c * h0 + s_rot * h1;
            row[i + 1] = -s_rot * h0 + c * h1;
        }
        h.set(i + 1, i, 0.0);
        for r in 0..n {
            let row = q.row_mut(r);
            let q0 = row[i];
            let q1 = row[i + 1];
            row[i] = c * q0 + s_rot * q1;
            row[i + 1] = -s_rot * q0 + c * q1;
        }
    }
}

// - schur block reordering section                                                   - //

/// Returns `(block_size, real_part_key)` for the Schur diagonal block starting at row `i`.
#[inline]
pub(super) fn schur_block_score(t: &DenseSq, i: usize, t_norm: f64) -> (usize, f64) {
    if is_subdiag_nonzero(t, i, t_norm) {
        (2, f64::midpoint(t.get(i, i), t.get(i + 1, i + 1)))
    } else {
        (1, t.get(i, i))
    }
}

/// Solves small fixed-size `K x K` linear system `a * x = b` on the stack via partial-pivoting LU.
#[allow(
    clippy::needless_range_loop,
    reason = "dense Gaussian elimination indexes active submatrix pivot rows and columns"
)]
fn solve_dense_fixed<const K: usize>(
    mut a: [[f64; K]; K],
    mut b: [f64; K],
) -> Option<[f64; K]> {
    for col in 0..K {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for r in (col + 1)..K {
            if a[r][col].abs() > piv_val {
                piv_val = a[r][col].abs();
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-30 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv_p = 1.0 / a[col][col];
        for r in (col + 1)..K {
            let fac = a[r][col] * inv_p;
            a[r][col] = 0.0;
            for c in (col + 1)..K {
                a[r][c] -= fac * a[col][c];
            }
            b[r] -= fac * b[col];
        }
    }
    let mut x = [0.0_f64; K];
    for r in (0..K).rev() {
        let mut s = b[r];
        for c in (r + 1)..K {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Extends 2 linearly independent `K`-vectors into a `K x K` orthogonal matrix `U` on the stack.
#[allow(
    clippy::needless_range_loop,
    reason = "transposes orthogonal column vectors into fixed K x K Schur rotation matrix"
)]
fn orthogonal_basis_from_2_cols<const K: usize>(
    v0: &[f64; K],
    v1: &[f64; K],
) -> Option<[[f64; K]; K]> {
    let mut cols = [[0.0_f64; K]; K];
    let mut n_cols = 0_usize;
    for raw in [v0, v1] {
        let mut w = *raw;
        for _ in 0..2 {
            for prev in &cols[..n_cols] {
                let proj = dot(&w, prev);
                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= proj * pi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if !nm.is_finite() || nm <= 1.0e-12 {
            return None;
        }
        let inv = 1.0 / nm;
        for wi in &mut w {
            *wi *= inv;
        }
        cols[n_cols] = w;
        n_cols += 1;
    }
    while n_cols < K {
        let mut best_w = [0.0_f64; K];
        let mut best_nm = 0.0_f64;
        for axis in 0..K {
            let mut w = [0.0_f64; K];
            w[axis] = 1.0;
            for _ in 0..2 {
                for prev in &cols[..n_cols] {
                    let proj = dot(&w, prev);
                    for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                        *wi -= proj * pi;
                    }
                }
            }
            let nm = dot(&w, &w).sqrt();
            if nm.is_finite() && nm > best_nm {
                best_nm = nm;
                best_w = w;
            }
        }
        if best_nm <= 1.0e-12 {
            return None;
        }
        let inv = 1.0 / best_nm;
        for wi in &mut best_w {
            *wi *= inv;
        }
        cols[n_cols] = best_w;
        n_cols += 1;
    }
    let mut u = [[0.0_f64; K]; K];
    for r in 0..K {
        for c in 0..K {
            u[r][c] = cols[c][r];
        }
    }
    Some(u)
}

/// Applies an orthogonal similarity update `T <- U^T T U`, `Q <- Q U` on diagonal block `i..i+K`
/// with zero heap allocations.
#[allow(
    clippy::needless_range_loop,
    reason = "small Schur orthogonal block similarity updates explicit sub-blocks of T and Q"
)]
fn apply_small_ortho_schur<const K: usize>(
    q: &mut DenseSq,
    t: &mut DenseSq,
    i: usize,
    u: &[[f64; K]; K],
) {
    let n = t.dim();
    // T <- U^T T on rows i..i+K column-by-column in place (zero heap alloc).
    for col in 0..n {
        let mut col_out = [0.0_f64; K];
        for r in 0..K {
            let mut sum = 0.0;
            for m in 0..K {
                sum += u[m][r] * t.get(i + m, col);
            }
            col_out[r] = sum;
        }
        for r in 0..K {
            t.set(i + r, col, col_out[r]);
        }
    }
    // T <- T U on cols i..i+K and Q <- Q U on cols i..i+K
    for mat in [t, q] {
        for r in 0..n {
            let row = mat.row_mut(r);
            let mut col_tmp = [0.0_f64; K];
            for c in 0..K {
                let mut sum = 0.0;
                for m in 0..K {
                    sum += row[i + m] * u[m][c];
                }
                col_tmp[c] = sum;
            }
            row[i..i + K].copy_from_slice(&col_tmp);
        }
    }
}

/// Swaps adjacent 1x1 real Schur diagonal blocks `(i, i+1)` using a single Givens rotation.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates row i/i+1 and column i/i+1 across Schur matrices"
)]
pub(super) fn swap_1x1_schur(q: &mut DenseSq, t: &mut DenseSq, i: usize) -> bool {
    let n = t.dim();
    let d = t.get(i + 1, i + 1) - t.get(i, i);
    let b = t.get(i, i + 1);
    let rho = b.hypot(d);
    if rho <= 1.0e-30 {
        return false;
    }
    // Givens G = [[c, -s], [s, c]] on indices (i, i+1) with vector (b, d)
    let c = b / rho;
    let s = d / rho;

    // T <- G^T T on rows i, i+1
    for col in 0..n {
        let t0 = t.get(i, col);
        let t1 = t.get(i + 1, col);
        t.set(i, col, c * t0 + s * t1);
        t.set(i + 1, col, -s * t0 + c * t1);
    }
    // T <- T G on cols i, i+1
    for r in 0..n {
        let row = t.row_mut(r);
        let t0 = row[i];
        let t1 = row[i + 1];
        row[i] = c * t0 + s * t1;
        row[i + 1] = -s * t0 + c * t1;
    }
    t.set(i + 1, i, 0.0);
    for r in 0..n {
        let row = q.row_mut(r);
        let q0 = row[i];
        let q1 = row[i + 1];
        row[i] = c * q0 + s * q1;
        row[i + 1] = -s * q0 + c * q1;
    }
    true
}

/// Swaps an adjacent 2x2 Schur block at `(i, i+1)` with a 1x1 block at `i+2`.
#[allow(
    clippy::needless_range_loop,
    reason = "Sylvester system and Schur block swap operate over coupled matrix indices"
)]
pub(super) fn swap_2x2_1x1_schur(q: &mut DenseSq, t: &mut DenseSq, i: usize) -> bool {
    let n = t.dim();
    let a00 = t.get(i, i);
    let a01 = t.get(i, i + 1);
    let a10 = t.get(i + 1, i);
    let a11 = t.get(i + 1, i + 1);
    let lam = t.get(i + 2, i + 2);

    let d00 = a00 - lam;
    let d11 = a11 - lam;
    let det = d00 * d11 - a01 * a10;
    if det.abs() <= 1.0e-30 {
        return false;
    }
    let r0 = -t.get(i, i + 2);
    let r1 = -t.get(i + 1, i + 2);
    let x0 = (d11 * r0 - a01 * r1) / det;
    let x1 = (-a10 * r0 + d00 * r1) / det;

    let vnorm = (x0 * x0 + x1 * x1 + 1.0).sqrt();
    let mut w = [x0 / vnorm, x1 / vnorm, 1.0 / vnorm];
    let sgn = if w[0] >= 0.0 { 1.0 } else { -1.0 };
    w[0] += sgn;
    let w_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if w_sq <= 1.0e-30 {
        return false;
    }
    let tau = 2.0 / w_sq;

    for col in i..n {
        let d =
            w[0] * t.get(i, col) + w[1] * t.get(i + 1, col) + w[2] * t.get(i + 2, col);
        let sc = tau * d;
        *t.get_mut(i, col) -= sc * w[0];
        *t.get_mut(i + 1, col) -= sc * w[1];
        *t.get_mut(i + 2, col) -= sc * w[2];
    }
    let hi_row = (i + 3).min(n);
    for r in 0..hi_row {
        let row = t.row_mut(r);
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        let sc = tau * d;
        row[i] -= sc * w[0];
        row[i + 1] -= sc * w[1];
        row[i + 2] -= sc * w[2];
    }
    for r in 0..n {
        let row = q.row_mut(r);
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        let sc = tau * d;
        row[i] -= sc * w[0];
        row[i + 1] -= sc * w[1];
        row[i + 2] -= sc * w[2];
    }
    t.set(i + 1, i, 0.0);
    t.set(i + 2, i, 0.0);
    true
}

/// Swaps an adjacent 1x1 Schur block at `i` with a 2x2 block at `(i+1, i+2)`.
pub(super) fn swap_1x1_2x2_schur(q: &mut DenseSq, t: &mut DenseSq, i: usize) -> bool {
    let a = t.get(i, i);
    let b00 = t.get(i + 1, i + 1);
    let b01 = t.get(i + 1, i + 2);
    let b10 = t.get(i + 2, i + 1);
    let b11 = t.get(i + 2, i + 2);
    let c0 = t.get(i, i + 1);
    let c1 = t.get(i, i + 2);

    let Some(x) = solve_dense_fixed([[b00 - a, b10], [b01, b11 - a]], [c0, c1]) else {
        return false;
    };
    let Some(u) = orthogonal_basis_from_2_cols(&[x[0], 1.0, 0.0], &[x[1], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t.set(i + 2, i, 0.0);
    t.set(i + 2, i + 1, 0.0);
    true
}

/// Swaps an adjacent pair of 2x2 Schur blocks at `(i, i+1)` and `(i+2, i+3)`.
pub(super) fn swap_2x2_2x2_schur(q: &mut DenseSq, t: &mut DenseSq, i: usize) -> bool {
    let a00 = t.get(i, i);
    let a01 = t.get(i, i + 1);
    let a10 = t.get(i + 1, i);
    let a11 = t.get(i + 1, i + 1);
    let b00 = t.get(i + 2, i + 2);
    let b01 = t.get(i + 2, i + 3);
    let b10 = t.get(i + 3, i + 2);
    let b11 = t.get(i + 3, i + 3);
    let c00 = t.get(i, i + 2);
    let c01 = t.get(i, i + 3);
    let c10 = t.get(i + 1, i + 2);
    let c11 = t.get(i + 1, i + 3);

    let sys = [
        [b00 - a00, b10, -a01, 0.0],
        [b01, b11 - a00, 0.0, -a01],
        [-a10, 0.0, b00 - a11, b10],
        [0.0, -a10, b01, b11 - a11],
    ];
    let Some(x) = solve_dense_fixed(sys, [c00, c01, c10, c11]) else {
        return false;
    };
    let Some(u) =
        orthogonal_basis_from_2_cols(&[x[0], x[2], 1.0, 0.0], &[x[1], x[3], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t.set(i + 2, i, 0.0);
    t.set(i + 2, i + 1, 0.0);
    t.set(i + 3, i, 0.0);
    t.set(i + 3, i + 1, 0.0);
    true
}

/// Bubble-sorts real Schur `1x1` and `2x2` blocks in descending order of real eigenvalue part.
pub(super) fn sort_schur_descending(q: &mut DenseSq, t: &mut DenseSq) {
    let n = t.dim();
    if n < 2 {
        return;
    }
    let t_norm = schur_frobenius_norm(t);
    for _pass in 0..n {
        let mut any_swapped = false;
        let mut i = 0usize;
        while i + 1 < n {
            let (sz1, s1) = schur_block_score(t, i, t_norm);
            let next = i + sz1;
            if next >= n {
                break;
            }
            let (sz2, s2) = schur_block_score(t, next, t_norm);
            let mut did_swap = false;
            if s2 > s1 {
                did_swap = match (sz1, sz2) {
                    (1, 1) => swap_1x1_schur(q, t, i),
                    (2, 1) => swap_2x2_1x1_schur(q, t, i),
                    (1, 2) => swap_1x1_2x2_schur(q, t, i),
                    (2, 2) => swap_2x2_2x2_schur(q, t, i),
                    _ => false,
                };
                if did_swap {
                    any_swapped = true;
                }
            }
            if did_swap {
                i += sz2;
            } else {
                i += sz1;
            }
        }
        if !any_swapped {
            break;
        }
    }
}

/// Computes right eigenvector `y` of upper quasi-triangular `T[0..=idx, 0..=idx]` for `T[idx, idx]`.
pub(super) fn upper_schur_eigenvector(t: &DenseSq, idx: usize, t_norm: f64) -> Vec<f64> {
    let lam = t.get(idx, idx);
    let mut y = vec![0.0_f64; idx + 1];
    y[idx] = 1.0;
    let pivot_tol = 1.0e-12 * t_norm.max(1.0);
    let mut r = idx;
    while r > 0 {
        let hi = r - 1;
        if hi >= 1 && is_subdiag_nonzero(t, hi - 1, t_norm) {
            let row_lo = t.row(hi - 1);
            let row_hi = t.row(hi);
            let mut rhs0 = 0.0;
            let mut rhs1 = 0.0;
            for c in (hi + 1)..=idx {
                rhs0 -= row_lo[c] * y[c];
                rhs1 -= row_hi[c] * y[c];
            }
            let d00 = row_lo[hi - 1] - lam;
            let a01 = row_lo[hi];
            let a10 = row_hi[hi - 1];
            let d11 = row_hi[hi] - lam;
            let det = d00 * d11 - a01 * a10;
            if det.abs() <= pivot_tol * pivot_tol && rhs0.hypot(rhs1) <= 10.0 * pivot_tol
            {
                y[hi - 1] = 0.0;
                y[hi] = 0.0;
            } else {
                let safe_det = if det.abs() > 1.0e-24 {
                    det
                } else if det >= 0.0 {
                    1.0e-24
                } else {
                    -1.0e-24
                };
                y[hi - 1] = (d11 * rhs0 - a01 * rhs1) / safe_det;
                y[hi] = (-a10 * rhs0 + d00 * rhs1) / safe_det;
            }
            r -= 2;
        } else {
            let row_hi = t.row(hi);
            let mut rhs = 0.0;
            for c in (hi + 1)..=idx {
                rhs -= row_hi[c] * y[c];
            }
            let diag = row_hi[hi] - lam;
            if diag.abs() <= pivot_tol {
                // Degenerate / nearly invariant mode: nullspace component orthogonal to y[idx] = 1
                y[hi] = 0.0;
            } else {
                y[hi] = rhs / diag;
            }
            r -= 1;
        }
    }
    y
}
