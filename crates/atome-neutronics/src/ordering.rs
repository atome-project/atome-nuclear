// SPDX-License-Identifier: MIT

//! Bandwidth-reducing cell reorderings for `SP3` / `CSR` operators.
//!
//! Reuses the George-Liu Reverse Cuthill-McKee ordering in `crate::envelope` and
//! validates every permutation pair through Creusot-verified
//! `atome_kernel::perm::invert_permutation` before gathering matrix rows or vectors.

use atome_data::Bsr2x2MatrixF64;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::perm::invert_permutation;

use crate::NeutronicsError;
use crate::envelope::reverse_cuthill_mckee;

// - functions section                                                                - //

#[inline]
fn idx_to_u32(v: usize) -> Result<u32, NeutronicsError> {
    u32::try_from(v)
        .map_err(|_| NeutronicsError::InvalidInput(format!("index overflows u32: {v}")))
}

/// Computes a deterministic Reverse Cuthill-McKee permutation `perm[new] = old`
/// over a square CSR sparsity pattern (`n` nodes).
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `indptr.len() != n + 1` or any
/// column index exceeds `n`.
pub fn rcm_permutation(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
) -> Result<Vec<u32>, NeutronicsError> {
    if indptr.len() != n.saturating_add(1) {
        return Err(NeutronicsError::InvalidInput(format!(
            "rcm_permutation: indptr len {} != n + 1 ({})",
            indptr.len(),
            n.saturating_add(1)
        )));
    }
    let last_ptr = u32_to_usize(indptr[n]);
    if last_ptr > indices.len() {
        return Err(NeutronicsError::InvalidInput(
            "rcm_permutation: indptr end exceeds indices len".to_owned(),
        ));
    }
    if indices[..last_ptr]
        .iter()
        .any(|&c| u32_to_usize(c) >= n)
    {
        return Err(NeutronicsError::InvalidInput(
            "rcm_permutation: column index out of bounds".to_owned(),
        ));
    }
    let perm_usize = reverse_cuthill_mckee(n, indptr, indices);
    let _inv = invert_permutation(&perm_usize)?;
    perm_usize.into_iter().map(idx_to_u32).collect()
}

/// Computes the half-bandwidth `max |i - j|` across all nonzero entries of a CSR graph.
#[must_use]
pub fn matrix_bandwidth(n: usize, indptr: &[u32], indices: &[u32]) -> usize {
    if indptr.len() != n.saturating_add(1) {
        return 0;
    }
    let mut bw = 0_usize;
    for row in 0..n {
        let (s, e) = csr_row_range(indptr, row);
        for &col_u32 in &indices[s..e] {
            let col = u32_to_usize(col_u32);
            bw = bw.max(row.abs_diff(col));
        }
    }
    bw
}

/// Symmetrically permutes a `2x2` block-CSR matrix into `P * A * P^T` where
/// `perm[new] = old`, keeping column indices strictly sorted ascending per row.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `perm` is not a valid bijection
/// of `0..mat.n_cells`.
pub fn permute_bsr2x2(
    mat: &Bsr2x2MatrixF64,
    perm: &[u32],
) -> Result<Bsr2x2MatrixF64, NeutronicsError> {
    let n = u32_to_usize(mat.n_cells);
    if perm.len() != n {
        return Err(NeutronicsError::InvalidInput(format!(
            "permute_bsr2x2: perm len {} != n_cells ({n})",
            perm.len()
        )));
    }
    let perm_usize: Vec<usize> = perm.iter().copied().map(u32_to_usize).collect();
    let inv = invert_permutation(&perm_usize)?;

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0_u32);
    let mut indices = Vec::with_capacity(mat.indices.len());
    let mut blocks = Vec::with_capacity(mat.blocks.len());
    let mut row_entries: Vec<(u32, [f64; 4])> = Vec::with_capacity(16);

    for &old_r in &perm_usize {
        row_entries.clear();
        let (s, e) = csr_row_range(&mat.indptr, old_r);
        for (&old_c_u32, &blk) in mat.indices[s..e].iter().zip(&mat.blocks[s..e]) {
            let old_c = u32_to_usize(old_c_u32);
            let new_c = usize_to_u32(inv[old_c])?;
            row_entries.push((new_c, blk));
        }
        row_entries.sort_by_key(|&(col, _)| col);
        for (col, blk) in row_entries.drain(..) {
            indices.push(col);
            blocks.push(blk);
        }
        indptr.push(usize_to_u32(indices.len())?);
    }

    Ok(Bsr2x2MatrixF64 {
        n_cells: mat.n_cells,
        indptr,
        indices,
        blocks,
    })
}

/// Permutes a 2-component cell vector into `out[new] = x[perm[new]]`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on length mismatch or out-of-range index.
pub fn permute_vec_2(x: &[f64], perm: &[u32]) -> Result<Vec<f64>, NeutronicsError> {
    let n = perm.len();
    if x.len() != n.saturating_mul(2) {
        return Err(NeutronicsError::InvalidInput(format!(
            "permute_vec_2: x len {} != 2 * perm len ({})",
            x.len(),
            n.saturating_mul(2)
        )));
    }
    let mut out = vec![0.0_f64; x.len()];
    for (new_i, &old_u32) in perm.iter().enumerate() {
        let old_i = u32_to_usize(old_u32);
        if old_i >= n {
            return Err(NeutronicsError::InvalidInput(
                "permute_vec_2: permutation index out of bounds".to_owned(),
            ));
        }
        out[2 * new_i] = x[2 * old_i];
        out[2 * new_i + 1] = x[2 * old_i + 1];
    }
    Ok(out)
}

/// Unpermutes a 2-component cell vector back into original numbering `out[perm[new]] = y[new]`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `perm` is invalid or lengths mismatch.
pub fn unpermute_vec_2(y: &[f64], perm: &[u32]) -> Result<Vec<f64>, NeutronicsError> {
    let n = perm.len();
    if y.len() != n.saturating_mul(2) {
        return Err(NeutronicsError::InvalidInput(format!(
            "unpermute_vec_2: y len {} != 2 * perm len ({})",
            y.len(),
            n.saturating_mul(2)
        )));
    }
    let perm_usize: Vec<usize> = perm.iter().copied().map(u32_to_usize).collect();
    let _inv = invert_permutation(&perm_usize)?;
    let mut out = vec![0.0_f64; y.len()];
    for (new_i, &old_i) in perm_usize.iter().enumerate() {
        out[2 * old_i] = y[2 * new_i];
        out[2 * old_i + 1] = y[2 * new_i + 1];
    }
    Ok(out)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::{
        matrix_bandwidth, permute_bsr2x2, permute_vec_2, rcm_permutation,
        unpermute_vec_2,
    };
    use crate::krylov::{
        Block2x2Precond, PrecondKind, solve_sp3_pcg_precond, sp3_matvec,
    };
    use atome_data::Bsr2x2MatrixF64;
    use atome_kernel::cast::usize_to_u32;

    fn build_permuted_grid_bsr(nx: usize, ny: usize, nz: usize) -> Bsr2x2MatrixF64 {
        let n = nx * ny * nz;
        // Scramble natural ordering with a bijection (gcd(7, n) or modular twist).
        let mut scramble: Vec<usize> = (0..n).collect();
        scramble.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761_usize)) ^ 0x5A5A_usize);
        let mut inv_s = vec![0_usize; n];
        for (new_i, &old_i) in scramble.iter().enumerate() {
            inv_s[old_i] = new_i;
        }
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_u32);
        let mut indices = Vec::new();
        let mut blocks = Vec::new();
        let mut entries = Vec::with_capacity(7);
        for (new_r, &old_r) in scramble.iter().enumerate() {
            entries.clear();
            let ix = old_r % nx;
            let iy = (old_r / nx) % ny;
            let iz = old_r / (nx * ny);
            entries.push((new_r, [8.0, 0.25, 0.25, 9.0]));
            let mut add = |nx_i: usize, ny_i: usize, nz_i: usize| {
                let nb_old = (nz_i * ny + ny_i) * nx + nx_i;
                entries.push((inv_s[nb_old], [-0.5, 0.0, 0.0, -0.4]));
            };
            if ix > 0 {
                add(ix - 1, iy, iz);
            }
            if ix + 1 < nx {
                add(ix + 1, iy, iz);
            }
            if iy > 0 {
                add(ix, iy - 1, iz);
            }
            if iy + 1 < ny {
                add(ix, iy + 1, iz);
            }
            if iz > 0 {
                add(ix, iy, iz - 1);
            }
            if iz + 1 < nz {
                add(ix, iy, iz + 1);
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, b) in entries.drain(..) {
                indices.push(usize_to_u32(c).expect("u32 col"));
                blocks.push(b);
            }
            indptr.push(usize_to_u32(indices.len()).expect("u32 ptr"));
        }
        Bsr2x2MatrixF64 {
            n_cells: usize_to_u32(n).expect("u32 n"),
            indptr,
            indices,
            blocks,
        }
    }

    #[test]
    fn rcm_reduces_bandwidth_and_preserves_spmv_and_pcg() {
        let mat = build_permuted_grid_bsr(5, 5, 5);
        let n = 125_usize;
        let bw_orig = matrix_bandwidth(n, &mat.indptr, &mat.indices);
        let perm = rcm_permutation(n, &mat.indptr, &mat.indices).expect("rcm ok");
        let pmat = permute_bsr2x2(&mat, &perm).expect("permute ok");
        let bw_rcm = matrix_bandwidth(n, &pmat.indptr, &pmat.indices);
        assert!(
            bw_rcm < bw_orig,
            "expected RCM bandwidth {bw_rcm} < original {bw_orig}"
        );

        let rhs: Vec<f64> = (0..(2 * n))
            .map(|i| 1.0 + 0.01 * f64::from(usize_to_u32(i).expect("i")))
            .collect();
        let mut y_orig = vec![0.0_f64; 2 * n];
        sp3_matvec(&mat, &rhs, &mut y_orig);
        let prhs = permute_vec_2(&rhs, &perm).expect("perm rhs");
        let mut py = vec![0.0_f64; 2 * n];
        sp3_matvec(&pmat, &prhs, &mut py);
        let y_back = unpermute_vec_2(&py, &perm).expect("unperm y");
        for (a, b) in y_orig.iter().zip(&y_back) {
            assert!((a - b).abs() < 1.0e-13, "spmv mismatch: {a} vs {b}");
        }

        let p_orig =
            Block2x2Precond::build(&mat, PrecondKind::BlockJacobi).expect("orig prec");
        let p_rcm =
            Block2x2Precond::build(&pmat, PrecondKind::BlockJacobi).expect("rcm prec");
        let (x_orig, _) =
            solve_sp3_pcg_precond(&mat, &p_orig, &rhs, None, 1.0e-13, 200)
                .expect("orig pcg");
        let (px, _) =
            solve_sp3_pcg_precond(&pmat, &p_rcm, &prhs, None, 1.0e-13, 200)
                .expect("rcm pcg");
        let x_back = unpermute_vec_2(&px, &perm).expect("unperm x");
        for (a, b) in x_orig.iter().zip(&x_back) {
            assert!((a - b).abs() < 1.0e-12, "pcg mismatch: {a} vs {b}");
        }
    }
}
