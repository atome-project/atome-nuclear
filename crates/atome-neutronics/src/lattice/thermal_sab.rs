// SPDX-License-Identifier: MIT

//! Bound thermal scattering `S(alpha, beta)` multigroup transfer lookup and Maxwellian
//! detailed-balance verification against Schema `3.0.0` [`ThermalScatteringTable`] data.

use atome_data::{CsrMatrixF64, ThermalScatteringTable};

use crate::error::NeutronicsError;

// - constants section                                                                - //

/// Boltzmann constant `k_B` in `eV / K`.
const K_BOLTZMANN_EV_PER_K: f64 = 8.617_333_262e-5;

// - functions section                                                                - //

/// Resolves the temperature-interpolated `P0` thermal scattering matrix (including
/// upscatter `dst < src`) from `table` at moderator temperature `temp_k`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if temperature is invalid.
pub fn resolve_thermal_scatter_p0(
    table: &ThermalScatteringTable,
    temp_k: f64,
) -> Result<CsrMatrixF64, NeutronicsError> {
    table
        .interp_l0_at_temp(temp_k)
        .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))
}

/// Resolves the temperature-interpolated `P1` thermal scattering matrix from `table` at
/// moderator temperature `temp_k`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if temperature is invalid.
pub fn resolve_thermal_scatter_p1(
    table: &ThermalScatteringTable,
    temp_k: f64,
) -> Result<CsrMatrixF64, NeutronicsError> {
    table
        .interp_l1_at_temp(temp_k)
        .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))
}

/// Computes the maximum relative Maxwellian detailed-balance residual
/// `|phi_M(src) * S_0(dst, src) - phi_M(dst) * S_0(src, dst)| / max` over off-diagonal
/// thermal group pairs below `e_max_ev`.
#[must_use]
pub fn max_detailed_balance_residual(
    p0: &CsrMatrixF64,
    bounds_ev: &[f64],
    temp_k: f64,
    e_max_ev: f64,
) -> f64 {
    if bounds_ev.len() < 2 || temp_k <= 0.0 {
        return 0.0;
    }
    let g = bounds_ev.len() - 1;
    let kt = (K_BOLTZMANN_EV_PER_K * temp_k).max(1.0e-12);
    let phi: Vec<f64> = (0..g)
        .map(|grp| {
            let e_hi = bounds_ev[grp];
            let e_lo = bounds_ev[grp + 1];
            let e_mid = f64::midpoint(e_hi, e_lo);
            let x = e_mid / kt;
            if x > 700.0 {
                0.0
            } else {
                (e_hi - e_lo) * e_mid * (-x).exp()
            }
        })
        .collect();
    let mut max_err = 0.0_f64;
    for src in 0..g {
        if bounds_ev[src] <= e_max_ev && phi[src] > 1.0e-300 {
            for dst in 0..src {
                if bounds_ev[dst] <= e_max_ev && phi[dst] > 1.0e-300 {
                    let fwd = phi[src] * p0.entry(dst, src);
                    let rev = phi[dst] * p0.entry(src, dst);
                    let scale = fwd.abs().max(rev.abs());
                    if scale > 1.0e-300 {
                        max_err = max_err.max((fwd - rev).abs() / scale);
                    }
                }
            }
        }
    }
    max_err
}
