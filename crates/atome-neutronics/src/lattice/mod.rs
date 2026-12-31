// SPDX-License-Identifier: MIT

//! Thermal lattice physics: Sauer/Carlvik Dancoff escape equivalence, 2D annular Tone
//! collision probabilities, multi-nuclide subgroup mutual interference, `Gd2O3`
//! onion-ring specifications, bound `S(alpha, beta)` thermal upscatter lookup, and
//! parameterized branch-table generation (`BranchTable`).

pub mod branch_table;
pub mod dancoff;
pub mod subgroup;
pub mod thermal_sab;

pub use branch_table::{AssemblyDepletionDriver, BranchTableGenerator};
pub use dancoff::{
    carlvik_sigma_e, carlvik_two_term, sauer_dancoff_hex, sauer_dancoff_square,
};
pub use subgroup::{
    AnnularCpResult, GdOnionRingSpec, PinRingSpec, SubgroupBand, ToneShieldingResult,
    annular_collision_probabilities, equal_area_radii, eval_mutual_shielding_2,
    solve_tone_pincell,
};
pub use thermal_sab::{
    max_detailed_balance_residual, resolve_thermal_scatter_p0, resolve_thermal_scatter_p1,
};
