// SPDX-License-Identifier: MIT

//! Multi-cycle burnup, refueling/shuffling, and decay-heat cooling engine.
//!
//! Integrates arbitrary `150–300+`-nuclide canonical `C9` Bateman chains across ordered sequences
//! of [`CycleOperation`]s (`Irradiation`, `Cooling`, `RefuelShuffle`) using sparse `CRAM-16` with
//! a precomputed [`SymbolicOrdering`] reused across all assemblies, substeps, and cycles.
//!
//! Formal kernel contracts enforced on every run:
//! - **`C55`** ([`validate_shuffle_map`]): every refueling shuffle loads either fresh fuel
//!   ([`FRESH_FUEL_SLOT`]) or a unique prior assembly slot `< n_assemblies` (no duplicates, no OOB).
//! - **`C56`** ([`validate_isotope_chain_dims`], [`check_isotope_mass_balance_f64`]): mass numbers
//!   satisfy `1 <= A_i <= 300`, and relative nucleon conservation error is verified `<= tol_rel`.
//!
//! For pure decay (`flux == 0`), [`check_isotope_mass_balance_f64`] checks the `N`-nuclide
//! inventory directly. For irradiation steps (`flux > 0`) containing neutron capture or
//! prompt-neutron-emitting fission, [`MultiCycleDriver`] integrates two non-negative Metzler
//! nucleon-exchange accumulators (`N_in`, `N_out` with `A = 1`) jointly in the same `CRAM-16`
//! solve and verifies the exact open-system baryon balance via [`check_isotope_mass_balance_f64`].
//!
//! # Examples
//!
//! ```
//! use atome_depletion::{
//!     CycleOperation, DEFAULT_ASSEMBLY_VOLUME_CM3, DEFAULT_MASS_BALANCE_TOL_REL,
//!     FuelBatchInventory, MultiCycleDriver, MultiCycleSchedule,
//!     build_reference_180_nuclide_chain, build_reference_fresh_fuel_inventory,
//! };
//!
//! let chain = build_reference_180_nuclide_chain()?;
//! let fresh = build_reference_fresh_fuel_inventory(&chain);
//! let mut inv = FuelBatchInventory::new(&chain, vec![fresh], DEFAULT_ASSEMBLY_VOLUME_CM3)?;
//! let driver = MultiCycleDriver::new(chain, DEFAULT_MASS_BALANCE_TOL_REL)?;
//! let sched = MultiCycleSchedule::new(vec![CycleOperation::Cooling {
//!     dt_s: 86_400.0,
//!     n_substeps: 1,
//! }]);
//! let report = driver.run(&mut inv, &sched)?;
//! assert!(report.max_mass_balance_err < 1.0e-10);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::time::{Duration, Instant};

use atome_data::CsrMatrixF64;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_nuclear_kernel::bateman::validate_bateman_csr;
use atome_nuclear_kernel::multicycle::{
    FRESH_FUEL_SLOT, check_isotope_mass_balance_f64, validate_isotope_chain_dims,
    validate_shuffle_map,
};
use rayon::prelude::*;

use crate::DepletionError;
use crate::bateman::BARN_TO_CM2;
use crate::c64::C64;
use crate::coupling::combine_bateman_csr;
use crate::cram::{
    CramConfig, CramFactorizedStep, CramForm, CramOrder, canonicalize_bateman_csr,
};
use crate::metrics::{AVOGADRO_MOL_INV, specific_burnup_gwd_per_thm};
use crate::sparse_lu::{CscMatrixC64, SymbolicOrdering, TemplateRefacWork};

// - constants section                                                                - //

/// Default relative nucleon mass-balance tolerance enforced via `C56`.
pub const DEFAULT_MASS_BALANCE_TOL_REL: f64 = 1.0e-10;

/// Exact 2019 SI energy conversion factor `1 MeV = 1.602_176_634e-13 J`.
pub const JOULE_PER_MEV: f64 = 1.602_176_634e-13;

/// Number density conversion `1 atom/(b*cm) = 1e24 atoms/cm^3`.
pub const ATOMS_PER_CM3_PER_BARN_CM: f64 = 1.0e24;

/// Minimum atomic number `Z` counted as heavy metal (`Th`, `U`, `Np`, `Pu`, `Am`, `Cm`, ...).
pub const HEAVY_METAL_MIN_Z: u8 = 90;

/// Number of nuclides in the standalone chain returned by [`build_reference_180_nuclide_chain`].
pub const REFERENCE_CHAIN_NUCLIDES: usize = 180;

/// Default assembly fuel volume `[cm^3]` (`~17x17` PWR active fuel stack scale).
pub const DEFAULT_ASSEMBLY_VOLUME_CM3: f64 = 1.0e5;

/// Natural logarithm of 2 used to convert half-lives into decay constants.
const LN_2: f64 = std::f64::consts::LN_2;

/// Seconds per Julian day (`86_400 s`).
const SECONDS_PER_DAY: f64 = 86_400.0;

/// Seconds per standard year (`365.25 d`).
const SECONDS_PER_YEAR: f64 = 365.25 * SECONDS_PER_DAY;

// - enumerations section                                                             - //

/// One operational phase in a [`MultiCycleSchedule`].
#[derive(Clone, Debug, PartialEq)]
pub enum CycleOperation {
    /// Irradiation step over `dt_s` seconds with per-assembly thermal power `[MW]` and scalar
    /// neutron flux `[n/(cm^2*s)]`, subdivided into `n_substeps >= 1` internal CRAM substeps.
    Irradiation {
        /// Total irradiation duration `[s]` (`> 0.0`).
        dt_s: f64,
        /// Per-assembly thermal power `[MW]` (length `n_assemblies`, all finite and `>= 0.0`).
        power_mw_per_assembly: Vec<f64>,
        /// Per-assembly scalar neutron flux `[n/(cm^2*s)]` (length `n_assemblies`, finite `>= 0.0`).
        flux_level: Vec<f64>,
        /// Internal CRAM substep count (`>= 1`).
        n_substeps: usize,
    },
    /// Zero-flux cooling/decay step over `dt_s` seconds subdivided into `n_substeps >= 1`
    /// internal CRAM substeps.
    Cooling {
        /// Total cooling duration `[s]` (`> 0.0`).
        dt_s: f64,
        /// Internal CRAM substep count (`>= 1`).
        n_substeps: usize,
    },
    /// Refueling and core shuffling operation validated via `C55` [`validate_shuffle_map`].
    ///
    /// For each destination slot `d`, `source_slots[d] == FRESH_FUEL_SLOT` loads a copy of
    /// `fresh_inventory` (resetting burnup/fluence), while any other `src < n_assemblies` moves
    /// prior assembly `src` into slot `d`. Unreferenced prior assemblies are discharged.
    RefuelShuffle {
        /// Source assembly index per destination slot, or [`FRESH_FUEL_SLOT`] for fresh fuel.
        source_slots: Vec<u32>,
        /// Fresh-fuel nuclide density vector `[atom/(b*cm)]` (length `n_nuclides`).
        fresh_inventory: Vec<f64>,
    },
}

/// Label identifying which kind of [`CycleOperation`] produced a [`StepSummary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    /// Active power irradiation step.
    Irradiation,
    /// Zero-flux radioactive decay / spent-fuel cooling step.
    Cooling,
    /// Refueling and assembly shuffling step.
    RefuelShuffle,
}

// - structures section                                                               - //

/// Standalone multi-nuclide Bateman chain (`150–300+` nuclides) with flux-independent decay
/// operator `A_decay [1/s]` and per-unit-flux reaction operator `A_rx [cm^2]`.
#[derive(Clone, Debug)]
pub struct MultiCycleChain {
    /// Nuclide labels (length `n_nuclides`).
    pub names: Vec<String>,
    /// Atomic numbers `Z_i` used to identify heavy metal (`Z >= 90`).
    pub atomic_numbers: Vec<u8>,
    /// Mass numbers `A_i in 1..=300` (validated by `C56`).
    pub mass_numbers: Vec<u16>,
    /// Atomic masses `[amu]` (all finite and `> 0.0`).
    pub atomic_masses_amu: Vec<f64>,
    /// Total radioactive decay constants `lambda_i [1/s]`.
    pub decay_constants_s_inv: Vec<f64>,
    /// Mean recoverable decay energy per disintegration `[MeV]`.
    pub decay_energy_mev: Vec<f64>,
    /// Canonical `C9` sparse decay matrix `A_decay [1/s]`.
    pub decay_csr: CsrMatrixF64,
    /// Canonical `C9` sparse reaction matrix per unit flux `A_rx [cm^2]` (`A = A_decay + phi * A_rx`).
    pub rx_per_flux_csr: CsrMatrixF64,
}

impl MultiCycleChain {
    // functions
    /// Number of tracked nuclides in this chain.
    #[must_use]
    pub fn n_nuclides(&self) -> usize {
        self.mass_numbers.len()
    }

    /// Validates chain dimensions, `C56` mass numbers, finite physical arrays, and `C9` CSR
    /// canonicalization on both `decay_csr` and `rx_per_flux_csr`.
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] if any invariant fails.
    pub fn validate(&self) -> Result<(), DepletionError> {
        let n = self.mass_numbers.len();
        if !validate_isotope_chain_dims(n, &self.mass_numbers) {
            return Err(DepletionError::InvalidInput(format!(
                "chain failed C56 validate_isotope_chain_dims (n_nuclides={n})"
            )));
        }
        if self.names.len() != n
            || self.atomic_numbers.len() != n
            || self.atomic_masses_amu.len() != n
            || self.decay_constants_s_inv.len() != n
            || self.decay_energy_mev.len() != n
        {
            return Err(DepletionError::InvalidInput(
                "MultiCycleChain metadata array lengths do not match n_nuclides"
                    .to_string(),
            ));
        }
        for i in 0..n {
            if !self.atomic_masses_amu[i].is_finite() || self.atomic_masses_amu[i] <= 0.0
            {
                return Err(DepletionError::InvalidInput(format!(
                    "nuclide {} atomic mass must be finite and > 0",
                    self.names[i]
                )));
            }
            if !self.decay_constants_s_inv[i].is_finite()
                || self.decay_constants_s_inv[i] < 0.0
            {
                return Err(DepletionError::InvalidInput(format!(
                    "nuclide {} decay constant must be finite and >= 0",
                    self.names[i]
                )));
            }
            if !self.decay_energy_mev[i].is_finite() || self.decay_energy_mev[i] < 0.0 {
                return Err(DepletionError::InvalidInput(format!(
                    "nuclide {} decay energy must be finite and >= 0",
                    self.names[i]
                )));
            }
        }
        validate_square_canonical_csr(&self.decay_csr, n, "decay_csr")?;
        validate_square_canonical_csr(&self.rx_per_flux_csr, n, "rx_per_flux_csr")?;
        Ok(())
    }

    /// Computes `max_j (|sum_i A_i * A_{decay,ij}| / max(A_j * |A_{decay,jj}|, 1e-300))`
    /// quantifying nucleon conservation of the pure decay matrix.
    #[must_use]
    pub fn nucleon_column_balance_decay(&self) -> f64 {
        let n = self.n_nuclides();
        let mut weighted_col_sum = vec![0.0_f64; n];
        let mut diag_scale = vec![0.0_f64; n];
        for r in 0..n {
            let a_r = f64::from(self.mass_numbers[r]);
            let (start, end) = csr_row_range(&self.decay_csr.indptr, r);
            for k in start..end {
                let c = u32_to_usize(self.decay_csr.indices[k]);
                let val = self.decay_csr.values[k];
                weighted_col_sum[c] += a_r * val;
                if c == r {
                    diag_scale[c] = (a_r * val).abs();
                }
            }
        }
        weighted_col_sum
            .iter()
            .zip(diag_scale.iter())
            .map(|(&cs, &ds)| cs.abs() / ds.max(1.0e-300))
            .fold(0.0_f64, f64::max)
    }

    /// Evaluates decay heat `[W]` for one assembly of volume `volume_cm3` `[cm^3]` and nuclide
    /// densities `densities` `[atom/(b*cm)]`.
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] if lengths mismatch or inputs are invalid.
    pub fn decay_heat_w(
        &self,
        densities: &[f64],
        volume_cm3: f64,
    ) -> Result<f64, DepletionError> {
        let n = self.n_nuclides();
        if densities.len() != n || !volume_cm3.is_finite() || volume_cm3 < 0.0 {
            return Err(DepletionError::InvalidInput(
                "decay_heat_w: invalid density length or assembly volume".to_string(),
            ));
        }
        let mut total_w = 0.0_f64;
        for i in 0..n {
            let ni = densities[i];
            if !ni.is_finite() || ni < 0.0 {
                return Err(DepletionError::InvalidInput(format!(
                    "decay_heat_w: negative or non-finite density at nuclide {i}"
                )));
            }
            let atoms = ni * ATOMS_PER_CM3_PER_BARN_CM * volume_cm3;
            let activity_bq = atoms * self.decay_constants_s_inv[i];
            total_w += activity_bq * self.decay_energy_mev[i] * JOULE_PER_MEV;
        }
        Ok(total_w)
    }

    /// Computes heavy-metal mass `[kg]` (`Z >= 90`) for one assembly of volume `volume_cm3`.
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] if lengths mismatch or inputs are invalid.
    pub fn heavy_metal_mass_kg(
        &self,
        densities: &[f64],
        volume_cm3: f64,
    ) -> Result<f64, DepletionError> {
        let n = self.n_nuclides();
        if densities.len() != n || !volume_cm3.is_finite() || volume_cm3 < 0.0 {
            return Err(DepletionError::InvalidInput(
                "heavy_metal_mass_kg: invalid density length or assembly volume"
                    .to_string(),
            ));
        }
        let mut mass_kg = 0.0_f64;
        for i in 0..n {
            let ni = densities[i];
            if !ni.is_finite() || ni < 0.0 {
                return Err(DepletionError::InvalidInput(format!(
                    "heavy_metal_mass_kg: negative or non-finite density at nuclide {i}"
                )));
            }
            if self.atomic_numbers[i] >= HEAVY_METAL_MIN_Z {
                let atoms = ni * ATOMS_PER_CM3_PER_BARN_CM * volume_cm3;
                mass_kg +=
                    1.0e-3 * (atoms / AVOGADRO_MOL_INV) * self.atomic_masses_amu[i];
            }
        }
        Ok(mass_kg)
    }

    /// Forms the canonical Bateman matrix `A(phi) = A_decay + phi * A_rx` for scalar flux
    /// `flux_n_cm2_s [n/(cm^2*s)]`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if flux is negative/non-finite or CSR combination fails.
    pub fn combined_csr_for_flux(
        &self,
        flux_n_cm2_s: f64,
    ) -> Result<CsrMatrixF64, DepletionError> {
        if !flux_n_cm2_s.is_finite() || flux_n_cm2_s < 0.0 {
            return Err(DepletionError::InvalidInput(format!(
                "scalar flux must be finite and >= 0.0, got {flux_n_cm2_s}"
            )));
        }
        if flux_n_cm2_s <= 0.0 {
            return canonicalize_bateman_csr(&self.decay_csr);
        }
        combine_bateman_csr(&[
            (&self.decay_csr, 1.0),
            (&self.rx_per_flux_csr, flux_n_cm2_s),
        ])
    }
}

/// Per-assembly burnup and isotopic state tracked across cycles.
#[derive(Clone, Debug)]
pub struct FuelBatchInventory {
    n_assemblies: usize,
    n_nuclides: usize,
    /// Per-assembly fuel volume `[cm^3]`.
    pub assembly_volume_cm3: f64,
    /// Per-assembly nuclide densities `[n_assemblies][n_nuclides]` in `atom/(b*cm)`.
    pub densities: Vec<Vec<f64>>,
    /// Per-assembly cumulative specific burnup `[GWd/tHM]`.
    pub cumulative_burnup_gwd_thm: Vec<f64>,
    /// Per-assembly cumulative fast/total neutron fluence `[n/cm^2]`.
    pub cumulative_fluence_n_cm2: Vec<f64>,
    /// Initial heavy-metal mass `[kg]` of each currently loaded assembly.
    pub initial_hm_mass_kg: Vec<f64>,
    /// Number of irradiation steps each currently loaded assembly has experienced.
    pub cycle_counts: Vec<usize>,
    /// Chronological per-step audit history recorded during execution.
    pub history: Vec<StepSummary>,
}

impl FuelBatchInventory {
    // constructors
    /// Creates a new inventory from `initial_densities` (`n_assemblies x n_nuclides`) and
    /// uniform per-assembly fuel volume `assembly_volume_cm3` `[cm^3]`.
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] if dimensions mismatch, volume is invalid, or
    /// any density is negative or non-finite.
    pub fn new(
        chain: &MultiCycleChain,
        initial_densities: Vec<Vec<f64>>,
        assembly_volume_cm3: f64,
    ) -> Result<Self, DepletionError> {
        chain.validate()?;
        let n_assemblies = initial_densities.len();
        let n_nuclides = chain.n_nuclides();
        if n_assemblies == 0 || n_assemblies >= u32_to_usize(u32::MAX) {
            return Err(DepletionError::InvalidInput(
                "FuelBatchInventory requires 1 <= n_assemblies < u32::MAX".to_string(),
            ));
        }
        if !assembly_volume_cm3.is_finite() || assembly_volume_cm3 <= 0.0 {
            return Err(DepletionError::InvalidInput(
                "assembly_volume_cm3 must be finite and > 0.0".to_string(),
            ));
        }
        let mut initial_hm_mass_kg = Vec::with_capacity(n_assemblies);
        for (slot, dens) in initial_densities.iter().enumerate() {
            if dens.len() != n_nuclides {
                return Err(DepletionError::InvalidInput(format!(
                    "assembly {slot} density length {} != n_nuclides {n_nuclides}",
                    dens.len()
                )));
            }
            initial_hm_mass_kg
                .push(chain.heavy_metal_mass_kg(dens, assembly_volume_cm3)?);
        }
        Ok(Self {
            n_assemblies,
            n_nuclides,
            assembly_volume_cm3,
            densities: initial_densities,
            cumulative_burnup_gwd_thm: vec![0.0_f64; n_assemblies],
            cumulative_fluence_n_cm2: vec![0.0_f64; n_assemblies],
            initial_hm_mass_kg,
            cycle_counts: vec![0_usize; n_assemblies],
            history: Vec::new(),
        })
    }

    // functions
    /// Number of assembly slots in the batch/core.
    #[must_use]
    pub fn n_assemblies(&self) -> usize {
        self.n_assemblies
    }

    /// Number of tracked nuclides per assembly.
    #[must_use]
    pub fn n_nuclides(&self) -> usize {
        self.n_nuclides
    }

    /// Evaluates current decay heat `[W]` summed across all loaded assemblies.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if inventory densities are invalid.
    pub fn total_decay_heat_w(
        &self,
        chain: &MultiCycleChain,
    ) -> Result<f64, DepletionError> {
        let mut total = 0.0_f64;
        for dens in &self.densities {
            total += chain.decay_heat_w(dens, self.assembly_volume_cm3)?;
        }
        Ok(total)
    }

    /// Maximum cumulative burnup `[GWd/tHM]` among currently loaded assemblies.
    #[must_use]
    pub fn max_burnup_gwd_thm(&self) -> f64 {
        self.cumulative_burnup_gwd_thm
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
    }

    /// Mean cumulative burnup `[GWd/tHM]` across currently loaded assemblies.
    #[must_use]
    pub fn mean_burnup_gwd_thm(&self) -> f64 {
        if self.n_assemblies == 0 {
            return 0.0;
        }
        let sum: f64 = self.cumulative_burnup_gwd_thm.iter().sum();
        sum / usize_to_f64(self.n_assemblies)
    }
}

/// Ordered sequence of [`CycleOperation`]s representing a multi-cycle core history.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCycleSchedule {
    /// Ordered operational steps executed sequentially by [`MultiCycleDriver`].
    pub operations: Vec<CycleOperation>,
}

impl MultiCycleSchedule {
    // constructors
    /// Creates a new schedule from an ordered list of operations.
    #[must_use]
    pub fn new(operations: Vec<CycleOperation>) -> Self {
        Self { operations }
    }

    // functions
    /// Validates every operation against `(n_assemblies, n_nuclides)`, strictly enforcing
    /// `C55` [`validate_shuffle_map`] on all [`CycleOperation::RefuelShuffle`] steps.
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] on any invalid duration, substep count, array
    /// length, negative/non-finite value, or `C55` shuffle violation.
    pub fn validate(
        &self,
        n_assemblies: usize,
        n_nuclides: usize,
    ) -> Result<(), DepletionError> {
        if n_assemblies == 0 || n_assemblies >= u32_to_usize(u32::MAX) {
            return Err(DepletionError::InvalidInput(
                "schedule validation requires 1 <= n_assemblies < u32::MAX".to_string(),
            ));
        }
        if n_nuclides == 0 {
            return Err(DepletionError::InvalidInput(
                "schedule validation requires n_nuclides >= 1".to_string(),
            ));
        }
        for (idx, op) in self.operations.iter().enumerate() {
            validate_operation(idx, op, n_assemblies, n_nuclides)?;
        }
        Ok(())
    }
}

/// Summary diagnostics recorded for a single executed [`CycleOperation`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepSummary {
    /// Zero-based step index inside the schedule.
    pub step_index: usize,
    /// Kind of operation executed.
    pub kind: StepKind,
    /// Operation duration `[s]` (`0.0` for refueling shuffle).
    pub duration_s: f64,
    /// Mean assembly burnup `[GWd/tHM]` at end of step.
    pub mean_burnup_gwd_thm: f64,
    /// Maximum assembly burnup `[GWd/tHM]` at end of step.
    pub max_burnup_gwd_thm: f64,
    /// Total core decay heat `[W]` at end of step.
    pub end_decay_heat_w: f64,
    /// Burnup `[GWd/tHM]` of each assembly discharged during a `RefuelShuffle` step.
    pub discharged_burnup_gwd_thm: Vec<f64>,
    /// Maximum relative nucleon mass-balance error verified via `C56` on this step.
    pub max_mass_balance_err: f64,
    /// Cumulative net nucleons absorbed from the external neutron field during this step
    /// (`0.0` on pure decay and shuffle steps).
    pub net_neutron_nucleons_absorbed: f64,
}

/// Aggregate multi-cycle execution report returned by [`MultiCycleDriver::run`].
#[derive(Clone, Debug)]
pub struct MultiCycleReport {
    /// Per-step summaries in chronological execution order.
    pub steps: Vec<StepSummary>,
    /// Discharge burnup `[GWd/tHM]` recorded at each discharge (ordered by shuffle step).
    pub discharge_burnups_gwd_thm: Vec<f64>,
    /// Total core decay heat `[W]` at the end of each [`CycleOperation::Cooling`] step.
    pub cooling_end_decay_heat_w: Vec<f64>,
    /// Maximum relative nucleon mass-balance error observed across all steps via `C56`.
    pub max_mass_balance_err: f64,
    /// Total wall-clock runtime of the multi-cycle simulation.
    pub elapsed: Duration,
}

/// Precomputed flux-invariant `(n + 2) x (n + 2)` augmented baryon CSR template enabling
/// zero-allocation per-assembly matrix updates during irradiation steps.
///
/// # Layout & Invariants
/// - Rows `0..n` store the sparsity union `decay_csr U rx_per_flux_csr` with separate
///   aligned `decay_vals` and `rx_vals` arrays, so evaluating `A(phi) = A_decay + phi * A_rx`
///   is a single linear pass over contiguous slices.
/// - Rows `n` (`N_in`) and `n + 1` (`N_out`) record non-negative Metzler nucleon-exchange
///   accumulators (`A = 1`) for every nuclide column `j` with nonzero decay or reaction
///   baryon residual. Because both rows share identical sparsity for all `phi >= 0`, one
///   precomputed `aug_ordering` and LU symbolic pattern stays valid across every assembly
///   flux level and substep.
#[derive(Clone, Debug)]
struct AugmentedBaryonTemplate {
    /// Canonical `(n + 2) x (n + 2)` sparsity pattern shared by all flux levels.
    indptr: Vec<u32>,
    /// Column indices matching `indptr`.
    indices: Vec<u32>,
    /// Decay values aligned to `indices` (zeros on baryon accumulator rows).
    decay_vals: Vec<f64>,
    /// Per-unit-flux reaction values aligned to `indices` (zeros on baryon accumulator rows).
    rx_vals: Vec<f64>,
    /// Precomputed accumulator slot mappings `(pos_in, pos_out, decay_res_j, rx_res_j)`.
    baryon_entries: Vec<(usize, usize, f64, f64)>,
}

impl AugmentedBaryonTemplate {
    /// Builds a flux-invariant augmented CSR template covering all nonzero decay and reaction
    /// entries plus both nucleon-exchange accumulator rows (`n`, `n + 1`).
    fn build(
        decay_csr: &CsrMatrixF64,
        rx_csr: &CsrMatrixF64,
        union_csr: &CsrMatrixF64,
        decay_res: &[f64],
        rx_res: &[f64],
    ) -> Result<Self, DepletionError> {
        let n = decay_res.len();
        let n_aug = n + 2;
        let union_nnz = union_csr.indices.len();
        let active_baryon_cols: Vec<usize> = (0..n)
            .filter(|&j| decay_res[j] != 0.0 || rx_res[j] != 0.0)
            .collect();
        let extra = 2 * (active_baryon_cols.len() + 1);

        let mut indptr = Vec::with_capacity(n_aug + 1);
        let mut indices = Vec::with_capacity(union_nnz + extra);
        let mut decay_vals = vec![0.0_f64; union_nnz + extra];
        let mut rx_vals = vec![0.0_f64; union_nnz + extra];

        for r in 0..n {
            let row_start = indices.len();
            indptr.push(usize_to_u32(row_start)?);
            let (us, ue) = csr_row_range(&union_csr.indptr, r);
            indices.extend_from_slice(&union_csr.indices[us..ue]);
            let row_cols = &indices[row_start..indices.len()];

            let (ds, de) = csr_row_range(&decay_csr.indptr, r);
            let mut cursor = 0_usize;
            for k in ds..de {
                let col = decay_csr.indices[k];
                while row_cols[cursor] < col {
                    cursor += 1;
                }
                decay_vals[row_start + cursor] = decay_csr.values[k];
            }

            let (rs, re) = csr_row_range(&rx_csr.indptr, r);
            let mut cursor = 0_usize;
            for k in rs..re {
                let col = rx_csr.indices[k];
                while row_cols[cursor] < col {
                    cursor += 1;
                }
                rx_vals[row_start + cursor] = rx_csr.values[k];
            }
        }

        // Row n (dN_in/dt) and row n + 1 (dN_out/dt) share identical sparsity for all `phi >= 0`.
        let row_in_start = indices.len();
        indptr.push(usize_to_u32(row_in_start)?);
        for &j in &active_baryon_cols {
            indices.push(usize_to_u32(j)?);
        }
        indices.push(usize_to_u32(n)?);

        let row_out_start = indices.len();
        indptr.push(usize_to_u32(row_out_start)?);
        for &j in &active_baryon_cols {
            indices.push(usize_to_u32(j)?);
        }
        indices.push(usize_to_u32(n + 1)?);
        indptr.push(usize_to_u32(indices.len())?);
        indptr.shrink_to_fit();
        indices.shrink_to_fit();
        decay_vals.shrink_to_fit();
        rx_vals.shrink_to_fit();

        let mut baryon_entries = Vec::with_capacity(active_baryon_cols.len());
        for (offset, &j) in active_baryon_cols.iter().enumerate() {
            baryon_entries.push((
                row_in_start + offset,
                row_out_start + offset,
                decay_res[j],
                rx_res[j],
            ));
        }

        Ok(Self {
            indptr,
            indices,
            decay_vals,
            rx_vals,
            baryon_entries,
        })
    }

    /// Materializes a zero-initialized `CsrMatrixF64` owning a copy of this template's pattern.
    fn materialize_zero_csr(&self, n_aug: usize) -> Result<CsrMatrixF64, DepletionError> {
        let n_aug_u32 = usize_to_u32(n_aug)?;
        Ok(CsrMatrixF64 {
            n_rows: n_aug_u32,
            n_cols: n_aug_u32,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            values: vec![0.0_f64; self.indices.len()],
        })
    }

    /// Overwrites `values` in place for scalar flux `phi >= 0` with zero heap allocation.
    #[inline]
    fn fill_values(&self, phi: f64, values: &mut [f64]) {
        let n_core = self.decay_vals.len() - 2 * (self.baryon_entries.len() + 1);
        for (dst, (&d, &r)) in values[..n_core].iter_mut().zip(
            self.decay_vals[..n_core]
                .iter()
                .zip(&self.rx_vals[..n_core]),
        ) {
            *dst = d + phi * r;
        }
        for &(pos_in, pos_out, d_res, r_res) in &self.baryon_entries {
            let c_j = d_res + phi * r_res;
            if c_j > 0.0 {
                values[pos_in] = c_j;
                values[pos_out] = 0.0;
            } else {
                values[pos_in] = 0.0;
                values[pos_out] = -c_j;
            }
        }
    }
}

/// Reusable per-worker scratch buffers for cooling steps.
struct CoolingScratch {
    n_before: Vec<f64>,
    w: Vec<C64>,
    y: Vec<C64>,
    sol: Vec<C64>,
    accum: Vec<f64>,
}

impl CoolingScratch {
    fn new(n: usize) -> Self {
        Self {
            n_before: vec![0.0_f64; n],
            w: vec![C64::ZERO; n],
            y: vec![C64::ZERO; n],
            sol: vec![C64::ZERO; n],
            accum: Vec::new(),
        }
    }
}

/// Reusable per-worker scratch buffers for irradiation steps.
struct IrradScratch {
    aug_csr: CsrMatrixF64,
    state: Vec<f64>,
    before_ext: Vec<f64>,
    after_ext: Vec<f64>,
    w: Vec<C64>,
    y: Vec<C64>,
    sol: Vec<C64>,
    accum: Vec<f64>,
    csc_work: CscMatrixC64,
    refac_work: TemplateRefacWork,
    cached_step: Option<CramFactorizedStep>,
    last_key: Option<(u64, u64, usize)>,
}

impl IrradScratch {
    fn new(n: usize, template: &AugmentedBaryonTemplate) -> Result<Self, DepletionError> {
        let n_aug = n + 2;
        Ok(Self {
            aug_csr: template.materialize_zero_csr(n_aug)?,
            state: vec![0.0_f64; n_aug],
            before_ext: vec![0.0_f64; n + 1],
            after_ext: vec![0.0_f64; n + 1],
            w: vec![C64::ZERO; n_aug],
            y: vec![C64::ZERO; n_aug],
            sol: vec![C64::ZERO; n_aug],
            accum: Vec::new(),
            csc_work: CscMatrixC64::new(),
            refac_work: TemplateRefacWork::new(),
            cached_step: None,
            last_key: None,
        })
    }
}

/// Driver executing multi-cycle burnup, cooling, and refueling schedules on a
/// [`MultiCycleChain`] using sparse `CRAM-16` with a precomputed [`SymbolicOrdering`].
#[derive(Clone, Debug)]
pub struct MultiCycleDriver {
    chain: MultiCycleChain,
    cram_config: CramConfig,
    mass_balance_tol_rel: f64,
    decay_ordering: SymbolicOrdering,
    aug_ordering: SymbolicOrdering,
    aug_template: AugmentedBaryonTemplate,
    mass_numbers_ext: Vec<u16>,
}

impl MultiCycleDriver {
    // constructors
    /// Constructs a [`MultiCycleDriver`] using sparse `CRAM-16` (`IPF`), precomputing
    /// fill-reducing [`SymbolicOrdering`]s and the augmented baryon CSR template once for
    /// reuse across all steps and assemblies.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if chain validation or symbolic ordering computation fails.
    pub fn new(
        chain: MultiCycleChain,
        mass_balance_tol_rel: f64,
    ) -> Result<Self, DepletionError> {
        chain.validate()?;
        if !mass_balance_tol_rel.is_finite() || mass_balance_tol_rel < 0.0 {
            return Err(DepletionError::InvalidInput(
                "mass_balance_tol_rel must be finite and >= 0.0".to_string(),
            ));
        }
        let n = chain.n_nuclides();
        let union_csr = combine_bateman_csr(&[
            (&chain.decay_csr, 1.0),
            (&chain.rx_per_flux_csr, 1.0),
        ])?;
        let decay_ordering = SymbolicOrdering::compute_min_degree(
            n,
            &union_csr.indptr,
            &union_csr.indices,
        )?;
        let decay_col_residuals =
            compute_column_nucleon_residuals(&chain.decay_csr, &chain.mass_numbers);
        let rx_col_residuals =
            compute_column_nucleon_residuals(&chain.rx_per_flux_csr, &chain.mass_numbers);
        let aug_template = AugmentedBaryonTemplate::build(
            &chain.decay_csr,
            &chain.rx_per_flux_csr,
            &union_csr,
            &decay_col_residuals,
            &rx_col_residuals,
        )?;
        let aug_ordering = SymbolicOrdering::compute_min_degree(
            n + 2,
            &aug_template.indptr,
            &aug_template.indices,
        )?;
        let mut mass_numbers_ext = Vec::with_capacity(n + 1);
        mass_numbers_ext.extend_from_slice(&chain.mass_numbers);
        mass_numbers_ext.push(1);

        Ok(Self {
            chain,
            cram_config: CramConfig {
                order: CramOrder::Cram16,
                form: CramForm::Ipf,
                m_sub: 1,
                clamp_negative: true,
            },
            mass_balance_tol_rel,
            decay_ordering,
            aug_ordering,
            aug_template,
            mass_numbers_ext,
        })
    }

    // functions
    /// Borrows the underlying [`MultiCycleChain`].
    #[must_use]
    pub fn chain(&self) -> &MultiCycleChain {
        &self.chain
    }

    /// Borrows the cached fill-reducing [`SymbolicOrdering`] reused across steps and assemblies.
    #[must_use]
    pub fn symbolic_ordering(&self) -> &SymbolicOrdering {
        &self.decay_ordering
    }

    /// Executes `schedule` in place on `inventory`, returning a [`MultiCycleReport`].
    ///
    /// # Errors
    /// Returns [`DepletionError`] if schedule validation, `C55` shuffle verification, sparse
    /// `CRAM-16` integration, or `C56` nucleon mass-balance verification fails.
    pub fn run(
        &self,
        inventory: &mut FuelBatchInventory,
        schedule: &MultiCycleSchedule,
    ) -> Result<MultiCycleReport, DepletionError> {
        let t0 = Instant::now();
        let n_asm = inventory.n_assemblies();
        let n_nuc = self.chain.n_nuclides();
        if inventory.n_nuclides() != n_nuc {
            return Err(DepletionError::InvalidInput(format!(
                "inventory n_nuclides {} != driver chain n_nuclides {n_nuc}",
                inventory.n_nuclides()
            )));
        }
        schedule.validate(n_asm, n_nuc)?;

        let mut steps = Vec::with_capacity(schedule.operations.len());
        let mut discharge_burnups_gwd_thm = Vec::new();
        let mut cooling_end_decay_heat_w = Vec::new();
        let mut max_mass_balance_err = 0.0_f64;

        for (step_index, op) in schedule.operations.iter().enumerate() {
            let summary = match op {
                CycleOperation::Irradiation {
                    dt_s,
                    power_mw_per_assembly,
                    flux_level,
                    n_substeps,
                } => self.exec_irradiation(
                    step_index,
                    inventory,
                    *dt_s,
                    power_mw_per_assembly,
                    flux_level,
                    *n_substeps,
                )?,
                CycleOperation::Cooling { dt_s, n_substeps } => {
                    let s =
                        self.exec_cooling(step_index, inventory, *dt_s, *n_substeps)?;
                    cooling_end_decay_heat_w.push(s.end_decay_heat_w);
                    s
                }
                CycleOperation::RefuelShuffle {
                    source_slots,
                    fresh_inventory,
                } => {
                    let s = self.exec_shuffle(
                        step_index,
                        inventory,
                        source_slots,
                        fresh_inventory,
                    )?;
                    discharge_burnups_gwd_thm
                        .extend_from_slice(&s.discharged_burnup_gwd_thm);
                    s
                }
            };
            max_mass_balance_err = max_mass_balance_err.max(summary.max_mass_balance_err);
            inventory.history.push(summary.clone());
            steps.push(summary);
        }

        Ok(MultiCycleReport {
            steps,
            discharge_burnups_gwd_thm,
            cooling_end_decay_heat_w,
            max_mass_balance_err,
            elapsed: t0.elapsed(),
        })
    }

    fn exec_cooling(
        &self,
        step_index: usize,
        inventory: &mut FuelBatchInventory,
        dt_s: f64,
        n_substeps: usize,
    ) -> Result<StepSummary, DepletionError> {
        let cfg = CramConfig {
            m_sub: n_substeps,
            ..self.cram_config
        };
        let mut csc_work = CscMatrixC64::new();
        let mut refac_work = TemplateRefacWork::new();
        let step_lu = CramFactorizedStep::factorize_canonical_with_work(
            &self.chain.decay_csr,
            dt_s,
            cfg,
            &self.decay_ordering,
            &mut csc_work,
            &mut refac_work,
        )?;
        let n = self.chain.n_nuclides();
        let tol = self.mass_balance_tol_rel;
        let mass_numbers = &self.chain.mass_numbers;

        let max_err = if inventory.densities.len() <= 1 {
            let mut scratch = CoolingScratch::new(n);
            let mut max_err = 0.0_f64;
            for dens in &mut inventory.densities {
                scratch.n_before.copy_from_slice(dens);
                step_lu.apply_with_work(
                    dens,
                    &mut scratch.w,
                    &mut scratch.y,
                    &mut scratch.sol,
                    &mut scratch.accum,
                )?;
                let rel_err = check_isotope_mass_balance_f64(
                    &scratch.n_before,
                    dens,
                    mass_numbers,
                    tol,
                )?;
                max_err = max_err.max(rel_err);
            }
            max_err
        } else {
            inventory
                .densities
                .par_iter_mut()
                .map_init(
                    || CoolingScratch::new(n),
                    |scratch, dens| {
                        scratch.n_before.copy_from_slice(dens);
                        step_lu.apply_with_work(
                            dens,
                            &mut scratch.w,
                            &mut scratch.y,
                            &mut scratch.sol,
                            &mut scratch.accum,
                        )?;
                        check_isotope_mass_balance_f64(
                            &scratch.n_before,
                            dens,
                            mass_numbers,
                            tol,
                        )
                        .map_err(DepletionError::from)
                    },
                )
                .try_reduce(|| 0.0_f64, |a, b| Ok(a.max(b)))?
        };

        let end_decay_heat_w = inventory.total_decay_heat_w(&self.chain)?;
        Ok(StepSummary {
            step_index,
            kind: StepKind::Cooling,
            duration_s: dt_s,
            mean_burnup_gwd_thm: inventory.mean_burnup_gwd_thm(),
            max_burnup_gwd_thm: inventory.max_burnup_gwd_thm(),
            end_decay_heat_w,
            discharged_burnup_gwd_thm: Vec::new(),
            max_mass_balance_err: max_err,
            net_neutron_nucleons_absorbed: 0.0,
        })
    }

    /// Applies an already-factorized augmented CRAM-16 step to one assembly density vector
    /// and verifies `C56` exact nucleon mass conservation.
    fn apply_irrad_step_lu(
        &self,
        scratch: &mut IrradScratch,
        step_lu: &CramFactorizedStep,
        dens: &mut [f64],
    ) -> Result<(f64, f64), DepletionError> {
        let n = self.chain.n_nuclides();
        scratch.state[..n].copy_from_slice(dens);
        scratch.state[n] = 0.0;
        scratch.state[n + 1] = 0.0;
        step_lu.apply_with_work(
            &mut scratch.state,
            &mut scratch.w,
            &mut scratch.y,
            &mut scratch.sol,
            &mut scratch.accum,
        )?;

        let n_in = scratch.state[n];
        let n_out = scratch.state[n + 1];
        scratch.before_ext[..n].copy_from_slice(dens);
        scratch.before_ext[n] = n_in;
        scratch.after_ext[..n].copy_from_slice(&scratch.state[..n]);
        scratch.after_ext[n] = n_out;
        dens.copy_from_slice(&scratch.state[..n]);

        let rel_err = check_isotope_mass_balance_f64(
            &scratch.before_ext,
            &scratch.after_ext,
            &self.mass_numbers_ext,
            self.mass_balance_tol_rel,
        )?;
        Ok((rel_err, n_in - n_out))
    }

    /// Refactorizes (if needed) and applies the per-worker cached CRAM-16 step for `phi`.
    fn run_irrad_assembly(
        &self,
        scratch: &mut IrradScratch,
        dens: &mut [f64],
        phi: f64,
        dt_s: f64,
        cfg: CramConfig,
    ) -> Result<(f64, f64), DepletionError> {
        let key = (phi.to_bits(), dt_s.to_bits(), cfg.m_sub);
        if scratch.last_key != Some(key) {
            self.aug_template
                .fill_values(phi, &mut scratch.aug_csr.values);
            match scratch.cached_step.as_mut() {
                Some(step) => {
                    step.refactorize_canonical_in_place(
                        &scratch.aug_csr,
                        dt_s,
                        cfg,
                        &self.aug_ordering,
                        &mut scratch.csc_work,
                        &mut scratch.refac_work,
                    )?;
                }
                None => {
                    scratch.cached_step =
                        Some(CramFactorizedStep::factorize_canonical_with_work(
                            &scratch.aug_csr,
                            dt_s,
                            cfg,
                            &self.aug_ordering,
                            &mut scratch.csc_work,
                            &mut scratch.refac_work,
                        )?);
                }
            }
            scratch.last_key = Some(key);
        }
        let step_lu = scratch.cached_step.take().ok_or_else(|| {
            DepletionError::InvalidInput("missing cached CRAM step".to_string())
        })?;
        let res = self.apply_irrad_step_lu(scratch, &step_lu, dens);
        scratch.cached_step = Some(step_lu);
        res
    }

    fn exec_irradiation(
        &self,
        step_index: usize,
        inventory: &mut FuelBatchInventory,
        dt_s: f64,
        power_mw_per_assembly: &[f64],
        flux_level: &[f64],
        n_substeps: usize,
    ) -> Result<StepSummary, DepletionError> {
        let n = self.chain.n_nuclides();
        let cfg = CramConfig {
            m_sub: n_substeps,
            ..self.cram_config
        };

        let uniform_phi = flux_level.first().copied().filter(|&p0| {
            flux_level.len() > 1
                && flux_level.iter().all(|&p| p.to_bits() == p0.to_bits())
        });

        let (max_err, net_abs) = if let Some(phi0) = uniform_phi {
            // All assemblies share an exact bit-identical flux level: factorize once and
            // share the immutable CRAM-16 pole factors across every worker thread.
            let mut aug_csr = self.aug_template.materialize_zero_csr(n + 2)?;
            self.aug_template.fill_values(phi0, &mut aug_csr.values);
            let mut csc_work = CscMatrixC64::new();
            let mut refac_work = TemplateRefacWork::new();
            let shared_lu = CramFactorizedStep::factorize_canonical_with_work(
                &aug_csr,
                dt_s,
                cfg,
                &self.aug_ordering,
                &mut csc_work,
                &mut refac_work,
            )?;
            inventory
                .densities
                .par_iter_mut()
                .map_init(
                    || IrradScratch::new(n, &self.aug_template),
                    |scratch_res, dens| {
                        let scratch = scratch_res
                            .as_mut()
                            .map_err(|e| DepletionError::InvalidInput(e.to_string()))?;
                        self.apply_irrad_step_lu(scratch, &shared_lu, dens)
                    },
                )
                .try_reduce(|| (0.0_f64, 0.0_f64), |a, b| Ok((a.0.max(b.0), a.1 + b.1)))?
        } else if inventory.densities.len() <= 1 {
            let mut scratch = IrradScratch::new(n, &self.aug_template)?;
            let mut max_err = 0.0_f64;
            let mut net_abs = 0.0_f64;
            for (dens, &phi) in inventory.densities.iter_mut().zip(flux_level.iter()) {
                let (err, delta_n) =
                    self.run_irrad_assembly(&mut scratch, dens, phi, dt_s, cfg)?;
                max_err = max_err.max(err);
                net_abs += delta_n;
            }
            (max_err, net_abs)
        } else {
            inventory
                .densities
                .par_iter_mut()
                .zip(flux_level.par_iter())
                .map_init(
                    || IrradScratch::new(n, &self.aug_template),
                    |scratch_res, (dens, &phi)| {
                        let scratch = scratch_res
                            .as_mut()
                            .map_err(|e| DepletionError::InvalidInput(e.to_string()))?;
                        self.run_irrad_assembly(scratch, dens, phi, dt_s, cfg)
                    },
                )
                .try_reduce(|| (0.0_f64, 0.0_f64), |a, b| Ok((a.0.max(b.0), a.1 + b.1)))?
        };

        for slot in 0..inventory.n_assemblies() {
            inventory.cumulative_fluence_n_cm2[slot] += flux_level[slot] * dt_s;
            let e_j = power_mw_per_assembly[slot] * 1.0e6 * dt_s;
            let hm_kg = inventory.initial_hm_mass_kg[slot];
            if hm_kg > 0.0 {
                let d_bu = specific_burnup_gwd_per_thm(e_j, hm_kg)?;
                inventory.cumulative_burnup_gwd_thm[slot] += d_bu;
            }
            inventory.cycle_counts[slot] += 1;
        }
        let end_decay_heat_w = inventory.total_decay_heat_w(&self.chain)?;
        Ok(StepSummary {
            step_index,
            kind: StepKind::Irradiation,
            duration_s: dt_s,
            mean_burnup_gwd_thm: inventory.mean_burnup_gwd_thm(),
            max_burnup_gwd_thm: inventory.max_burnup_gwd_thm(),
            end_decay_heat_w,
            discharged_burnup_gwd_thm: Vec::new(),
            max_mass_balance_err: max_err,
            net_neutron_nucleons_absorbed: net_abs,
        })
    }

    fn exec_shuffle(
        &self,
        step_index: usize,
        inventory: &mut FuelBatchInventory,
        source_slots: &[u32],
        fresh_inventory: &[f64],
    ) -> Result<StepSummary, DepletionError> {
        let n_asm = inventory.n_assemblies();
        if !validate_shuffle_map(n_asm, source_slots) {
            return Err(DepletionError::InvalidInput(format!(
                "step {step_index}: shuffle map rejected by C55 validate_shuffle_map"
            )));
        }
        let fresh_hm_kg = self
            .chain
            .heavy_metal_mass_kg(fresh_inventory, inventory.assembly_volume_cm3)?;

        let mut retained = vec![false; n_asm];
        let mut n_retained = 0_usize;
        for &src in source_slots {
            if src != FRESH_FUEL_SLOT {
                let s = u32_to_usize(src);
                if !retained[s] {
                    retained[s] = true;
                    n_retained += 1;
                }
            }
        }
        let mut discharged_burnup_gwd_thm = Vec::with_capacity(n_asm - n_retained);
        for (slot, &kept) in retained.iter().enumerate() {
            if !kept {
                discharged_burnup_gwd_thm.push(inventory.cumulative_burnup_gwd_thm[slot]);
            }
        }

        let mut next_densities = Vec::with_capacity(n_asm);
        let mut next_burnup = Vec::with_capacity(n_asm);
        let mut next_fluence = Vec::with_capacity(n_asm);
        let mut next_hm_kg = Vec::with_capacity(n_asm);
        let mut next_cycles = Vec::with_capacity(n_asm);

        let mut max_err = 0.0_f64;
        for &src in source_slots {
            if src == FRESH_FUEL_SLOT {
                let err = check_isotope_mass_balance_f64(
                    fresh_inventory,
                    fresh_inventory,
                    &self.chain.mass_numbers,
                    self.mass_balance_tol_rel,
                )?;
                max_err = max_err.max(err);
                next_densities.push(fresh_inventory.to_vec());
                next_burnup.push(0.0);
                next_fluence.push(0.0);
                next_hm_kg.push(fresh_hm_kg);
                next_cycles.push(0);
            } else {
                // `C55` guarantees each non-fresh source slot is unique, so moving avoids copying.
                let s = u32_to_usize(src);
                next_densities.push(std::mem::take(&mut inventory.densities[s]));
                next_burnup.push(inventory.cumulative_burnup_gwd_thm[s]);
                next_fluence.push(inventory.cumulative_fluence_n_cm2[s]);
                next_hm_kg.push(inventory.initial_hm_mass_kg[s]);
                next_cycles.push(inventory.cycle_counts[s]);
            }
        }

        inventory.densities = next_densities;
        inventory.cumulative_burnup_gwd_thm = next_burnup;
        inventory.cumulative_fluence_n_cm2 = next_fluence;
        inventory.initial_hm_mass_kg = next_hm_kg;
        inventory.cycle_counts = next_cycles;

        let end_decay_heat_w = inventory.total_decay_heat_w(&self.chain)?;
        Ok(StepSummary {
            step_index,
            kind: StepKind::RefuelShuffle,
            duration_s: 0.0,
            mean_burnup_gwd_thm: inventory.mean_burnup_gwd_thm(),
            max_burnup_gwd_thm: inventory.max_burnup_gwd_thm(),
            end_decay_heat_w,
            discharged_burnup_gwd_thm,
            max_mass_balance_err: max_err,
            net_neutron_nucleons_absorbed: 0.0,
        })
    }
}

// - reference 180 nuclide chain section                                              - //

/// Helper accumulating flat sparse canonical Bateman triplets `(row, col, val)`.
struct ChainBuilder {
    names: Vec<String>,
    atomic_numbers: Vec<u8>,
    mass_numbers: Vec<u16>,
    atomic_masses_amu: Vec<f64>,
    decay_constants_s_inv: Vec<f64>,
    decay_energy_mev: Vec<f64>,
    decay_triplets: Vec<(u32, u32, f64)>,
    rx_triplets: Vec<(u32, u32, f64)>,
}

impl ChainBuilder {
    fn new(capacity: usize) -> Self {
        let est = capacity.saturating_mul(4);
        Self {
            names: Vec::with_capacity(capacity),
            atomic_numbers: Vec::with_capacity(capacity),
            mass_numbers: Vec::with_capacity(capacity),
            atomic_masses_amu: Vec::with_capacity(capacity),
            decay_constants_s_inv: Vec::with_capacity(capacity),
            decay_energy_mev: Vec::with_capacity(capacity),
            decay_triplets: Vec::with_capacity(est),
            rx_triplets: Vec::with_capacity(est),
        }
    }

    fn add_nuclide(
        &mut self,
        name: &str,
        z: u8,
        a: u16,
        half_life_s: f64,
        decay_energy_mev: f64,
    ) -> usize {
        let idx = self.names.len();
        let lambda = if half_life_s > 0.0 && half_life_s.is_finite() {
            LN_2 / half_life_s
        } else {
            0.0
        };
        self.names.push(name.to_string());
        self.atomic_numbers.push(z);
        self.mass_numbers.push(a);
        self.atomic_masses_amu.push(f64::from(a));
        self.decay_constants_s_inv.push(lambda);
        self.decay_energy_mev.push(decay_energy_mev);
        idx
    }

    fn find(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Adds a nucleon-conserving beta/EC/IT decay `parent -> daughter` (`A_d == A_p`).
    fn add_beta_decay(&mut self, parent: usize, daughter: usize) {
        let lam = self.decay_constants_s_inv[parent];
        if lam <= 0.0 {
            return;
        }
        let p_u32 = u32_from_index(parent);
        self.decay_triplets.push((p_u32, p_u32, -lam));
        self.decay_triplets
            .push((u32_from_index(daughter), p_u32, lam));
    }

    /// Adds a nucleon-conserving alpha cascade `parent -> daughter + k * He-4`
    /// where `k = (A_parent - A_daughter) / 4`.
    fn add_alpha_decay(&mut self, parent: usize, daughter: usize, he4: usize) {
        let lam = self.decay_constants_s_inv[parent];
        if lam <= 0.0 {
            return;
        }
        let delta_a =
            self.mass_numbers[parent].saturating_sub(self.mass_numbers[daughter]);
        let n_alpha = f64::from(delta_a / 4);
        let p_u32 = u32_from_index(parent);
        self.decay_triplets.push((p_u32, p_u32, -lam));
        self.decay_triplets
            .push((u32_from_index(daughter), p_u32, lam));
        if n_alpha > 0.0 {
            self.decay_triplets
                .push((u32_from_index(he4), p_u32, lam * n_alpha));
        }
    }

    /// Adds a neutron capture reaction `parent(n,gamma)daughter` with cross section `sigma_b [b]`.
    fn add_capture(&mut self, parent: usize, daughter: usize, sigma_b: f64) {
        if sigma_b <= 0.0 {
            return;
        }
        let rate_cm2 = sigma_b * BARN_TO_CM2;
        let p_u32 = u32_from_index(parent);
        self.rx_triplets.push((p_u32, p_u32, -rate_cm2));
        self.rx_triplets
            .push((u32_from_index(daughter), p_u32, rate_cm2));
    }

    /// Adds induced fission `parent(n,f)` distributed across `(light, heavy, fraction)` pairs.
    fn add_fission(
        &mut self,
        parent: usize,
        sigma_f_b: f64,
        pairs: &[(usize, usize, f64)],
    ) {
        if sigma_f_b <= 0.0 || pairs.is_empty() {
            return;
        }
        let rate_cm2 = sigma_f_b * BARN_TO_CM2;
        let p_u32 = u32_from_index(parent);
        self.rx_triplets.push((p_u32, p_u32, -rate_cm2));
        for &(light, heavy, frac) in pairs {
            if frac > 0.0 {
                self.rx_triplets
                    .push((u32_from_index(light), p_u32, rate_cm2 * frac));
                self.rx_triplets
                    .push((u32_from_index(heavy), p_u32, rate_cm2 * frac));
            }
        }
    }

    fn finalize(self) -> Result<MultiCycleChain, DepletionError> {
        let n = self.names.len();
        let decay_csr = finalize_canonical_csr(n, self.decay_triplets)?;
        let rx_per_flux_csr = finalize_canonical_csr(n, self.rx_triplets)?;
        let chain = MultiCycleChain {
            names: self.names,
            atomic_numbers: self.atomic_numbers,
            mass_numbers: self.mass_numbers,
            atomic_masses_amu: self.atomic_masses_amu,
            decay_constants_s_inv: self.decay_constants_s_inv,
            decay_energy_mev: self.decay_energy_mev,
            decay_csr,
            rx_per_flux_csr,
        };
        chain.validate()?;
        Ok(chain)
    }
}

/// Builds a deterministic, realistic standalone `180`-nuclide actinide, fission-product, and
/// activation Bateman chain suitable for multi-cycle burnup, refueling/shuffling, and decay-heat
/// cooling calculations.
///
/// Composition (`180` nuclides total):
/// - `5` alpha/heavy decay endpoints (`He-4`, `Pb-206`, `Pb-207`, `Pb-208`, `Bi-209`)
/// - `29` actinides (`Th-232` through `Cm-248`) spanning all four natural decay series
/// - `126` fission products (`21` 6-member isobaric beta-decay chains across `A = 85..=155`,
///   explicitly including `Te-135/I-135/Xe-135`, `Nd-149/Pm-149/Sm-149`, `Sr-90`, `Cs-137`,
///   `Ba-140`, `Mo-99/Tc-99`, `Ru-106`, `I-129`)
/// - `20` structural/coolant activation nuclides (`Fe-56..59`, `Co-59..60`, `Cr-50..51`,
///   `Mn-55..56`, `Ni-58..62`, `H-3/He-3`, `C-14/N-14`, `V-51`)
///
/// Every pure-decay transition conserves nucleon count identically (alpha decays emit explicit
/// `He-4` nuclei), satisfying `C56` [`validate_isotope_chain_dims`] and achieving machine-epsilon
/// decay column-sum nucleon balance.
///
/// # Errors
/// Returns [`DepletionError`] only if internal chain invariants fail (unreachable for the
/// hardcoded deterministic table).
#[allow(
    clippy::too_many_lines,
    reason = "explicit 180-nuclide deterministic nuclear chain table kept readable in one constructor"
)]
pub fn build_reference_180_nuclide_chain() -> Result<MultiCycleChain, DepletionError> {
    let mut b = ChainBuilder::new(REFERENCE_CHAIN_NUCLIDES);

    // 1. Decay endpoints (5 nuclides)
    let he4 = b.add_nuclide("He-4", 2, 4, 0.0, 0.0);
    let pb206 = b.add_nuclide("Pb-206", 82, 206, 0.0, 0.0);
    let pb207 = b.add_nuclide("Pb-207", 82, 207, 0.0, 0.0);
    let pb208 = b.add_nuclide("Pb-208", 82, 208, 0.0, 0.0);
    let bi209 = b.add_nuclide("Bi-209", 83, 209, 0.0, 0.0);

    // 2. Actinides (29 nuclides)
    let th232 = b.add_nuclide("Th-232", 90, 232, 1.405e10 * SECONDS_PER_YEAR, 4.08);
    let pa233 = b.add_nuclide("Pa-233", 91, 233, 26.975 * SECONDS_PER_DAY, 0.57);
    let u233 = b.add_nuclide("U-233", 92, 233, 1.592e5 * SECONDS_PER_YEAR, 4.91);
    let u234 = b.add_nuclide("U-234", 92, 234, 2.455e5 * SECONDS_PER_YEAR, 4.86);
    let u235 = b.add_nuclide("U-235", 92, 235, 7.038e8 * SECONDS_PER_YEAR, 4.68);
    let u236 = b.add_nuclide("U-236", 92, 236, 2.342e7 * SECONDS_PER_YEAR, 4.57);
    let u237 = b.add_nuclide("U-237", 92, 237, 6.75 * SECONDS_PER_DAY, 0.52);
    let u238 = b.add_nuclide("U-238", 92, 238, 4.468e9 * SECONDS_PER_YEAR, 4.27);
    let u239 = b.add_nuclide("U-239", 92, 239, 23.45 * 60.0, 1.26);
    let np237 = b.add_nuclide("Np-237", 93, 237, 2.144e6 * SECONDS_PER_YEAR, 4.96);
    let np238 = b.add_nuclide("Np-238", 93, 238, 2.117 * SECONDS_PER_DAY, 1.29);
    let np239 = b.add_nuclide("Np-239", 93, 239, 2.356 * SECONDS_PER_DAY, 0.72);
    let pu238 = b.add_nuclide("Pu-238", 94, 238, 87.7 * SECONDS_PER_YEAR, 5.59);
    let pu239 = b.add_nuclide("Pu-239", 94, 239, 2.411e4 * SECONDS_PER_YEAR, 5.24);
    let pu240 = b.add_nuclide("Pu-240", 94, 240, 6_561.0 * SECONDS_PER_YEAR, 5.26);
    let pu241 = b.add_nuclide("Pu-241", 94, 241, 14.35 * SECONDS_PER_YEAR, 0.02);
    let pu242 = b.add_nuclide("Pu-242", 94, 242, 3.73e5 * SECONDS_PER_YEAR, 4.98);
    let pu243 = b.add_nuclide("Pu-243", 94, 243, 4.956 * 3_600.0, 0.58);
    let am241 = b.add_nuclide("Am-241", 95, 241, 432.2 * SECONDS_PER_YEAR, 5.64);
    let am242 = b.add_nuclide("Am-242", 95, 242, 16.02 * 3_600.0, 0.66);
    let am243 = b.add_nuclide("Am-243", 95, 243, 7_370.0 * SECONDS_PER_YEAR, 5.44);
    let am244 = b.add_nuclide("Am-244", 95, 244, 10.1 * 3_600.0, 1.43);
    let cm242 = b.add_nuclide("Cm-242", 96, 242, 162.8 * SECONDS_PER_DAY, 6.22);
    let cm243 = b.add_nuclide("Cm-243", 96, 243, 29.1 * SECONDS_PER_YEAR, 6.17);
    let cm244 = b.add_nuclide("Cm-244", 96, 244, 18.1 * SECONDS_PER_YEAR, 5.90);
    let cm245 = b.add_nuclide("Cm-245", 96, 245, 8_500.0 * SECONDS_PER_YEAR, 5.62);
    let cm246 = b.add_nuclide("Cm-246", 96, 246, 4_760.0 * SECONDS_PER_YEAR, 5.48);
    let cm247 = b.add_nuclide("Cm-247", 96, 247, 1.56e7 * SECONDS_PER_YEAR, 5.35);
    let cm248 = b.add_nuclide("Cm-248", 96, 248, 3.48e5 * SECONDS_PER_YEAR, 5.16);

    // 3. Fission products: 21 isobaric 6-member chains = 126 nuclides (A = 85..=155)
    let fp_light_a: [u16; 10] = [85, 89, 90, 93, 95, 97, 99, 100, 103, 106];
    let fp_heavy_a: [u16; 11] = [129, 131, 133, 135, 137, 139, 140, 143, 147, 149, 155];
    let mut fp_light_heads = [0_usize; 10];
    let mut fp_heavy_heads = [0_usize; 11];
    let fp_half_lives: [f64; 6] = [
        45.0,
        3_200.0,
        18.0 * 3_600.0,
        30.0 * SECONDS_PER_DAY,
        15.0 * SECONDS_PER_YEAR,
        0.0,
    ];
    let fp_energies_mev: [f64; 6] = [4.2, 2.8, 1.7, 1.1, 0.55, 0.0];

    for (slot, &a) in fp_light_a.iter().enumerate() {
        let head = add_isobaric_fp_chain(
            &mut b,
            a,
            34 + u8::try_from(slot).unwrap_or(0) / 3,
            &fp_half_lives,
            &fp_energies_mev,
        );
        fp_light_heads[slot] = head;
    }
    for (slot, &a) in fp_heavy_a.iter().enumerate() {
        let head = add_isobaric_fp_chain(
            &mut b,
            a,
            50 + u8::try_from(slot).unwrap_or(0) / 2,
            &fp_half_lives,
            &fp_energies_mev,
        );
        fp_heavy_heads[slot] = head;
    }

    // 4. Structural & coolant activation nuclides (20 nuclides)
    let fe56 = b.add_nuclide("Fe-56", 26, 56, 0.0, 0.0);
    let fe57 = b.add_nuclide("Fe-57", 26, 57, 0.0, 0.0);
    let fe58 = b.add_nuclide("Fe-58", 26, 58, 0.0, 0.0);
    let fe59 = b.add_nuclide("Fe-59", 26, 59, 44.5 * SECONDS_PER_DAY, 1.56);
    let co59 = b.add_nuclide("Co-59", 27, 59, 0.0, 0.0);
    let co60 = b.add_nuclide("Co-60", 27, 60, 5.27 * SECONDS_PER_YEAR, 2.58);
    let ni60 = b.add_nuclide("Ni-60", 28, 60, 0.0, 0.0);
    let cr50 = b.add_nuclide("Cr-50", 24, 50, 0.0, 0.0);
    let cr51 = b.add_nuclide("Cr-51", 24, 51, 27.7 * SECONDS_PER_DAY, 0.036);
    let v51 = b.add_nuclide("V-51", 23, 51, 0.0, 0.0);
    let mn55 = b.add_nuclide("Mn-55", 25, 55, 0.0, 0.0);
    let mn56 = b.add_nuclide("Mn-56", 25, 56, 2.579 * 3_600.0, 2.55);
    let ni58 = b.add_nuclide("Ni-58", 28, 58, 0.0, 0.0);
    let ni59 = b.add_nuclide("Ni-59", 28, 59, 7.6e4 * SECONDS_PER_YEAR, 0.006);
    let ni61 = b.add_nuclide("Ni-61", 28, 61, 0.0, 0.0);
    let ni62 = b.add_nuclide("Ni-62", 28, 62, 0.0, 0.0);
    let h3 = b.add_nuclide("H-3", 1, 3, 12.32 * SECONDS_PER_YEAR, 0.0057);
    let he3 = b.add_nuclide("He-3", 2, 3, 0.0, 0.0);
    let c14 = b.add_nuclide("C-14", 6, 14, 5_730.0 * SECONDS_PER_YEAR, 0.0495);
    let n14 = b.add_nuclide("N-14", 7, 14, 0.0, 0.0);

    // Wire actinide beta- and exact alpha(+He-4) decay chains
    b.add_alpha_decay(th232, pb208, he4);
    b.add_beta_decay(pa233, u233);
    b.add_alpha_decay(u233, bi209, he4);
    b.add_alpha_decay(u234, pb206, he4);
    b.add_alpha_decay(u235, pb207, he4);
    b.add_alpha_decay(u236, th232, he4);
    b.add_beta_decay(u237, np237);
    b.add_alpha_decay(u238, u234, he4);
    b.add_beta_decay(u239, np239);
    b.add_alpha_decay(np237, pa233, he4);
    b.add_beta_decay(np238, pu238);
    b.add_beta_decay(np239, pu239);
    b.add_alpha_decay(pu238, u234, he4);
    b.add_alpha_decay(pu239, u235, he4);
    b.add_alpha_decay(pu240, u236, he4);
    b.add_beta_decay(pu241, am241);
    b.add_alpha_decay(pu242, u238, he4);
    b.add_beta_decay(pu243, am243);
    b.add_alpha_decay(am241, np237, he4);
    b.add_beta_decay(am242, cm242);
    b.add_alpha_decay(am243, np239, he4);
    b.add_beta_decay(am244, cm244);
    b.add_alpha_decay(cm242, pu238, he4);
    b.add_alpha_decay(cm243, pu239, he4);
    b.add_alpha_decay(cm244, pu240, he4);
    b.add_alpha_decay(cm245, pu241, he4);
    b.add_alpha_decay(cm246, pu242, he4);
    b.add_alpha_decay(cm247, pu243, he4);
    b.add_alpha_decay(cm248, cm244, he4);

    // Wire activation decays (all isobaric, exact nucleon conservation)
    b.add_beta_decay(fe59, co59);
    b.add_beta_decay(co60, ni60);
    b.add_beta_decay(cr51, v51);
    b.add_beta_decay(mn56, fe56);
    b.add_beta_decay(ni59, co59);
    b.add_beta_decay(h3, he3);
    b.add_beta_decay(c14, n14);

    // Wire actinide radiative capture (n, gamma) channels (thermal/LWR spectrum-averaged [b])
    b.add_capture(th232, pa233, 7.4);
    b.add_capture(u233, u234, 4.5);
    b.add_capture(u234, u235, 18.0);
    b.add_capture(u235, u236, 9.5);
    b.add_capture(u236, u237, 1.2);
    b.add_capture(u238, u239, 0.85);
    b.add_capture(np237, np238, 30.0);
    b.add_capture(pu238, pu239, 34.0);
    b.add_capture(pu239, pu240, 52.0);
    b.add_capture(pu240, pu241, 80.0);
    b.add_capture(pu241, pu242, 48.0);
    b.add_capture(pu242, pu243, 22.0);
    b.add_capture(am241, am242, 75.0);
    b.add_capture(am243, am244, 50.0);
    b.add_capture(cm242, cm243, 18.0);
    b.add_capture(cm243, cm244, 15.0);
    b.add_capture(cm244, cm245, 16.0);
    b.add_capture(cm245, cm246, 17.0);
    b.add_capture(cm246, cm247, 1.2);
    b.add_capture(cm247, cm248, 20.0);

    // Wire activation captures (n, gamma)
    b.add_capture(fe56, fe57, 2.5);
    b.add_capture(fe57, fe58, 2.4);
    b.add_capture(fe58, fe59, 1.3);
    b.add_capture(co59, co60, 37.2);
    b.add_capture(cr50, cr51, 15.8);
    b.add_capture(mn55, mn56, 13.3);
    b.add_capture(ni58, ni59, 4.5);
    b.add_capture(ni59, ni60, 78.0);
    b.add_capture(ni60, ni61, 2.8);
    b.add_capture(ni61, ni62, 2.5);

    // Wire bimodal fission yields feeding both light and heavy FP chains
    let u235_pairs = [
        (fp_light_heads[4], fp_heavy_heads[6], 0.22), // 95 + 140 = 235
        (fp_light_heads[6], fp_heavy_heads[3], 0.20), // 99 + 135 (Xe-135 chain)
        (fp_light_heads[5], fp_heavy_heads[4], 0.16), // 97 + 137 (Cs-137 chain)
        (fp_light_heads[2], fp_heavy_heads[7], 0.14), // 90 + 143 (Sr-90 chain)
        (fp_light_heads[8], fp_heavy_heads[1], 0.10), // 103 + 131
        (fp_light_heads[0], fp_heavy_heads[9], 0.08), // 85 + 149 (Sm-149 chain)
        (fp_light_heads[3], fp_heavy_heads[5], 0.06), // 93 + 139
        (fp_light_heads[9], fp_heavy_heads[0], 0.04), // 106 + 129
    ];
    let pu239_pairs = [
        (fp_light_heads[7], fp_heavy_heads[3], 0.24), // 100 + 135
        (fp_light_heads[6], fp_heavy_heads[5], 0.20), // 99 + 139
        (fp_light_heads[8], fp_heavy_heads[3], 0.18), // 103 + 135
        (fp_light_heads[4], fp_heavy_heads[7], 0.16), // 95 + 143
        (fp_light_heads[9], fp_heavy_heads[1], 0.12), // 106 + 131
        (fp_light_heads[1], fp_heavy_heads[9], 0.10), // 89 + 149
    ];
    b.add_fission(u235, 48.0, &u235_pairs);
    b.add_fission(u233, 52.0, &u235_pairs);
    b.add_fission(pu239, 95.0, &pu239_pairs);
    b.add_fission(pu241, 110.0, &pu239_pairs);
    b.add_fission(cm245, 85.0, &pu239_pairs);
    b.add_fission(u238, 0.12, &u235_pairs);

    // Verify key reference poisons are present in the 180-nuclide chain
    debug_assert_eq!(b.names.len(), REFERENCE_CHAIN_NUCLIDES);
    debug_assert!(b.find("Xe-135").is_some());
    debug_assert!(b.find("Sm-149").is_some());

    b.finalize()
}

/// Constructs a realistic fresh LEU fuel inventory `[atom/(b*cm)]` matching `chain`
/// (with `U-235`, `U-238`, trace `U-234`, and minor structural steel impurities).
#[must_use]
pub fn build_reference_fresh_fuel_inventory(chain: &MultiCycleChain) -> Vec<f64> {
    let mut inv = vec![0.0_f64; chain.n_nuclides()];
    for (i, name) in chain.names.iter().enumerate() {
        inv[i] = match name.as_str() {
            "U-235" => 9.8e-4,
            "U-238" => 2.22e-2,
            "U-234" | "Mn-55" => 8.0e-6,
            "Fe-56" => 1.5e-4,
            "Cr-50" => 1.2e-5,
            "Co-59" => 2.5e-6,
            "Ni-58" => 2.0e-5,
            _ => 0.0,
        };
    }
    inv
}

// - helpers section                                                                  - //

fn add_isobaric_fp_chain(
    b: &mut ChainBuilder,
    mass_a: u16,
    base_z: u8,
    half_lives: &[f64; 6],
    energies_mev: &[f64; 6],
) -> usize {
    let mut prev = None;
    let mut head = 0_usize;
    for k in 0..6_usize {
        let z = base_z.saturating_add(u8::try_from(k).unwrap_or(0));
        let name = match (mass_a, k) {
            (135, 0) => "Te-135".to_string(),
            (135, 1) => "I-135".to_string(),
            (135, 2) => "Xe-135".to_string(),
            (135, 3) => "Cs-135".to_string(),
            (135, 4) => "Ba-135m".to_string(),
            (135, 5) => "Ba-135".to_string(),
            (149, 0) => "Pr-149".to_string(),
            (149, 1) => "Nd-149".to_string(),
            (149, 2) => "Pm-149".to_string(),
            (149, 3) => "Sm-149".to_string(),
            (149, 4) => "Eu-149m".to_string(),
            (149, 5) => "Eu-149".to_string(),
            (90, 3) => "Sr-90".to_string(),
            (90, 4) => "Y-90".to_string(),
            (90, 5) => "Zr-90".to_string(),
            (137, 4) => "Cs-137".to_string(),
            (137, 5) => "Ba-137".to_string(),
            _ => format!("FP{mass_a}-{k}"),
        };
        // Keep Xe-135 and Sm-149 realistic half-lives for authentic poison/decay behavior.
        let hl = match name.as_str() {
            "I-135" => 6.57 * 3_600.0,
            "Xe-135" => 9.14 * 3_600.0,
            "Pm-149" => 53.08 * 3_600.0,
            "Sm-149" => 0.0,
            "Cs-137" => 30.17 * SECONDS_PER_YEAR,
            "Sr-90" => 28.79 * SECONDS_PER_YEAR,
            _ => half_lives[k],
        };
        let e_mev = if hl > 0.0 { energies_mev[k] } else { 0.0 };
        let idx = b.add_nuclide(&name, z, mass_a, hl, e_mev);
        if k == 0 {
            head = idx;
        }
        if let Some(p) = prev {
            b.add_beta_decay(p, idx);
        }
        prev = Some(idx);
    }
    head
}

fn validate_square_canonical_csr(
    csr: &CsrMatrixF64,
    n: usize,
    label: &str,
) -> Result<(), DepletionError> {
    csr.validate(label)?;
    if u32_to_usize(csr.n_rows) != n || u32_to_usize(csr.n_cols) != n {
        return Err(DepletionError::InvalidInput(format!(
            "{label} dimensions ({}, {}) != ({n}, {n})",
            csr.n_rows, csr.n_cols
        )));
    }
    if !validate_bateman_csr(n, &csr.indptr, &csr.indices) {
        return Err(DepletionError::InvalidInput(format!(
            "{label} failed C9 canonical Bateman CSR invariant"
        )));
    }
    Ok(())
}

fn validate_operation(
    idx: usize,
    op: &CycleOperation,
    n_assemblies: usize,
    n_nuclides: usize,
) -> Result<(), DepletionError> {
    match op {
        CycleOperation::Irradiation {
            dt_s,
            power_mw_per_assembly,
            flux_level,
            n_substeps,
        } => {
            if !dt_s.is_finite() || *dt_s <= 0.0 || *n_substeps == 0 {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: Irradiation requires finite dt_s > 0 and n_substeps >= 1"
                )));
            }
            if power_mw_per_assembly.len() != n_assemblies
                || flux_level.len() != n_assemblies
            {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: Irradiation slice lengths must equal n_assemblies={n_assemblies}"
                )));
            }
            if power_mw_per_assembly
                .iter()
                .any(|&p| !p.is_finite() || p < 0.0)
                || flux_level.iter().any(|&f| !f.is_finite() || f < 0.0)
            {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: Irradiation powers and fluxes must be finite and >= 0"
                )));
            }
        }
        CycleOperation::Cooling { dt_s, n_substeps } => {
            if !dt_s.is_finite() || *dt_s <= 0.0 || *n_substeps == 0 {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: Cooling requires finite dt_s > 0 and n_substeps >= 1"
                )));
            }
        }
        CycleOperation::RefuelShuffle {
            source_slots,
            fresh_inventory,
        } => {
            if !validate_shuffle_map(n_assemblies, source_slots) {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: RefuelShuffle rejected by C55 validate_shuffle_map"
                )));
            }
            if fresh_inventory.len() != n_nuclides
                || fresh_inventory.iter().any(|&v| !v.is_finite() || v < 0.0)
            {
                return Err(DepletionError::InvalidInput(format!(
                    "step {idx}: fresh_inventory must have length {n_nuclides} with finite non-negative entries"
                )));
            }
        }
    }
    Ok(())
}

fn finalize_canonical_csr(
    n: usize,
    triplets: Vec<(u32, u32, f64)>,
) -> Result<CsrMatrixF64, DepletionError> {
    let mut row_counts = vec![0_usize; n];
    for &(r, _, _) in &triplets {
        row_counts[u32_to_usize(r)] += 1;
    }
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut write_pos = Vec::with_capacity(n);
    let mut total = 0_usize;
    for &cnt in &row_counts {
        row_ptr.push(total);
        write_pos.push(total);
        total += cnt;
    }
    row_ptr.push(total);
    drop(row_counts);

    let mut staged = vec![(0_u32, 0.0_f64); total];
    for (r, c, v) in triplets {
        let ri = u32_to_usize(r);
        let pos = write_pos[ri];
        staged[pos] = (c, v);
        write_pos[ri] = pos + 1;
    }
    drop(write_pos);

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(total + n);
    let mut values = Vec::with_capacity(total + n);
    let mut row_buf: Vec<(u32, f64)> = Vec::new();
    for r in 0..n {
        let row_start = indices.len();
        indptr.push(usize_to_u32(row_start)?);
        row_buf.clear();
        row_buf.extend_from_slice(&staged[row_ptr[r]..row_ptr[r + 1]]);
        row_buf.push((usize_to_u32(r)?, 0.0));
        row_buf.sort_unstable_by_key(|&(col, _)| col);
        for &(col, val) in &row_buf {
            if !val.is_finite() {
                return Err(DepletionError::InvalidInput(format!(
                    "non-finite chain entry at row {r}, col {col}"
                )));
            }
            if indices.len() > row_start && indices.last() == Some(&col) {
                if let Some(last) = values.last_mut() {
                    *last += val;
                }
            } else {
                indices.push(col);
                values.push(val);
            }
        }
    }
    indptr.push(usize_to_u32(indices.len())?);
    indices.shrink_to_fit();
    values.shrink_to_fit();
    let n_u32 = usize_to_u32(n)?;
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

fn compute_column_nucleon_residuals(
    csr: &CsrMatrixF64,
    mass_numbers: &[u16],
) -> Vec<f64> {
    let n = mass_numbers.len();
    let mut residuals = vec![0.0_f64; n];
    for (r, &a_u16) in mass_numbers.iter().enumerate() {
        let a_r = f64::from(a_u16);
        let (start, end) = csr_row_range(&csr.indptr, r);
        for k in start..end {
            let c = u32_to_usize(csr.indices[k]);
            residuals[c] += a_r * csr.values[k];
        }
    }
    residuals
}

fn u32_from_index(idx: usize) -> u32 {
    u32::try_from(idx).unwrap_or(0)
}

/// Thermal microscopic radiative capture cross sections `[barns]` for the explicit
/// `Gd-154..Gd-160` burnable-poison capture chain (`2200 m/s` evaluated reference values).
pub const GD_CAPTURE_SIGMA_B: [f64; 7] = [
    85.0,      // Gd-154 (n,g) -> Gd-155
    60_900.0,  // Gd-155 (n,g) -> Gd-156 (giant thermal resonance)
    1.8,       // Gd-156 (n,g) -> Gd-157
    254_000.0, // Gd-157 (n,g) -> Gd-158 (largest thermal capture XS of any stable isotope)
    2.2,       // Gd-158 (n,g) -> Gd-159
    0.0,       // Gd-159 (beta- decays quickly to Tb-159; capture negligible)
    1.4,       // Gd-160 (n,g) -> Gd-161
];

/// Canonical `ZAI` identifiers for `Gd-154..Gd-160`.
pub const GD_CHAIN_ZAIS: [u32; 7] = [
    641_540, 641_550, 641_560, 641_570, 641_580, 641_590, 641_600,
];

/// Result of one depletion step across concentric `Gd2O3` onion rings.
#[derive(Clone, Debug, PartialEq)]
pub struct OnionRingStepResult {
    /// Cumulative burnup `[s]` elapsed.
    pub elapsed_s: f64,
    /// Per-ring `Gd-154..Gd-160` number densities `[atom/(b*cm)]` (`len == n_rings`).
    pub gd_densities: Vec<[f64; 7]>,
    /// Per-ring macroscopic thermal absorption cross section `[cm^-1]`.
    pub macro_abs_cm_inv: Vec<f64>,
}

/// Multi-ring radial burnable-poison depleter integrating the explicit `Gd-154..Gd-160`
/// thermal capture chain with Tone/self-shielded radial flux suppression (producing
/// physical outside-in `Gd-155`/`Gd-157` burnout).
#[derive(Clone, Debug, PartialEq)]
pub struct OnionRingDepleter {
    /// Number of equal-area concentric rings (`5..=10`).
    pub n_rings: usize,
    /// Fuel pellet outer radius `[cm]`.
    pub r_pellet_cm: f64,
    /// Per-ring `Gd-154..Gd-160` atom densities `[atom/(b*cm)]`.
    pub gd_densities: Vec<[f64; 7]>,
}

impl OnionRingDepleter {
    // constructors
    /// Initializes a uniform `Gd2O3`-doped pellet across `n_rings` equal-area rings
    /// using natural gadolinium isotopic abundances (`154: 2.18%`, `155: 14.80%`,
    /// `156: 20.47%`, `157: 15.65%`, `158: 24.84%`, `160: 21.86%`).
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] if ring count is outside `5..=10` or
    /// density/radius is invalid.
    pub fn new_natural_gd(
        n_rings: usize,
        r_pellet_cm: f64,
        total_gd_atom_b_cm: f64,
    ) -> Result<Self, DepletionError> {
        if !(5..=10).contains(&n_rings) {
            return Err(DepletionError::InvalidInput(format!(
                "OnionRingDepleter n_rings must be in 5..=10 (got {n_rings})"
            )));
        }
        if !r_pellet_cm.is_finite()
            || r_pellet_cm <= 0.0
            || !total_gd_atom_b_cm.is_finite()
            || total_gd_atom_b_cm <= 0.0
        {
            return Err(DepletionError::InvalidInput(
                "OnionRingDepleter radius and Gd density must be positive".to_owned(),
            ));
        }
        let abun = [0.0218_f64, 0.1480, 0.2047, 0.1565, 0.2484, 0.0, 0.2186];
        let mut init_ring = [0.0_f64; 7];
        for (dst, &a) in init_ring.iter_mut().zip(abun.iter()) {
            *dst = total_gd_atom_b_cm * a;
        }
        Ok(Self {
            n_rings,
            r_pellet_cm,
            gd_densities: vec![init_ring; n_rings],
        })
    }

    // functions
    /// Advances all concentric rings over `dt_s` seconds under surface thermal flux
    /// `surface_flux_cm2_s` `[n/(cm^2*s)]` using optical-depth self-shielding from the
    /// outer rim inward (outermost ring sees highest flux and burns out first).
    ///
    /// # Errors
    /// Returns [`DepletionError::InvalidInput`] on non-positive `dt_s`, negative flux, or
    /// `n_substeps == 0`.
    pub fn step(
        &mut self,
        surface_flux_cm2_s: f64,
        dt_s: f64,
        n_substeps: usize,
    ) -> Result<OnionRingStepResult, DepletionError> {
        if !surface_flux_cm2_s.is_finite()
            || surface_flux_cm2_s < 0.0
            || !dt_s.is_finite()
            || dt_s <= 0.0
            || n_substeps == 0
        {
            return Err(DepletionError::InvalidInput(
                "invalid OnionRingDepleter step parameters".to_owned(),
            ));
        }
        let h = dt_s / usize_to_f64(n_substeps);
        let nf = usize_to_f64(self.n_rings);
        let radii: Vec<f64> = (0..self.n_rings)
            .map(|k| self.r_pellet_cm * (usize_to_f64(k + 1) / nf).sqrt())
            .collect();
        let dr: Vec<f64> = (0..self.n_rings)
            .map(|k| {
                if k == 0 {
                    radii[0]
                } else {
                    radii[k] - radii[k - 1]
                }
            })
            .collect();
        let mut macro_abs = vec![0.0_f64; self.n_rings];
        for _sub in 0..n_substeps {
            // Compute ring macroscopic thermal absorption cross sections [cm^-1].
            for (r_idx, row) in self.gd_densities.iter().enumerate() {
                let sig_a: f64 = row
                    .iter()
                    .zip(GD_CAPTURE_SIGMA_B.iter())
                    .map(|(&n, &s)| n * s)
                    .sum();
                macro_abs[r_idx] = sig_a;
            }
            // Inward optical attenuation from pellet surface (ring n-1) to center (ring 0).
            let mut tau_from_surf = 0.0_f64;
            for r_idx in (0..self.n_rings).rev() {
                let tau_half = 0.5 * macro_abs[r_idx] * dr[r_idx];
                let phi_r = surface_flux_cm2_s * (-(tau_from_surf + tau_half)).exp();
                tau_from_surf += macro_abs[r_idx] * dr[r_idx];

                let mut cur = self.gd_densities[r_idx];
                // Analytical exponential Euler update for the strictly lower-triangular
                // Gd-154 -> ... -> Gd-160 capture chain preserving non-negativity & atoms.
                for iso in 0..6 {
                    let rate = phi_r * GD_CAPTURE_SIGMA_B[iso] * BARN_TO_CM2;
                    let loss_frac = if rate * h > 50.0 {
                        1.0
                    } else {
                        -((-rate * h).exp_m1())
                    };
                    let burned = cur[iso] * loss_frac;
                    cur[iso] = (cur[iso] - burned).max(0.0);
                    cur[iso + 1] += burned;
                }
                self.gd_densities[r_idx] = cur;
            }
        }
        for (r_idx, row) in self.gd_densities.iter().enumerate() {
            macro_abs[r_idx] = row
                .iter()
                .zip(GD_CAPTURE_SIGMA_B.iter())
                .map(|(&n, &s)| n * s)
                .sum();
        }
        Ok(OnionRingStepResult {
            elapsed_s: dt_s,
            gd_densities: self.gd_densities.clone(),
            macro_abs_cm_inv: macro_abs,
        })
    }
}

// - tests section                                                                    - //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests assert invariants directly on deterministic chains"
)]
mod tests {
    use super::*;

    #[test]
    fn reference_180_chain_satisfies_c56_and_decay_nucleon_balance() {
        let chain = build_reference_180_nuclide_chain().unwrap();
        assert_eq!(chain.n_nuclides(), 180);
        assert!(validate_isotope_chain_dims(
            chain.n_nuclides(),
            &chain.mass_numbers
        ));
        let col_err = chain.nucleon_column_balance_decay();
        assert!(
            col_err < 1.0e-14,
            "pure-decay nucleon column balance error too large: {col_err}"
        );
    }

    #[test]
    fn invalid_shuffle_maps_rejected_by_c55() {
        let chain = build_reference_180_nuclide_chain().unwrap();
        let fresh = build_reference_fresh_fuel_inventory(&chain);
        let init = vec![fresh.clone(); 4];

        // Duplicate source slot
        let dup_sched = MultiCycleSchedule::new(vec![CycleOperation::RefuelShuffle {
            source_slots: vec![0, 0, FRESH_FUEL_SLOT, 2],
            fresh_inventory: fresh.clone(),
        }]);
        assert!(dup_sched.validate(4, chain.n_nuclides()).is_err());

        // Out-of-bounds source slot
        let oob_sched = MultiCycleSchedule::new(vec![CycleOperation::RefuelShuffle {
            source_slots: vec![0, 4, FRESH_FUEL_SLOT, 1],
            fresh_inventory: fresh.clone(),
        }]);
        assert!(oob_sched.validate(4, chain.n_nuclides()).is_err());

        // Wrong length
        let short_sched = MultiCycleSchedule::new(vec![CycleOperation::RefuelShuffle {
            source_slots: vec![0, 1, 2],
            fresh_inventory: fresh.clone(),
        }]);
        assert!(short_sched.validate(4, chain.n_nuclides()).is_err());

        // Driver also rejects invalid shuffle directly
        let driver = MultiCycleDriver::new(chain, DEFAULT_MASS_BALANCE_TOL_REL).unwrap();
        let mut inv =
            FuelBatchInventory::new(driver.chain(), init, DEFAULT_ASSEMBLY_VOLUME_CM3)
                .unwrap();
        assert!(driver.run(&mut inv, &dup_sched).is_err());
        assert!(driver.run(&mut inv, &oob_sched).is_err());
    }

    #[test]
    fn pure_cooling_conserves_nucleons_and_monotonically_reduces_decay_heat() {
        let chain = build_reference_180_nuclide_chain().unwrap();
        let fresh = build_reference_fresh_fuel_inventory(&chain);
        let mut inv = FuelBatchInventory::new(
            &chain,
            vec![fresh.clone()],
            DEFAULT_ASSEMBLY_VOLUME_CM3,
        )
        .unwrap();
        let driver = MultiCycleDriver::new(chain, DEFAULT_MASS_BALANCE_TOL_REL).unwrap();

        // Short irradiation to build short- and long-lived fission products
        let irrad = MultiCycleSchedule::new(vec![CycleOperation::Irradiation {
            dt_s: 90.0 * SECONDS_PER_DAY,
            power_mw_per_assembly: vec![18.0],
            flux_level: vec![2.5e14],
            n_substeps: 3,
        }]);
        driver.run(&mut inv, &irrad).unwrap();

        let heat_at_shutdown = inv.total_decay_heat_w(driver.chain()).unwrap();
        assert!(heat_at_shutdown > 0.0);

        let cooling = MultiCycleSchedule::new(vec![
            CycleOperation::Cooling {
                dt_s: 3_600.0,
                n_substeps: 2,
            },
            CycleOperation::Cooling {
                dt_s: SECONDS_PER_DAY,
                n_substeps: 2,
            },
            CycleOperation::Cooling {
                dt_s: 14.0 * SECONDS_PER_DAY,
                n_substeps: 2,
            },
            CycleOperation::Cooling {
                dt_s: 180.0 * SECONDS_PER_DAY,
                n_substeps: 2,
            },
            CycleOperation::Cooling {
                dt_s: 2.0 * SECONDS_PER_YEAR,
                n_substeps: 2,
            },
        ]);
        let report = driver.run(&mut inv, &cooling).unwrap();
        assert!(
            report.max_mass_balance_err < 1.0e-10,
            "cooling mass balance err {} >= 1e-10",
            report.max_mass_balance_err
        );
        assert_eq!(report.cooling_end_decay_heat_w.len(), 5);
        let mut prev = heat_at_shutdown;
        for &h in &report.cooling_end_decay_heat_w {
            assert!(
                h > 0.0 && h < prev,
                "decay heat did not strictly drop: {h} vs {prev}"
            );
            prev = h;
        }
    }

    #[test]
    fn three_cycle_180_nuclide_benchmark_burnup_and_mass_balance() {
        let chain = build_reference_180_nuclide_chain().unwrap();
        let fresh = build_reference_fresh_fuel_inventory(&chain);
        let n_asm = 4_usize;
        let mut inv = FuelBatchInventory::new(
            &chain,
            vec![fresh.clone(); n_asm],
            DEFAULT_ASSEMBLY_VOLUME_CM3,
        )
        .unwrap();
        let driver = MultiCycleDriver::new(chain, DEFAULT_MASS_BALANCE_TOL_REL).unwrap();

        let cycle_dt = 365.0 * SECONDS_PER_DAY;
        let outage_dt = 30.0 * SECONDS_PER_DAY;
        let schedule = MultiCycleSchedule::new(vec![
            // Cycle 1: 4 fresh assemblies
            CycleOperation::Irradiation {
                dt_s: cycle_dt,
                power_mw_per_assembly: vec![16.0, 17.5, 19.0, 20.5],
                flux_level: vec![2.2e14, 2.4e14, 2.6e14, 2.8e14],
                n_substeps: 4,
            },
            CycleOperation::Cooling {
                dt_s: outage_dt,
                n_substeps: 2,
            },
            // Refuel 1: discharge slot 3 (highest burnup), shuffle 2->3, 1->2, 0->1, fresh->0
            CycleOperation::RefuelShuffle {
                source_slots: vec![FRESH_FUEL_SLOT, 0, 1, 2],
                fresh_inventory: fresh.clone(),
            },
            // Cycle 2
            CycleOperation::Irradiation {
                dt_s: cycle_dt,
                power_mw_per_assembly: vec![16.0, 17.5, 19.0, 20.5],
                flux_level: vec![2.2e14, 2.4e14, 2.6e14, 2.8e14],
                n_substeps: 4,
            },
            CycleOperation::Cooling {
                dt_s: outage_dt,
                n_substeps: 2,
            },
            // Refuel 2: discharge slot 3 (2-cycle fuel), shuffle forward, fresh->0
            CycleOperation::RefuelShuffle {
                source_slots: vec![FRESH_FUEL_SLOT, 0, 1, 2],
                fresh_inventory: fresh.clone(),
            },
            // Cycle 3
            CycleOperation::Irradiation {
                dt_s: cycle_dt,
                power_mw_per_assembly: vec![16.0, 17.5, 19.0, 20.5],
                flux_level: vec![2.2e14, 2.4e14, 2.6e14, 2.8e14],
                n_substeps: 4,
            },
            CycleOperation::Cooling {
                dt_s: outage_dt,
                n_substeps: 2,
            },
            // Refuel 3: discharge slot 3 (3-cycle fuel)
            CycleOperation::RefuelShuffle {
                source_slots: vec![FRESH_FUEL_SLOT, 0, 1, 2],
                fresh_inventory: fresh,
            },
        ]);

        let report = driver.run(&mut inv, &schedule).unwrap();
        assert_eq!(report.discharge_burnups_gwd_thm.len(), 3);
        let d0 = report.discharge_burnups_gwd_thm[0];
        let d1 = report.discharge_burnups_gwd_thm[1];
        let d2 = report.discharge_burnups_gwd_thm[2];
        assert!(
            d0 > 0.0 && d1 > d0 && d2 > d1,
            "discharge burnup did not increase across cycles: {d0}, {d1}, {d2}"
        );
        assert!(
            report.max_mass_balance_err < 1.0e-10,
            "3-cycle mass balance error {} >= 1e-10",
            report.max_mass_balance_err
        );
        assert!(
            report.elapsed < Duration::from_secs(120),
            "3-cycle 180-nuclide run exceeded 2 min: {:?}",
            report.elapsed
        );
        // Verify reuse of precomputed ordering kept dimensions intact
        assert!(driver.symbolic_ordering().is_valid_for(180));
        assert!(
            report
                .cooling_end_decay_heat_w
                .iter()
                .all(|&w| w.is_finite() && w > 0.0)
        );
    }
}
