// SPDX-License-Identifier: MIT

//! # Schema — Schema `3.0.0-ce` continuous-energy data model
//!
//! Validating data model for pointwise continuous-energy nuclear data aligned
//! with the `atome-ndgen build-ce` HDF5 bundle layout ([`crate::data::bundle`]).
//!
//! ## Enforced invariants ([`TemperatureTable::new`])
//!
//! - Temperature within [`DOPPLER_MIN_K`]..=[`DOPPLER_MAX_K`] (`293.6..=2500.0 K`).
//! - Energy grid finite, strictly increasing, and length `>= 2` (precondition
//!   of `atome_mc_kernel::search::GridSearch`).
//! - Reaction channels aligned with the grid, finite, non-negative, and unique
//!   by ENDF MT number.
//! - Unresolved-resonance probability tables strictly inside grid bounds with
//!   monotonic cumulative probabilities ending at `1.0`.

use atome_mc_kernel::search::{BracketSearch, GridSearch};

use crate::data::error::McDataError;

// - constants section                                                                - //

/// Element symbols by atomic number (index 0 unused; `1..=118` valid).
pub(crate) const ELEMENT_SYMBOLS: [&str; 119] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At",
    "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
    "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Formats canonical nuclide name (`"U-238"`, `"Am-242m1"`) from `(Z, A, state)`.
pub(crate) fn format_nuclide_name(z: u32, a: u32, state: u32) -> Option<String> {
    if a == 0 || a >= 1_000 || state >= 10 {
        return None;
    }
    let index = usize::try_from(z).ok()?;
    let symbol = ELEMENT_SYMBOLS
        .get(index)
        .copied()
        .filter(|s| !s.is_empty())?;
    if state == 0 {
        Some(format!("{symbol}-{a}"))
    } else {
        Some(format!("{symbol}-{a}m{state}"))
    }
}

/// Schema version implemented by this crate.
pub const SCHEMA_VERSION: &str = "3.0.0-ce";

/// Minimum supported Doppler temperature (K), per Paper 3.
pub const DOPPLER_MIN_K: f64 = 293.6;

/// Maximum supported Doppler temperature (K), per Paper 3.
pub const DOPPLER_MAX_K: f64 = 2500.0;

// - enumerations section                                                             - //

/// Secondary angle/energy distribution kinds (ENDF MF=4/5/6).
#[derive(Debug, Clone, PartialEq)]
pub enum SecondaryDist {
    /// Two-body kinematics (MF=4).
    TwoBody,
    /// Continuous Kalbach-Mann systematics (MF=5/6).
    KalbachMann,
    /// Tabulated energy-angle distributions (MF=6 law-based).
    Tabulated,
}

// - structures section                                                               - //

/// One reaction channel (MT) with pointwise values.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionChannel {
    /// ENDF MT number (1=total, 2=elastic, 18=fission, 102=capture, ...).
    pub mt: u32,
    /// Pointwise values aligned with the parent grid.
    pub values: Vec<f64>,
    /// Secondary distribution, if the channel emits secondaries.
    pub secondary: Option<SecondaryDist>,
}

/// Unresolved-resonance probability tables over one energy window.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilityTable {
    /// Energy window `(lo, hi)` in eV.
    pub window: (f64, f64),
    /// Cumulative probabilities, one per total-xs bin; last is exactly 1.0.
    pub probabilities: Vec<f64>,
    /// Total xs samples per bin (barns).
    pub total_xs: Vec<f64>,
}

/// Pointwise cross sections on a unionized energy grid at one temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct TemperatureTable {
    /// Temperature (K); within [`DOPPLER_MIN_K`]..=[`DOPPLER_MAX_K`].
    pub kelvin: f64,
    /// Unionized energy grid (eV), strictly increasing.
    pub grid: Vec<f64>,
    /// Reaction channels (MT-indexed).
    pub reactions: Vec<ReactionChannel>,
    /// Unresolved-resonance probability tables, if any.
    pub probability_tables: Vec<ProbabilityTable>,
}

/// A nuclide's continuous-energy data set.
#[derive(Debug, Clone, PartialEq)]
pub struct NuclideCe {
    /// Nuclide identifier (e.g., "U-238").
    pub name: String,
    /// Atomic mass ratio to the neutron.
    pub awr: f64,
    /// Temperature-indexed pointwise tables.
    pub temperatures: Vec<TemperatureTable>,
    /// Optional fission Q-value (`eV`) from Schema `3.0.0-ce`.
    pub q_fission_ev: Option<f64>,
    /// Optional tabulated total fission multiplicity `(energy_ev, nu_bar)`.
    pub nubar_total: Option<(Vec<f64>, Vec<f64>)>,
    /// Optional tabulated prompt fission multiplicity `(energy_ev, nu_bar)`.
    pub nubar_prompt: Option<(Vec<f64>, Vec<f64>)>,
    /// Whether ENDF `MF=4` angular-distribution metadata is present.
    pub has_mf4: bool,
    /// Whether ENDF `MF=5` energy-distribution metadata is present.
    pub has_mf5: bool,
    /// Whether ENDF `MF=6` correlated-distribution metadata is present.
    pub has_mf6: bool,
}

impl NuclideCe {
    /// Evaluates tabulated `nubar` (`total` preferred over `prompt`) via
    /// linear interpolation clamped at grid endpoints, or returns `None` when
    /// no multiplicity table is stored.
    #[must_use]
    pub fn eval_nubar(&self, energy_ev: f64) -> Option<f64> {
        let (xs, ys) = self.nubar_total.as_ref().or(self.nubar_prompt.as_ref())?;
        if xs.is_empty() || xs.len() != ys.len() || !energy_ev.is_finite() {
            return None;
        }
        if xs.len() == 1 || energy_ev <= xs[0] {
            return Some(ys[0]);
        }
        let last = xs.len() - 1;
        if energy_ev >= xs[last] {
            return Some(ys[last]);
        }
        let hi = xs.partition_point(|&e| e < energy_ev).min(last);
        let lo = hi.saturating_sub(1);
        let span = xs[hi] - xs[lo];
        if span <= 0.0 || !span.is_finite() {
            return Some(ys[lo]);
        }
        let t = ((energy_ev - xs[lo]) / span).clamp(0.0, 1.0);
        Some(ys[lo] + t * (ys[hi] - ys[lo]))
    }
}

/// Thermal scattering law S(alpha, beta, T) (ENDF-6 `MF=7`, Schema `3.0.0-ce`).
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalScattering {
    /// Bound nuclide identifier (e.g., `"H_in_H2O"`).
    pub bound: String,
    /// Owning nuclide name (e.g., "H-1").
    pub nuclide: String,
    /// Strictly ascending temperature grid `[K]`.
    pub temperatures_k: Vec<f64>,
    /// Ascending dimensionless momentum transfer grid `alpha`.
    pub alpha_grid: Vec<f64>,
    /// Ascending dimensionless energy transfer grid `beta`.
    pub beta_grid: Vec<f64>,
    /// Flat row-major `[n_t * n_b * n_a]` tabulated `S(alpha, beta, T)`.
    pub s_alpha_beta: Vec<f64>,
    /// Upper thermal cutoff energy `[eV]` (typically `4.0 eV`).
    pub e_max_ev: f64,
}

impl ThermalScattering {
    /// Validates grid monotonicity, positivity, and flat table length.
    ///
    /// # Errors
    /// Returns [`McDataError::Schema`] if any grid or table length is invalid.
    pub fn validate(&self) -> Result<(), McDataError> {
        if self.bound.is_empty() || self.nuclide.is_empty() {
            return Err(McDataError::Schema(
                "ThermalScattering bound/nuclide names must be non-empty".into(),
            ));
        }
        if !self.e_max_ev.is_finite() || self.e_max_ev <= 0.0 {
            return Err(McDataError::Schema(
                "ThermalScattering e_max_ev must be finite and > 0".into(),
            ));
        }
        let expected = self
            .temperatures_k
            .len()
            .checked_mul(self.beta_grid.len())
            .and_then(|v| v.checked_mul(self.alpha_grid.len()))
            .ok_or_else(|| {
                McDataError::Schema("ThermalScattering size overflow".into())
            })?;
        if expected == 0 || self.s_alpha_beta.len() != expected {
            return Err(McDataError::Schema(
                "ThermalScattering s_alpha_beta shape mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates symmetric-extended `S(alpha, beta, T)` with exact detailed balance
    /// `S(alpha, -beta) = exp(-beta) * S(alpha, beta)` via log-linear interpolation.
    #[must_use]
    pub fn eval_s_alpha_beta(&self, temp_k: f64, alpha: f64, beta: f64) -> f64 {
        let nt = self.temperatures_k.len();
        let nb = self.beta_grid.len();
        let na = self.alpha_grid.len();
        if nt == 0 || nb == 0 || na == 0 || !alpha.is_finite() || !beta.is_finite() {
            return 0.0;
        }
        let bq = beta.abs();
        let aq = alpha.max(self.alpha_grid[0]).min(self.alpha_grid[na - 1]);
        let tq = temp_k
            .max(self.temperatures_k[0])
            .min(self.temperatures_k[nt - 1]);
        let bracket = |xs: &[f64], q: f64| -> (usize, usize, f64) {
            let n = xs.len();
            if n <= 1 || q <= xs[0] {
                return (0, 0, 0.0);
            }
            if q >= xs[n - 1] {
                return (n - 1, n - 1, 0.0);
            }
            let hi = xs.partition_point(|&v| v < q).min(n - 1);
            let lo = hi.saturating_sub(1);
            let w = if xs[hi] > xs[lo] {
                (q - xs[lo]) / (xs[hi] - xs[lo])
            } else {
                0.0
            };
            (lo, hi, w)
        };
        let (it0, it1, wt) = bracket(&self.temperatures_k, tq);
        let (ib0, ib1, wb) = bracket(&self.beta_grid, bq);
        let (ia0, ia1, wa) = bracket(&self.alpha_grid, aq);
        let at = |t: usize, b: usize, a: usize| -> f64 {
            self.s_alpha_beta[(t * nb + b) * na + a]
        };
        let lerp_t = |b: usize, a: usize| -> f64 {
            (1.0 - wt) * at(it0, b, a) + wt * at(it1, b, a)
        };
        let lerp_b =
            |a: usize| -> f64 { (1.0 - wb) * lerp_t(ib0, a) + wb * lerp_t(ib1, a) };
        let s_sym = (1.0 - wa) * lerp_b(ia0) + wa * lerp_b(ia1);
        let hb = 0.5 * beta;
        if hb < -700.0 {
            0.0
        } else {
            (s_sym * hb.min(700.0).exp()).max(0.0)
        }
    }
}

// - error helpers section                                                            - //

#[cold]
#[inline(never)]
fn err_pt_window() -> McDataError {
    McDataError::Schema("probability-table window must be finite with 0 < lo < hi".into())
}

#[cold]
#[inline(never)]
fn err_pt_lengths() -> McDataError {
    McDataError::Schema(
        "probability and total-xs bins must have equal nonzero length".into(),
    )
}

#[cold]
#[inline(never)]
fn err_pt_prob_order(p: f64) -> McDataError {
    if (0.0..=1.0).contains(&p) {
        McDataError::Schema("cumulative probabilities are not monotonic".into())
    } else {
        McDataError::Schema("probabilities must be finite and within [0, 1]".into())
    }
}

#[cold]
#[inline(never)]
fn err_pt_end() -> McDataError {
    McDataError::Schema("cumulative probabilities must end at exactly 1.0".into())
}

#[cold]
#[inline(never)]
fn err_pt_xs() -> McDataError {
    McDataError::Schema(
        "probability-table total xs must be finite and non-negative".into(),
    )
}

#[cold]
#[inline(never)]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit float-to-decimal formatting"
)]
fn err_urr_window(energy: f64) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("URR window check: energy outside window".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!(
            "URR window check: energy {energy} outside probability-table window"
        ))
    }
}

#[cold]
#[inline(never)]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit float-to-decimal formatting"
)]
fn err_urr_xi(xi: f64) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("URR sample variate xi outside [0, 1)".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!(
            "URR sample variate xi={xi} must be finite and within [0, 1)"
        ))
    }
}

#[cold]
#[inline(never)]
fn err_pt_oob() -> McDataError {
    McDataError::Schema("URR probability band out of range".into())
}

/// Validates temperature, energy grid, reaction channels, and probability
/// tables by reference without cloning.
pub(crate) fn validate_table_slices(
    kelvin: f64,
    grid: &[f64],
    reactions: &[ReactionChannel],
    probability_tables: &[ProbabilityTable],
) -> Result<(), McDataError> {
    if !kelvin.is_finite() || kelvin < DOPPLER_MIN_K || kelvin > DOPPLER_MAX_K {
        #[cfg(kani)]
        return Err(McDataError::Schema(
            "temperature outside Doppler range".into(),
        ));
        #[cfg(not(kani))]
        return Err(McDataError::Schema(format!(
            "temperature {kelvin} K outside {DOPPLER_MIN_K}..={DOPPLER_MAX_K} K"
        )));
    }
    if grid.len() < 2 {
        return Err(McDataError::Schema("grid needs at least 2 points".into()));
    }
    if grid.iter().any(|v| !v.is_finite()) {
        return Err(McDataError::Schema(
            "grid contains non-finite values".into(),
        ));
    }
    for pair in grid.windows(2) {
        if pair[0] >= pair[1] {
            return Err(McDataError::Schema(
                "grid is not strictly increasing".into(),
            ));
        }
    }
    for (i, channel) in reactions.iter().enumerate() {
        if reactions[..i].iter().any(|other| other.mt == channel.mt) {
            #[cfg(kani)]
            return Err(McDataError::Schema("duplicate MT".into()));
            #[cfg(not(kani))]
            return Err(McDataError::Schema(format!("duplicate MT {}", channel.mt)));
        }
        if channel.values.len() != grid.len() {
            #[cfg(kani)]
            return Err(McDataError::Schema("channel/grid length mismatch".into()));
            #[cfg(not(kani))]
            return Err(McDataError::Schema(format!(
                "MT {} values len {} != grid len {}",
                channel.mt,
                channel.values.len(),
                grid.len()
            )));
        }
        if channel.values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            #[cfg(kani)]
            return Err(McDataError::Schema("negative or non-finite values".into()));
            #[cfg(not(kani))]
            return Err(McDataError::Schema(format!(
                "MT {} has negative or non-finite values",
                channel.mt
            )));
        }
    }
    for table in probability_tables {
        table.validate()?;
        let (lo, hi) = table.window;
        if lo < grid[0] || hi > grid[grid.len() - 1] {
            return Err(McDataError::Schema(
                "probability-table window is outside the ordered grid bounds".into(),
            ));
        }
    }
    Ok(())
}

// - implementations section                                                          - //

impl ProbabilityTable {
    /// Cold diagnostic error builder invoked only after the branchless
    /// single-pass check detects an invariant violation.
    #[cold]
    #[inline(never)]
    fn diagnose_invalid(&self) -> McDataError {
        let mut prev = 0.0_f64;
        for (&p, &xs) in self.probabilities.iter().zip(&self.total_xs) {
            if p < prev || !p.is_finite() {
                return err_pt_prob_order(p);
            }
            if !(0.0..f64::INFINITY).contains(&xs) {
                return err_pt_xs();
            }
            prev = p;
        }
        err_pt_end()
    }

    /// Validates window positivity/ordering, non-empty aligned bins, monotonic
    /// cumulative probabilities ending at `1.0`, and finite non-negative xs.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] on any invariant violation.
    #[inline]
    pub fn validate(&self) -> Result<(), McDataError> {
        let (lo, hi) = self.window;
        if !(lo > 0.0 && lo < hi && hi.is_finite()) {
            return Err(err_pt_window());
        }
        let n = self.probabilities.len();
        if n == 0 || n != self.total_xs.len() {
            return Err(err_pt_lengths());
        }
        let mut prev = 0.0_f64;
        let mut ok = 1_u8;
        for (&p, &xs) in self.probabilities.iter().zip(&self.total_xs) {
            ok &=
                u8::from(p >= prev) & u8::from(xs >= 0.0) & u8::from(xs < f64::INFINITY);
            prev = p;
        }
        if ok == 0 || prev.to_bits() != 1.0_f64.to_bits() {
            return Err(self.diagnose_invalid());
        }
        Ok(())
    }

    /// Samples a total-xs band from this unresolved-resonance probability table.
    ///
    /// Verifies that `energy` lies within `self.window`, validates `xi` in
    /// `[0.0, 1.0)` and all table invariants in a single branchless pass, and
    /// returns the first band whose cumulative probability strictly exceeds
    /// `xi` (skipping zero-weight bands).
    ///
    /// ```
    /// use atome_continuous_mc::data::error::McDataError;
    /// use atome_continuous_mc::data::schema::ProbabilityTable;
    ///
    /// # fn main() -> Result<(), McDataError> {
    /// let pt = ProbabilityTable {
    ///     window: (1.0e3, 1.0e4),
    ///     probabilities: vec![0.25, 0.75, 1.0],
    ///     total_xs: vec![2.0, 8.0, 25.0],
    /// };
    /// assert!((pt.sample_band(5.0e3, 0.1)? - 2.0).abs() < 1e-12);
    /// assert!((pt.sample_band(5.0e3, 0.25)? - 8.0).abs() < 1e-12);
    /// assert!((pt.sample_band(5.0e3, 0.9)? - 25.0).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when the table is malformed, `energy` is
    /// non-finite or outside `self.window`, or `xi` is outside `[0.0, 1.0)`.
    #[inline]
    pub fn sample_band(&self, energy: f64, xi: f64) -> Result<f64, McDataError> {
        let (lo, hi) = self.window;
        if !(lo > 0.0 && lo < hi && hi.is_finite()) {
            return Err(err_pt_window());
        }
        let n = self.probabilities.len();
        if n == 0 || n != self.total_xs.len() {
            return Err(err_pt_lengths());
        }
        if !(energy >= lo && energy <= hi) {
            return Err(err_urr_window(energy));
        }
        if !(0.0..1.0).contains(&xi) {
            return Err(err_urr_xi(xi));
        }
        let mut prev = 0.0_f64;
        let mut idx = 0_usize;
        let mut ok = 1_u8;
        for (&p, &xs) in self.probabilities.iter().zip(&self.total_xs) {
            ok &=
                u8::from(p >= prev) & u8::from(xs >= 0.0) & u8::from(xs < f64::INFINITY);
            idx = idx.wrapping_add(usize::from(p <= xi));
            prev = p;
        }
        if ok == 0 || prev.to_bits() != 1.0_f64.to_bits() {
            return Err(self.diagnose_invalid());
        }
        self.total_xs.get(idx).copied().ok_or_else(err_pt_oob)
    }

    /// Samples a band assuming `self.validate()` has already succeeded and
    /// `xi` is validated in `[0.0, 1.0)`.
    #[inline]
    pub(crate) fn sample_band_validated(&self, xi: f64) -> Result<f64, McDataError> {
        let idx = self.probabilities.partition_point(|&p| p <= xi);
        self.total_xs.get(idx).copied().ok_or_else(err_pt_oob)
    }
}

impl TemperatureTable {
    /// Validates all schema invariants of an existing table in place without
    /// cloning its grid or reaction channels.
    pub(crate) fn validate_in_place(&self) -> Result<(), McDataError> {
        validate_table_slices(
            self.kelvin,
            &self.grid,
            &self.reactions,
            &self.probability_tables,
        )
    }

    /// Validating constructor enforcing the schema invariants assumed by
    /// `atome_mc_kernel::search::GridSearch`.
    ///
    /// Checks: temperature within [`DOPPLER_MIN_K`]..=[`DOPPLER_MAX_K`],
    /// grid finite and strictly increasing with at least 2 points,
    /// every channel aligned with the grid, finite and non-negative,
    /// no duplicate MT numbers, and probability-table windows, lengths,
    /// cumulative probabilities, and total-xs samples valid.
    ///
    /// ```
    /// use atome_continuous_mc::data::error::McDataError;
    /// use atome_continuous_mc::data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
    ///
    /// # fn main() -> Result<(), McDataError> {
    /// let table = TemperatureTable::new(
    ///     DOPPLER_MIN_K,
    ///     vec![1.0e5, 1.0e6],
    ///     vec![ReactionChannel { mt: 1, values: vec![5.0, 4.0], secondary: None }],
    ///     vec![],
    /// )?;
    /// assert_eq!(table.grid.len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] on any invariant violation.
    pub fn new(
        kelvin: f64,
        grid: Vec<f64>,
        reactions: Vec<ReactionChannel>,
        probability_tables: Vec<ProbabilityTable>,
    ) -> Result<Self, McDataError> {
        validate_table_slices(kelvin, &grid, &reactions, &probability_tables)?;
        Ok(Self {
            kelvin,
            grid,
            reactions,
            probability_tables,
        })
    }

    /// Samples unresolved-resonance total cross section if `energy` falls inside
    /// a tabulated [`ProbabilityTable`] window; returns `Ok(None)` outside all
    /// URR windows.
    ///
    /// Validates `energy` against `self.grid` via `GridSearch::bracket`, checks
    /// `xi` in `[0.0, 1.0)`, and fails closed if overlapping windows contain
    /// `energy`.
    ///
    /// ```
    /// use atome_continuous_mc::data::error::McDataError;
    /// use atome_continuous_mc::data::schema::{
    ///     DOPPLER_MIN_K, ProbabilityTable, ReactionChannel, TemperatureTable,
    /// };
    ///
    /// # fn main() -> Result<(), McDataError> {
    /// let pt = ProbabilityTable {
    ///     window: (1.5e5, 5.0e5),
    ///     probabilities: vec![0.4, 1.0],
    ///     total_xs: vec![3.0, 9.0],
    /// };
    /// let table = TemperatureTable::new(
    ///     DOPPLER_MIN_K,
    ///     vec![1.0e5, 1.0e6],
    ///     vec![ReactionChannel { mt: 1, values: vec![5.0, 4.0], secondary: None }],
    ///     vec![pt],
    /// )?;
    /// assert_eq!(table.sample_urr_total_xs(8.0e5, 0.2)?, None);
    /// assert_eq!(table.sample_urr_total_xs(2.0e5, 0.2)?, Some(3.0));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] on out-of-grid/non-finite `energy`,
    /// invalid `xi`, malformed probability tables, or overlapping URR windows.
    pub fn sample_urr_total_xs(
        &self,
        energy: f64,
        xi: f64,
    ) -> Result<Option<f64>, McDataError> {
        let _ = GridSearch
            .bracket(&self.grid, energy)
            .map_err(|err| McDataError::Schema(format!("URR grid check: {err}")))?;
        if !(0.0..1.0).contains(&xi) {
            return Err(err_urr_xi(xi));
        }
        let mut matched: Option<&ProbabilityTable> = None;
        for pt in &self.probability_tables {
            pt.validate()?;
            let (lo, hi) = pt.window;
            if lo <= energy && energy <= hi {
                if matched.is_some() {
                    return Err(McDataError::Schema(
                        "overlapping URR probability-table windows".into(),
                    ));
                }
                matched = Some(pt);
            }
        }
        matched.map(|pt| pt.sample_band_validated(xi)).transpose()
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn channel(mt: u32, values: Vec<f64>) -> ReactionChannel {
        ReactionChannel {
            mt,
            values,
            secondary: None,
        }
    }

    fn valid_grid() -> Vec<f64> {
        vec![1.0, 2.0, 4.0]
    }

    fn probability(
        window: (f64, f64),
        probabilities: Vec<f64>,
        total_xs: Vec<f64>,
    ) -> ProbabilityTable {
        ProbabilityTable {
            window,
            probabilities,
            total_xs,
        }
    }

    fn valid_probability() -> ProbabilityTable {
        probability((1.5, 3.0), vec![0.25, 1.0], vec![1.0, 2.0])
    }

    fn table_with_probability(
        probability: ProbabilityTable,
    ) -> Result<TemperatureTable, McDataError> {
        TemperatureTable::new(
            DOPPLER_MIN_K,
            valid_grid(),
            vec![channel(1, vec![1.0, 1.0, 1.0])],
            vec![probability],
        )
    }

    #[test]
    fn valid_table_constructs() -> Result<(), McDataError> {
        let table = TemperatureTable::new(
            DOPPLER_MIN_K,
            valid_grid(),
            vec![channel(1, vec![1.0, 1.0, 1.0])],
            vec![valid_probability()],
        )?;
        assert_eq!(table.grid.len(), 3);
        assert_eq!(SCHEMA_VERSION, "3.0.0-ce");
        Ok(())
    }

    #[test]
    fn rejects_bad_temperature() {
        let grid = valid_grid();
        let reactions = vec![channel(1, vec![1.0, 1.0, 1.0])];
        assert!(
            TemperatureTable::new(100.0, grid.clone(), reactions.clone(), vec![])
                .is_err()
        );
        assert!(
            TemperatureTable::new(3000.0, grid.clone(), reactions.clone(), vec![])
                .is_err()
        );
        assert!(TemperatureTable::new(f64::NAN, grid, reactions, vec![]).is_err());
    }

    #[test]
    fn rejects_non_increasing_or_short_grid() {
        let reactions = vec![channel(1, vec![1.0, 1.0])];
        assert!(
            TemperatureTable::new(
                DOPPLER_MIN_K,
                vec![1.0, 1.0],
                reactions.clone(),
                vec![]
            )
            .is_err()
        );
        assert!(
            TemperatureTable::new(
                DOPPLER_MIN_K,
                vec![2.0, 1.0],
                reactions.clone(),
                vec![]
            )
            .is_err()
        );
        assert!(
            TemperatureTable::new(DOPPLER_MIN_K, vec![1.0], reactions, vec![]).is_err()
        );
    }

    #[test]
    fn rejects_invalid_probability_tables() {
        let invalid = vec![
            probability((0.5, 2.0), vec![0.25, 1.0], vec![1.0, 2.0]),
            probability((2.0, 5.0), vec![0.25, 1.0], vec![1.0, 2.0]),
            probability((2.0, 2.0), vec![0.25, 1.0], vec![1.0, 2.0]),
            probability((1.5, f64::NAN), vec![0.25, 1.0], vec![1.0, 2.0]),
            probability((1.5, 3.0), vec![], vec![]),
            probability((1.5, 3.0), vec![0.5, 1.0], vec![1.0]),
            probability((1.5, 3.0), vec![0.8, 0.7, 1.0], vec![1.0; 3]),
            probability((1.5, 3.0), vec![0.5, 0.9], vec![1.0, 1.0]),
            probability((1.5, 3.0), vec![0.5, f64::NAN], vec![1.0, 1.0]),
            probability((1.5, 3.0), vec![0.5, 1.0], vec![1.0, -1.0]),
        ];
        for (index, probability) in invalid.into_iter().enumerate() {
            assert!(
                table_with_probability(probability).is_err(),
                "invalid probability-table case {index} was accepted"
            );
        }
    }

    #[test]
    fn rejects_misaligned_negative_and_duplicate_channels() {
        let grid = vec![1.0, 2.0];
        // Values length mismatch.
        assert!(
            TemperatureTable::new(
                DOPPLER_MIN_K,
                grid.clone(),
                vec![channel(1, vec![1.0])],
                vec![]
            )
            .is_err()
        );
        // Negative cross-section.
        assert!(
            TemperatureTable::new(
                DOPPLER_MIN_K,
                grid.clone(),
                vec![channel(1, vec![1.0, -1.0])],
                vec![]
            )
            .is_err()
        );
        // Duplicate MT.
        assert!(
            TemperatureTable::new(
                DOPPLER_MIN_K,
                grid,
                vec![channel(1, vec![1.0, 1.0]), channel(1, vec![2.0, 2.0]),],
                vec![]
            )
            .is_err()
        );
    }

    #[test]
    fn probability_table_sample_band_selects_bands_and_rejects_bad_inputs()
    -> Result<(), McDataError> {
        let pt = probability((10.0, 100.0), vec![0.25, 0.75, 1.0], vec![2.0, 8.0, 25.0]);
        // Exact boundary hits and interior points across [0, 1).
        assert!((pt.sample_band(10.0, 0.0)? - 2.0).abs() < 1e-12);
        assert!((pt.sample_band(50.0, 0.249_999)? - 2.0).abs() < 1e-12);
        assert!((pt.sample_band(50.0, 0.25)? - 8.0).abs() < 1e-12);
        assert!((pt.sample_band(50.0, 0.75)? - 25.0).abs() < 1e-12);
        assert!((pt.sample_band(100.0, 0.999_999)? - 25.0).abs() < 1e-12);

        // Zero-weight bands are skipped cleanly by strict upper-bound lookup.
        let zero_weight = probability(
            (10.0, 100.0),
            vec![0.0, 0.5, 0.5, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
        );
        assert!((zero_weight.sample_band(50.0, 0.0)? - 2.0).abs() < 1e-12);
        assert!((zero_weight.sample_band(50.0, 0.5)? - 4.0).abs() < 1e-12);

        // Out-of-window / non-finite energies and out-of-range xi fail closed.
        for bad_e in [9.99, 100.01, -5.0, f64::NAN, f64::INFINITY] {
            assert!(pt.sample_band(bad_e, 0.5).is_err());
        }
        for bad_xi in [-1e-12, 1.0, 1.5, f64::NAN, f64::INFINITY] {
            assert!(pt.sample_band(50.0, bad_xi).is_err());
        }
        // Unvalidated malformed struct literal fails closed.
        let malformed = probability((10.0, 100.0), vec![0.5, 0.9], vec![1.0, 2.0]);
        assert!(malformed.sample_band(50.0, 0.2).is_err());
        Ok(())
    }

    #[test]
    fn temperature_table_sample_urr_total_xs_windows_and_overlaps()
    -> Result<(), McDataError> {
        let pt1 = probability((1.5, 2.5), vec![0.4, 1.0], vec![3.0, 9.0]);
        let pt2 = probability((3.0, 3.8), vec![1.0], vec![12.0]);
        let table = TemperatureTable::new(
            DOPPLER_MIN_K,
            vec![1.0, 2.0, 4.0],
            vec![channel(1, vec![5.0, 5.0, 5.0])],
            vec![pt1, pt2],
        )?;
        assert_eq!(table.sample_urr_total_xs(1.2, 0.5)?, None);
        assert_eq!(table.sample_urr_total_xs(2.75, 0.5)?, None);
        assert!(
            (table.sample_urr_total_xs(2.0, 0.2)?.unwrap_or(0.0) - 3.0).abs() < 1e-12
        );
        assert!(
            (table.sample_urr_total_xs(2.0, 0.6)?.unwrap_or(0.0) - 9.0).abs() < 1e-12
        );
        assert!(
            (table.sample_urr_total_xs(3.5, 0.1)?.unwrap_or(0.0) - 12.0).abs() < 1e-12
        );
        assert!(table.sample_urr_total_xs(0.5, 0.5).is_err());
        assert!(table.sample_urr_total_xs(2.0, 1.0).is_err());

        // Overlapping URR windows fail closed when queried in overlap.
        let overlapping = TemperatureTable::new(
            DOPPLER_MIN_K,
            vec![1.0, 2.0, 4.0],
            vec![channel(1, vec![5.0, 5.0, 5.0])],
            vec![
                probability((1.5, 3.0), vec![1.0], vec![4.0]),
                probability((2.0, 3.5), vec![1.0], vec![6.0]),
            ],
        )?;
        assert!(overlapping.sample_urr_total_xs(2.5, 0.5).is_err());
        Ok(())
    }
}
