// SPDX-License-Identifier: MIT

//! # XS — pointwise and macroscopic cross-section lookup
//!
//! Linear-interpolation micro/macro lookup ([`TableLookup`]), sorted
//! deduplicated unionized-grid construction ([`union_grid`]), and
//! mixture evaluation across a shared grid ([`TableLookup::macro_xs_on_grid`]).
//!
//! All energy-bracket searches delegate to `atome_mc_kernel::search::GridSearch`
//! (proved in Rocq `L1_MC_XsSearch.v` and bounded in Kani).
//!
//! ## Physical invariants
//!
//! - Absorption sums fission (MT 18), radiative capture (MT 102), and charged-
//!   particle channels (MT 103–107; see [`ABSORPTION_MTS`]).
//! - Non-finite or negative atom densities fail closed.
//! - Absorption exceeding total beyond [`ABSORPTION_ROUNDOFF_RTOL`] fails
//!   closed; roundoff-sized excesses are clamped so `Sigma_f <= Sigma_a <= Sigma_t`.

use atome_mc_kernel::search::{Bracket, BracketSearch, GridSearch, LogHashGrid};

use crate::data::error::McDataError;
use crate::data::schema::{ReactionChannel, TemperatureTable};

// - constants section                                                                - //

/// Absorption channels summed by [`XsLookup::macro_xs`].
///
/// MT 18 is fission, MT 102 is radiative capture, and MT 103–107 are
/// `(n,p)`, `(n,d)`, `(n,t)`, `(n,3He)`, and `(n,alpha)` respectively.
pub const ABSORPTION_MTS: [u32; 7] = [18, 102, 103, 104, 105, 106, 107];

/// Relative excess of absorption over total attributed to f64 summation.
///
/// This is a roundoff allowance, not a physical uncertainty. Larger
/// excesses remain schema errors; accepted excesses are clamped to total.
pub const ABSORPTION_ROUNDOFF_RTOL: f64 = 1e-12;

// - union grid functions section                                                     - //

/// Linear two-way merge of two strictly increasing finite slices with
/// bit-exact deduplication.
fn merge_two_sorted_grids(a: &[f64], b: &[f64]) -> Result<Vec<f64>, McDataError> {
    let mut out = vec![0.0_f64; a.len() + b.len()];
    let mut len = 0_usize;
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut prev = f64::NEG_INFINITY;
    let mut prev_bits = f64::NEG_INFINITY.to_bits();
    let mut has_prev = false;
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        let val = if va.to_bits() == vb.to_bits() {
            i += 1;
            j += 1;
            va
        } else if va < vb {
            i += 1;
            va
        } else {
            j += 1;
            vb
        };
        if has_prev {
            let bits = val.to_bits();
            if bits == prev_bits {
                continue;
            }
            if prev >= val {
                return Err(McDataError::Schema(
                    "union grid is not strictly increasing".into(),
                ));
            }
            prev = val;
            prev_bits = bits;
        } else {
            prev = val;
            prev_bits = val.to_bits();
            has_prev = true;
        }
        if let Some(slot) = out.get_mut(len) {
            *slot = val;
            len += 1;
        }
    }
    let tail = if i < a.len() { &a[i..] } else { &b[j..] };
    for &val in tail {
        if has_prev {
            let bits = val.to_bits();
            if bits == prev_bits {
                continue;
            }
            if prev >= val {
                return Err(McDataError::Schema(
                    "union grid is not strictly increasing".into(),
                ));
            }
            prev = val;
            prev_bits = bits;
        } else {
            prev = val;
            prev_bits = val.to_bits();
            has_prev = true;
        }
        if let Some(slot) = out.get_mut(len) {
            *slot = val;
            len += 1;
        }
    }
    out.truncate(len);
    if out.len() < 2 {
        return Err(McDataError::Schema(
            "union grid needs at least two distinct energies".into(),
        ));
    }
    Ok(out)
}

fn is_strictly_increasing_finite(slice: &[f64]) -> bool {
    let Some(&first) = slice.first() else {
        return true;
    };
    let Some(&last) = slice.last() else {
        return true;
    };
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    let mut i = 1_usize;
    while i < slice.len() {
        if !matches!(
            slice[i - 1].partial_cmp(&slice[i]),
            Some(core::cmp::Ordering::Less)
        ) {
            return false;
        }
        i += 1;
    }
    true
}

/// Builds the unionized energy grid over all supplied tables (MC-2
/// task 4): the sorted set of every tabulated energy, with exact
/// duplicates (bit-identical `f64`) removed.
///
/// The result satisfies the same invariants the schema enforces on
/// single tables: at least two points, all finite, strictly
/// increasing — the precondition of the verified bracket search.
///
/// # Errors
///
/// Returns [`McDataError::Schema`] when `tables` is empty, the union
/// has fewer than two distinct energies, or any energy is
/// non-finite/not strictly increasing after the merge (e.g. `-0.0`
/// vs `0.0` bit-distinct duplicates).
///
/// ```
/// use atome_continuous_mc::data::error::McDataError;
/// use atome_continuous_mc::data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
/// use atome_continuous_mc::data::xs::union_grid;
///
/// # fn main() -> Result<(), McDataError> {
/// let table = |grid: Vec<f64>| {
///     TemperatureTable::new(
///         DOPPLER_MIN_K,
///         grid,
///         vec![ReactionChannel { mt: 1, values: vec![1.0; 3], secondary: None }],
///         vec![],
///     )
/// };
/// let a = table(vec![1.0e5, 1.0e6, 1.0e7])?;
/// let b = table(vec![5.0e4, 1.0e6, 2.0e7])?;
/// // Sorted merge with exact duplicates removed.
/// assert_eq!(union_grid(&[a, b])?, vec![5.0e4, 1.0e5, 1.0e6, 1.0e7, 2.0e7]);
/// # Ok(())
/// # }
/// ```
pub fn union_grid(tables: &[TemperatureTable]) -> Result<Vec<f64>, McDataError> {
    if tables.is_empty() {
        return Err(McDataError::Schema(
            "union grid needs at least one table".into(),
        ));
    }
    if let [first, second] = tables
        && is_strictly_increasing_finite(&first.grid)
        && is_strictly_increasing_finite(&second.grid)
    {
        return merge_two_sorted_grids(&first.grid, &second.grid);
    }
    let total_len: usize = tables.iter().map(|table| table.grid.len()).sum();
    let mut energies = vec![0.0_f64; total_len];
    let mut offset = 0_usize;
    for table in tables {
        let end = offset + table.grid.len();
        energies[offset..end].copy_from_slice(&table.grid);
        offset = end;
    }
    #[cfg(not(kani))]
    {
        energies.sort_unstable_by(f64::total_cmp);
        energies.dedup_by(|a, b| a.to_bits() == b.to_bits());
    }
    #[cfg(kani)]
    {
        for i in 1..energies.len() {
            let mut j = i;
            while j > 0 && energies[j - 1].total_cmp(&energies[j]).is_gt() {
                energies.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut write = 0_usize;
        for read in 0..energies.len() {
            if write == 0 || energies[read].to_bits() != energies[write - 1].to_bits() {
                energies[write] = energies[read];
                write += 1;
            }
        }
        energies.truncate(write);
    }
    if energies.len() < 2 {
        return Err(McDataError::Schema(
            "union grid needs at least two distinct energies".into(),
        ));
    }
    if let Some(&first) = energies.first()
        && !first.is_finite()
    {
        return Err(McDataError::Schema(
            "union grid contains non-finite energies".into(),
        ));
    }
    let mut i = 1_usize;
    while i < energies.len() {
        if !energies[i].is_finite() {
            return Err(McDataError::Schema(
                "union grid contains non-finite energies".into(),
            ));
        }
        if energies[i - 1] >= energies[i] {
            return Err(McDataError::Schema(
                "union grid is not strictly increasing".into(),
            ));
        }
        i += 1;
    }
    Ok(energies)
}

// - structures section                                                               - //

/// Macroscopic (mixture) cross sections at one energy.
#[derive(Debug, Clone, PartialEq)]
pub struct MacroXs {
    /// Total macroscopic xs (1/cm).
    pub total: f64,
    /// Absorption macroscopic xs (1/cm).
    pub absorption: f64,
    /// Fission macroscopic xs (1/cm), if fissile.
    pub fission: Option<f64>,
}

/// Material mixture: atom densities per nuclide.
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    /// Material identifier.
    pub id: u32,
    /// `(nuclide index, atom density in atoms/(barn·cm))` pairs.
    pub nuclides: Vec<(u32, f64)>,
}

// - traits section                                                                   - //

/// Cross-section lookup (micro and macro).
pub trait XsLookup {
    /// Returns the grid bracket used for a lookup at energy `e`
    /// (verified binary search, contract C2 — see
    /// `atome-mc-kernel::search`).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when `e` is outside the grid.
    fn bracket_for(
        &self,
        table: &TemperatureTable,
        e: f64,
    ) -> Result<Bracket, McDataError>;

    /// Micro xs for one reaction channel at energy `e` (eV).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when `mt` is absent from the table
    /// or `e` is outside the grid.
    fn micro(
        &self,
        table: &TemperatureTable,
        mt: u32,
        e: f64,
    ) -> Result<f64, McDataError>;

    /// Macro xs for a material at energy `e` (eV).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when a nuclide index cannot be
    /// resolved, a density is invalid, or the resulting xs are inconsistent.
    fn macro_xs(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        e: f64,
    ) -> Result<MacroXs, McDataError>;
}

// - lookup implementation section                                                    - //

/// Grid-search-backed lookup engine (impl target for [`XsLookup`]).
///
/// ```
/// use atome_continuous_mc::data::error::McDataError;
/// use atome_continuous_mc::data::toy;
/// use atome_continuous_mc::data::xs::{TableLookup, XsLookup};
///
/// # fn main() -> Result<(), McDataError> {
/// let tables = vec![toy::absorber_table()?];
/// let xs = TableLookup.macro_xs(&toy::slab_material(), &tables, 1.0e6)?;
/// assert!((xs.total - 0.025).abs() < 1e-12);
/// assert!((xs.absorption - 0.025).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct TableLookup;

#[cold]
fn err_invalid_density() -> McDataError {
    McDataError::Schema("material density must be finite and non-negative".into())
}

#[cold]
fn err_invalid_macro_xs() -> McDataError {
    McDataError::Schema("macroscopic xs must be finite and non-negative".into())
}

#[cold]
fn err_absorption_exceeds_total() -> McDataError {
    McDataError::Schema("absorption exceeds total beyond f64 roundoff tolerance".into())
}

#[inline]
fn validate_density(density: f64) -> Result<(), McDataError> {
    if !(0.0..f64::INFINITY).contains(&density) {
        return Err(err_invalid_density());
    }
    Ok(())
}

#[inline]
fn clamp_absorption(total: f64, absorption: f64) -> Result<f64, McDataError> {
    if !(0.0..f64::INFINITY).contains(&total)
        || !(0.0..f64::INFINITY).contains(&absorption)
    {
        return Err(err_invalid_macro_xs());
    }
    let tolerance = ABSORPTION_ROUNDOFF_RTOL * total;
    if absorption - total > tolerance {
        return Err(err_absorption_exceeds_total());
    }
    Ok(absorption.min(total))
}

#[cold]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit integer/error formatting"
)]
fn err_non_finite_interp(mt: u32) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("MT interpolation is not finite".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!("MT {mt} interpolation is not finite"))
    }
}

#[cold]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit error formatting"
)]
fn err_interp(err: &atome_mc_kernel::error::McError) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("interpolation failed".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!("interpolation: {err}"))
    }
}

#[cold]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit error formatting"
)]
fn err_bracket(err: &atome_mc_kernel::error::McError) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("bracket search failed".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!("bracket search: {err}"))
    }
}

#[cold]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit integer formatting"
)]
fn err_nuclide_oob(nuclide_index: u32) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("nuclide index out of range".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!("nuclide index {nuclide_index} out of range"))
    }
}

#[cold]
#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit integer formatting"
)]
fn err_missing_mt(mt: u32) -> McDataError {
    #[cfg(kani)]
    {
        McDataError::Schema("MT absent from table".into())
    }
    #[cfg(not(kani))]
    {
        McDataError::Schema(format!("MT {mt} absent from table"))
    }
}

impl TableLookup {
    /// Interpolates one channel at an already computed bracket.
    #[inline]
    fn interpolate_channel(
        table: &TemperatureTable,
        channel: &ReactionChannel,
        bracket: &Bracket,
    ) -> Result<f64, McDataError> {
        let value = GridSearch
            .interpolate(&table.grid, &channel.values, bracket)
            .map_err(|err| err_interp(&err))?;
        if !value.is_finite() {
            return Err(err_non_finite_interp(channel.mt));
        }
        Ok(value)
    }

    /// Mandatory micro channel at an already computed bracket.
    #[inline]
    fn micro_at_bracket(
        table: &TemperatureTable,
        mt: u32,
        bracket: &Bracket,
    ) -> Result<f64, McDataError> {
        let channel = table
            .reactions
            .iter()
            .find(|c| c.mt == mt)
            .ok_or_else(|| err_missing_mt(mt))?;
        Self::interpolate_channel(table, channel, bracket)
    }

    /// Optional micro channel at an already computed bracket.
    #[inline]
    fn micro_option_at_bracket(
        table: &TemperatureTable,
        mt: u32,
        bracket: &Bracket,
    ) -> Result<Option<f64>, McDataError> {
        let Some(channel) = table.reactions.iter().find(|c| c.mt == mt) else {
            return Ok(None);
        };
        Self::interpolate_channel(table, channel, bracket).map(Some)
    }

    /// Macroscopic xs for one MT over the whole mixture (1/cm); channels
    /// absent from every nuclide contribute zero.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when a nuclide index cannot be
    /// resolved, a density is invalid, or `e` is outside a grid.
    #[inline]
    pub fn macro_xs_mt(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        mt: u32,
        e: f64,
    ) -> Result<f64, McDataError> {
        let mut sum = 0.0;
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            let bracket = self.bracket_for(table, e)?;
            if let Some(micro) = Self::micro_option_at_bracket(table, mt, &bracket)? {
                sum += density * micro;
            }
        }
        if !sum.is_finite() {
            return Err(McDataError::Schema(
                "macroscopic cross-section sum is not finite".into(),
            ));
        }
        Ok(sum)
    }

    /// Macroscopic xs for one MT at every point of a (unionized) grid
    /// (MC-2 task 4): each nuclide is interpolated on its own table
    /// grid at every union energy, then density-weighted and summed.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when the grid is invalid
    /// (fewer than two points, non-finite, not strictly increasing)
    /// or any per-energy lookup fails.
    pub fn macro_xs_on_grid(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        grid: &[f64],
        mt: u32,
    ) -> Result<Vec<f64>, McDataError> {
        if grid.len() < 2 {
            return Err(McDataError::Schema(
                "macro-xs grid needs at least 2 points".into(),
            ));
        }
        if !grid[0].is_finite() {
            return Err(McDataError::Schema(
                "macro-xs grid contains non-finite energies".into(),
            ));
        }
        let mut idx = 1_usize;
        while idx < grid.len() {
            if !grid[idx].is_finite() {
                return Err(McDataError::Schema(
                    "macro-xs grid contains non-finite energies".into(),
                ));
            }
            if grid[idx - 1] >= grid[idx] {
                return Err(McDataError::Schema(
                    "macro-xs grid is not strictly increasing".into(),
                ));
            }
            idx += 1;
        }
        let mut out = vec![0.0_f64; grid.len()];
        let grid_first = grid[0];
        let grid_last = grid[grid.len() - 1];
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            if table.grid.len() < 2 {
                return Err(McDataError::Schema(
                    "bracket search: search error: grid needs at least 2 points".into(),
                ));
            }
            let t_last = table.grid.len() - 1;
            if grid_first < table.grid[0] || grid_last > table.grid[t_last] {
                return Err(McDataError::Schema(
                    "bracket search: search error: energy outside grid range".into(),
                ));
            }
            let channel = table.reactions.iter().find(|c| c.mt == mt);
            // Both `grid` and `table.grid` are strictly increasing, so a
            // monotonic cursor locates every bracket in O(|grid| + |table.grid|)
            // with bit-identical `(lo, hi, t)` to `GridSearch::bracket`.
            let mut lo = 0_usize;
            for (slot, &energy) in out.iter_mut().zip(grid) {
                while lo + 1 < t_last && table.grid[lo + 1] <= energy {
                    lo += 1;
                }
                let hi = lo + 1;
                let g0 = table.grid[lo];
                let g1 = table.grid[hi];
                let bracket = if g0 <= energy && energy <= g1 && g1 > g0 {
                    Bracket {
                        lo,
                        hi,
                        t: ((energy - g0) / (g1 - g0)).clamp(0.0, 1.0),
                    }
                } else {
                    self.bracket_for(table, energy)?
                };
                if let Some(ch) = channel {
                    let micro = Self::interpolate_channel(table, ch, &bracket)?;
                    *slot += density * micro;
                }
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(McDataError::Schema(
                "macroscopic cross-section sum is not finite".into(),
            ));
        }
        Ok(out)
    }

    #[inline]
    fn accumulate_nuclide_macro_xs(
        table: &TemperatureTable,
        bracket: &Bracket,
        density: f64,
        total: &mut f64,
        absorption: &mut f64,
        fission: &mut Option<f64>,
    ) -> Result<(), McDataError> {
        let mut total_ch: Option<&ReactionChannel> = None;
        let mut fission_ch: Option<&ReactionChannel> = None;
        let mut capture_ch: Option<&ReactionChannel> = None;
        let mut charged_chs: [Option<&ReactionChannel>; 5] = [None; 5];
        let mut has_charged = false;
        for ch in &table.reactions {
            let mt = ch.mt;
            if mt == 1 {
                total_ch = Some(ch);
            } else if mt == 18 {
                fission_ch = Some(ch);
            } else if mt == 102 {
                capture_ch = Some(ch);
            } else if (103..=107).contains(&mt) {
                let slot = usize::try_from(mt - 103).unwrap_or(0);
                if let Some(target) = charged_chs.get_mut(slot) {
                    *target = Some(ch);
                    has_charged = true;
                }
            }
        }
        let total_channel = total_ch.ok_or_else(|| err_missing_mt(1))?;
        *total += density * Self::interpolate_channel(table, total_channel, bracket)?;
        if let Some(ch) = fission_ch {
            let prod = density * Self::interpolate_channel(table, ch, bracket)?;
            *absorption += prod;
            *fission = Some(fission.unwrap_or(0.0) + prod);
        }
        if let Some(ch) = capture_ch {
            *absorption += density * Self::interpolate_channel(table, ch, bracket)?;
        }
        if has_charged {
            for ch in charged_chs.into_iter().flatten() {
                *absorption += density * Self::interpolate_channel(table, ch, bracket)?;
            }
        }
        Ok(())
    }
}

impl XsLookup for TableLookup {
    #[inline]
    fn bracket_for(
        &self,
        table: &TemperatureTable,
        e: f64,
    ) -> Result<Bracket, McDataError> {
        GridSearch
            .bracket(&table.grid, e)
            .map_err(|err| err_bracket(&err))
    }

    #[inline]
    fn micro(
        &self,
        table: &TemperatureTable,
        mt: u32,
        e: f64,
    ) -> Result<f64, McDataError> {
        let bracket = self.bracket_for(table, e)?;
        Self::micro_at_bracket(table, mt, &bracket)
    }

    #[inline]
    fn macro_xs(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        e: f64,
    ) -> Result<MacroXs, McDataError> {
        // Units: atoms/(barn·cm) x barns = 1/cm (the barn cancels).
        let mut total = 0.0;
        let mut absorption = 0.0;
        let mut fission: Option<f64> = None;
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            // One binary search and one reaction scan per nuclide; channels
            // are summed in exact ABSORPTION_MTS = [18, 102, 103..=107] order
            // to preserve bit-identical IEEE-754 accumulation.
            let bracket = match GridSearch.bracket(&table.grid, e) {
                Ok(b) => b,
                Err(err) => return Err(err_bracket(&err)),
            };
            Self::accumulate_nuclide_macro_xs(
                table,
                &bracket,
                density,
                &mut total,
                &mut absorption,
                &mut fission,
            )?;
        }
        let absorption = clamp_absorption(total, absorption)?;
        // Preserve Sigma_f <= Sigma_a <= Sigma_t after roundoff clamping.
        let fission = fission.map(|value| value.min(absorption));
        Ok(MacroXs {
            total,
            absorption,
            fission,
        })
    }
}

// - hashed and compact lookup section                                                - //

/// Default equal-lethargy hash bin count capping per-table index memory.
const DEFAULT_HASH_BINS_CAP: usize = 16_384;

/// Per-table [`LogHashGrid`] accelerator delivering `O(M)` macroscopic XS
/// lookups (instead of `O(M log N)`) with `0` ULP bit-identical results vs
/// [`TableLookup`].
#[derive(Debug, Clone, PartialEq)]
pub struct HashedTableLookup {
    hashes: Vec<LogHashGrid>,
}

impl HashedTableLookup {
    /// Builds one [`LogHashGrid`] per table with `n_bins` equal-lethargy bins.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when any table grid fails hash
    /// construction.
    pub fn build(tables: &[TemperatureTable], n_bins: u32) -> Result<Self, McDataError> {
        let mut hashes = Vec::with_capacity(tables.len());
        for table in tables {
            let hash = LogHashGrid::build(&table.grid, n_bins)
                .map_err(|err| err_bracket(&err))?;
            hashes.push(hash);
        }
        Ok(Self { hashes })
    }

    /// Builds one [`LogHashGrid`] per table using `grid.len().clamp(1, 16384)`
    /// equal-lethargy bins.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when any table grid fails hash
    /// construction.
    pub fn build_default(tables: &[TemperatureTable]) -> Result<Self, McDataError> {
        let mut hashes = Vec::with_capacity(tables.len());
        for table in tables {
            let bins = u32::try_from(table.grid.len().clamp(1, DEFAULT_HASH_BINS_CAP))
                .unwrap_or(16_384);
            let hash =
                LogHashGrid::build(&table.grid, bins).map_err(|err| err_bracket(&err))?;
            hashes.push(hash);
        }
        Ok(Self { hashes })
    }

    /// Returns the bracket containing `e` for table `table_index` using its
    /// prebuilt [`LogHashGrid`] (`0` ULP bit-identical to [`GridSearch`]).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when `e` is out of range or invalid.
    #[inline]
    pub fn bracket_for(
        &self,
        table_index: usize,
        table: &TemperatureTable,
        e: f64,
    ) -> Result<Bracket, McDataError> {
        let res = match self.hashes.get(table_index) {
            Some(hash) => hash.bracket(&table.grid, e),
            None => GridSearch.bracket(&table.grid, e),
        };
        res.map_err(|err| err_bracket(&err))
    }

    /// Macroscopic xs for one MT over the mixture using hashed `O(1)` lookup
    /// per nuclide (`0` ULP bit-identical to [`TableLookup::macro_xs_mt`]).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when a nuclide index is out of range,
    /// a density is invalid, or `e` is outside a grid.
    #[inline]
    pub fn macro_xs_mt(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        mt: u32,
        e: f64,
    ) -> Result<f64, McDataError> {
        let mut sum = 0.0;
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            let bracket = self.bracket_for(index, table, e)?;
            if let Some(micro) =
                TableLookup::micro_option_at_bracket(table, mt, &bracket)?
            {
                sum += density * micro;
            }
        }
        if !sum.is_finite() {
            return Err(McDataError::Schema(
                "macroscopic cross-section sum is not finite".into(),
            ));
        }
        Ok(sum)
    }

    /// Macroscopic xs bundle `(total, absorption, fission)` using hashed `O(1)`
    /// lookup per nuclide (`0` ULP bit-identical to [`TableLookup::macro_xs`]).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when a nuclide index is out of range,
    /// a density is invalid, or resulting xs are inconsistent.
    #[inline]
    pub fn macro_xs(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        e: f64,
    ) -> Result<MacroXs, McDataError> {
        let mut total = 0.0;
        let mut absorption = 0.0;
        let mut fission: Option<f64> = None;
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            let bracket = self.bracket_for(index, table, e)?;
            TableLookup::accumulate_nuclide_macro_xs(
                table,
                &bracket,
                density,
                &mut total,
                &mut absorption,
                &mut fission,
            )?;
        }
        let absorption = clamp_absorption(total, absorption)?;
        let fission = fission.map(|value| value.min(absorption));
        Ok(MacroXs {
            total,
            absorption,
            fission,
        })
    }

    /// Heap and struct memory footprint of all per-table hash indices (bytes).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self
                .hashes
                .iter()
                .map(LogHashGrid::memory_bytes)
                .sum::<usize>()
    }
}

/// Compact `u32` double-indexed unionized energy grid for multi-nuclide
/// mixtures: stores one shared `union_grid`, one [`LogHashGrid`], and a
/// compact row-major `nuclide_indices[nuclide * union_len + u_idx]` pointer
/// table (`4` bytes/entry vs `32+` bytes/entry for duplicated per-material
/// channel arrays).
#[derive(Debug, Clone, PartialEq)]
pub struct CompactUnionMaterialTable {
    union_grid: Vec<f64>,
    hash_grid: LogHashGrid,
    n_nuclides: usize,
    nuclide_indices: Vec<u32>,
}

impl CompactUnionMaterialTable {
    /// Builds a compact double-indexed union table across all supplied
    /// `tables` using `n_bins` equal-lethargy hash bins.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when union-grid construction fails,
    /// `hash_grid` validation fails, or any table length exceeds `u32::MAX`.
    pub fn build(tables: &[TemperatureTable], n_bins: u32) -> Result<Self, McDataError> {
        let union = union_grid(tables)?;
        let hash_grid =
            LogHashGrid::build(&union, n_bins).map_err(|err| err_bracket(&err))?;
        let union_len = union.len();
        let n_nuclides = tables.len();
        let total_entries = n_nuclides.checked_mul(union_len).ok_or_else(|| {
            McDataError::Schema("double-index table size overflow".into())
        })?;
        let mut nuclide_indices = Vec::with_capacity(total_entries);
        for table in tables {
            if table.grid.len() < 2 {
                return Err(McDataError::Schema(
                    "table grid needs at least 2 points".into(),
                ));
            }
            if u32::try_from(table.grid.len()).is_err() {
                return Err(McDataError::Schema("table grid length exceeds u32".into()));
            }
            let t_last = table.grid.len() - 1;
            let mut cursor = 0_usize;
            for &energy in &union {
                while cursor + 1 < t_last && table.grid[cursor + 1] <= energy {
                    cursor += 1;
                }
                let ptr = u32::try_from(cursor).unwrap_or(0);
                nuclide_indices.push(ptr);
            }
        }
        Ok(Self {
            union_grid: union,
            hash_grid,
            n_nuclides,
            nuclide_indices,
        })
    }

    /// Evaluates macroscopic xs for `material` at energy `e` using a single
    /// [`LogHashGrid`] lookup on `union_grid` followed by `O(1)` `u32` pointer
    /// dereferences per nuclide (`0` ULP bit-identical to [`TableLookup`]).
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] when `e` is out of range, a nuclide
    /// index cannot be resolved, a density is invalid, or xs are inconsistent.
    #[inline]
    pub fn macro_xs_at(
        &self,
        material: &Material,
        tables: &[TemperatureTable],
        e: f64,
    ) -> Result<MacroXs, McDataError> {
        let ub = self
            .hash_grid
            .bracket(&self.union_grid, e)
            .map_err(|err| err_bracket(&err))?;
        let union_len = self.union_grid.len();
        let mut total = 0.0;
        let mut absorption = 0.0;
        let mut fission: Option<f64> = None;
        for &(nuclide_index, density) in &material.nuclides {
            validate_density(density)?;
            let index = usize::try_from(nuclide_index).map_err(|_| {
                McDataError::Schema("nuclide index does not fit usize".into())
            })?;
            if index >= self.n_nuclides {
                return Err(err_nuclide_oob(nuclide_index));
            }
            let table = tables
                .get(index)
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            if table.grid.len() < 2 {
                return Err(McDataError::Schema(
                    "bracket search: search error: grid needs at least 2 points".into(),
                ));
            }
            let t_last = table.grid.len() - 1;
            if e < table.grid[0] || e > table.grid[t_last] {
                return Err(McDataError::Schema(
                    "bracket search: search error: energy outside grid range".into(),
                ));
            }
            let ptr_offset = index * union_len + ub.lo;
            let raw_lo = self
                .nuclide_indices
                .get(ptr_offset)
                .copied()
                .ok_or_else(|| err_nuclide_oob(nuclide_index))?;
            let mut lo = usize::try_from(raw_lo).unwrap_or(0).min(t_last - 1);
            if lo + 1 < t_last && table.grid[lo + 1] <= e {
                lo += 1;
            }
            let hi = lo + 1;
            let g0 = table.grid[lo];
            let g1 = table.grid[hi];
            let bracket = if g0 <= e && e <= g1 && g1 > g0 {
                Bracket {
                    lo,
                    hi,
                    t: ((e - g0) / (g1 - g0)).clamp(0.0, 1.0),
                }
            } else {
                GridSearch
                    .bracket(&table.grid, e)
                    .map_err(|err| err_bracket(&err))?
            };
            TableLookup::accumulate_nuclide_macro_xs(
                table,
                &bracket,
                density,
                &mut total,
                &mut absorption,
                &mut fission,
            )?;
        }
        let absorption = clamp_absorption(total, absorption)?;
        let fission = fission.map(|value| value.min(absorption));
        Ok(MacroXs {
            total,
            absorption,
            fission,
        })
    }

    /// Shared deduplicated union energy grid.
    #[must_use]
    pub fn union_grid(&self) -> &[f64] {
        &self.union_grid
    }

    /// Equal-lethargy hash index over [`Self::union_grid`].
    #[must_use]
    pub const fn hash_grid(&self) -> &LogHashGrid {
        &self.hash_grid
    }

    /// Compact `u32` double-index pointers (`[nuclide * union_len + u_idx]`).
    #[must_use]
    pub fn nuclide_indices(&self) -> &[u32] {
        &self.nuclide_indices
    }

    /// Heap and struct memory footprint of this compact table (bytes).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + core::mem::size_of_val(self.union_grid.as_slice())
            + core::mem::size_of_val(self.nuclide_indices.as_slice())
            + core::mem::size_of_val(self.hash_grid.offsets())
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::data::schema::DOPPLER_MIN_K;
    use crate::data::toy;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    fn channel(mt: u32, value: f64) -> ReactionChannel {
        ReactionChannel {
            mt,
            values: vec![value; 3],
            secondary: None,
        }
    }

    fn table(channels: Vec<ReactionChannel>) -> Result<TemperatureTable, McDataError> {
        TemperatureTable::new(DOPPLER_MIN_K, vec![1.0e5, 1.0e6, 1.0e7], channels, vec![])
    }

    #[test]
    fn micro_at_grid_points_and_midpoints() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let table = toy::absorber_table()?;
        // Constant toy xs: every energy gives the same value.
        assert!(approx(lookup.micro(&table, 102, 1.0e5)?, 0.5));
        assert!(approx(lookup.micro(&table, 102, 1.0e6)?, 0.5));
        assert!(approx(lookup.micro(&table, 102, 5.0e5)?, 0.5));
        // Absent MT and out-of-grid energies are errors.
        assert!(lookup.micro(&table, 18, 1.0e6).is_err());
        assert!(lookup.micro(&table, 1, 1.0e9).is_err());
        Ok(())
    }

    #[test]
    fn macro_xs_is_density_weighted_sum() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![toy::absorber_table()?];
        let material = toy::slab_material();
        let macro_xs = lookup.macro_xs(&material, &tables, toy::TOY_SOURCE_ENERGY)?;
        // 0.05 atoms/(barn·cm) x 0.5 barns = 0.025 /cm.
        assert!(approx(macro_xs.total, 0.025));
        assert!(approx(macro_xs.absorption, 0.025));
        assert_eq!(macro_xs.fission, None);
        // Out-of-range nuclide index fails closed.
        let bad = Material {
            id: 0,
            nuclides: vec![(7, 0.05)],
        };
        assert!(
            lookup
                .macro_xs(&bad, &tables, toy::TOY_SOURCE_ENERGY)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn absorption_includes_fission_capture_and_charged_channels()
    -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![table(vec![
            channel(1, 20.0),
            channel(18, 2.0),
            channel(102, 1.0),
            channel(103, 0.5),
            channel(107, 0.25),
        ])?];
        let material = Material {
            id: 0,
            nuclides: vec![(0, 2.0)],
        };
        let xs = lookup.macro_xs(&material, &tables, 1.0e6)?;
        assert!(approx(xs.total, 40.0));
        assert!(approx(xs.absorption, 7.5));
        assert!(approx(xs.fission.unwrap_or(f64::NAN), 4.0));
        assert!(approx(
            lookup.macro_xs_mt(&material, &tables, 107, 1.0e6)?,
            0.5
        ));
        Ok(())
    }

    #[test]
    fn roundoff_sized_absorption_excess_is_clamped() -> Result<(), McDataError> {
        let lookup = TableLookup;
        let material = Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        };
        let one_up = f64::from_bits(1.0_f64.to_bits() + 1);
        assert!(one_up > 1.0);

        let capture_tables = vec![table(vec![channel(1, 1.0), channel(102, one_up)])?];
        let capture = lookup.macro_xs(&material, &capture_tables, 1.0e6)?;
        assert_eq!(capture.absorption.to_bits(), capture.total.to_bits());

        let fission_tables = vec![table(vec![channel(1, 1.0), channel(18, one_up)])?];
        let fission = lookup.macro_xs(&material, &fission_tables, 1.0e6)?;
        assert_eq!(fission.absorption.to_bits(), fission.total.to_bits());
        assert_eq!(
            fission.fission.map(f64::to_bits),
            Some(fission.total.to_bits())
        );
        Ok(())
    }

    #[test]
    fn invalid_densities_and_absorption_above_total_fail_closed()
    -> Result<(), McDataError> {
        let lookup = TableLookup;
        let tables = vec![toy::absorber_table()?];
        for density in [-0.1, f64::NAN, f64::INFINITY] {
            let material = Material {
                id: 0,
                nuclides: vec![(0, density)],
            };
            assert!(lookup.macro_xs(&material, &tables, 1.0e6).is_err());
            assert!(lookup.macro_xs_mt(&material, &tables, 102, 1.0e6).is_err());
        }

        let inconsistent = vec![table(vec![channel(1, 1.0), channel(102, 2.0)])?];
        let material = Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        };
        assert!(lookup.macro_xs(&material, &inconsistent, 1.0e6).is_err());
        Ok(())
    }

    #[test]
    fn interpolation_between_grid_points() -> Result<(), McDataError> {
        let lookup = TableLookup;
        // Linear ramp 0 -> 2 barns over the grid: midpoint must be 1.
        let table = TemperatureTable::new(
            DOPPLER_MIN_K,
            vec![1.0, 2.0, 4.0],
            vec![ReactionChannel {
                mt: 1,
                values: vec![0.0, 2.0, 4.0],
                secondary: None,
            }],
            vec![],
        )?;
        assert!(approx(lookup.micro(&table, 1, 1.5)?, 1.0));
        assert!(approx(lookup.micro(&table, 1, 3.0)?, 3.0));
        Ok(())
    }

    fn table_on_grid(
        grid: Vec<f64>,
        mt: u32,
        value: f64,
    ) -> Result<TemperatureTable, McDataError> {
        let len = grid.len();
        TemperatureTable::new(
            DOPPLER_MIN_K,
            grid,
            vec![ReactionChannel {
                mt,
                values: vec![value; len],
                secondary: None,
            }],
            vec![],
        )
    }

    #[test]
    fn union_grid_merges_sorts_and_dedups() -> Result<(), McDataError> {
        let first = table_on_grid(vec![1.0e5, 1.0e6, 1.0e7], 1, 1.0)?;
        let second = table_on_grid(vec![5.0e4, 1.0e6, 2.0e7], 1, 2.0)?;
        let union = union_grid(&[first, second])?;
        assert_eq!(union, vec![5.0e4, 1.0e5, 1.0e6, 1.0e7, 2.0e7]);
        // Identical grids dedup to themselves.
        let a = table_on_grid(vec![1.0, 2.0, 4.0], 1, 1.0)?;
        let b = table_on_grid(vec![1.0, 2.0, 4.0], 1, 1.0)?;
        assert_eq!(union_grid(&[a, b])?, vec![1.0, 2.0, 4.0]);
        // Exact two-point union is valid (kills `<` -> `<=` boundary mutant).
        let two = table_on_grid(vec![1.0, 2.0], 1, 1.0)?;
        assert_eq!(union_grid(&[two])?, vec![1.0, 2.0]);
        // Empty input, 0-energy tables, and 1-distinct-energy unions fail closed.
        assert!(union_grid(&[]).is_err());
        let raw_table = |grid: Vec<f64>| TemperatureTable {
            kelvin: DOPPLER_MIN_K,
            grid,
            reactions: Vec::new(),
            probability_tables: Vec::new(),
        };
        assert!(union_grid(&[raw_table(Vec::new())]).is_err());
        assert!(union_grid(&[raw_table(vec![1.0])]).is_err());
        assert!(union_grid(&[raw_table(vec![1.0]), raw_table(vec![1.0])]).is_err());
        let single = table_on_grid(vec![1.0, 1.0], 1, 1.0);
        assert!(single.is_err(), "schema rejects non-increasing grids");
        Ok(())
    }

    #[test]
    fn validate_density_boundaries() -> Result<(), McDataError> {
        // Zero density is valid (kills `<` -> `<=` boundary mutant).
        validate_density(0.0)?;
        let lookup = TableLookup;
        let tables = vec![toy::absorber_table()?];
        let zero_mat = Material {
            id: 0,
            nuclides: vec![(0, 0.0)],
        };
        let xs = lookup.macro_xs(&zero_mat, &tables, toy::TOY_SOURCE_ENERGY)?;
        assert!(approx(xs.total, 0.0));
        assert!(approx(xs.absorption, 0.0));
        // Negative and non-finite densities fail closed.
        for bad in [-1e-12, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(validate_density(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn macro_xs_on_grid_interpolates_each_nuclide_on_its_own_grid()
    -> Result<(), McDataError> {
        let lookup = TableLookup;
        // Nuclide 0: constant 1.0 barn on [1e5, 1e6, 1e7].
        let first = table_on_grid(vec![1.0e5, 1.0e6, 1.0e7], 1, 1.0)?;
        // Nuclide 1: linear ramp 0 -> 2 barns on [1e5, 1e7].
        let second = TemperatureTable::new(
            DOPPLER_MIN_K,
            vec![1.0e5, 1.0e7],
            vec![ReactionChannel {
                mt: 1,
                values: vec![0.0, 2.0],
                secondary: None,
            }],
            vec![],
        )?;
        let tables = vec![first, second];
        let material = Material {
            id: 0,
            nuclides: vec![(0, 1.0), (1, 1.0)],
        };
        let union = union_grid(&tables)?;
        assert_eq!(union, vec![1.0e5, 1.0e6, 1.0e7]);
        let totals = lookup.macro_xs_on_grid(&material, &tables, &union, 1)?;
        // At 1e5: 1.0 + 0.0 = 1.0. At 1e7: 1.0 + 2.0 = 3.0. At 1e6
        // the ramp nuclide is interpolated on its own two-point grid
        // [1e5, 1e7]: t = (1e6 - 1e5) / (1e7 - 1e5), value = 2t.
        let t_mid = (1.0e6 - 1.0e5) / (1.0e7 - 1.0e5);
        assert!(approx(totals[0], 1.0));
        assert!(approx(totals[1], 1.0 + 2.0 * t_mid));
        assert!(approx(totals[2], 3.0));
        // Exact two-point grid succeeds (kills `<` -> `<=` mutant).
        let two_pt = lookup.macro_xs_on_grid(&material, &tables, &[1.0e5, 1.0e7], 1)?;
        assert_eq!(two_pt.len(), 2);
        assert!(approx(two_pt[0], 1.0));
        assert!(approx(two_pt[1], 3.0));
        // Short (0- and 1-point, including in-range energy) and non-increasing
        // grids fail closed (kills `<` -> `==` mutant).
        assert!(lookup.macro_xs_on_grid(&material, &tables, &[], 1).is_err());
        assert!(
            lookup
                .macro_xs_on_grid(&material, &tables, &[1.0e6], 1)
                .is_err()
        );
        assert!(
            lookup
                .macro_xs_on_grid(&material, &tables, &[2.0, 1.0], 1)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn clamp_absorption_boundaries() -> Result<(), McDataError> {
        // Non-finite and negative inputs fail closed with the non-negative
        // finite guard (kills `||` -> `&&` mutant across all four clauses).
        let expect_nonneg_err = |res: Result<f64, McDataError>| {
            let err = res.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(
                err.contains("finite and non-negative"),
                "expected non-negative guard error, got: {err}"
            );
        };
        expect_nonneg_err(clamp_absorption(-1.0, 0.5));
        expect_nonneg_err(clamp_absorption(1.0, -0.5));
        expect_nonneg_err(clamp_absorption(f64::NAN, 0.5));
        expect_nonneg_err(clamp_absorption(1.0, f64::NAN));
        expect_nonneg_err(clamp_absorption(1.0, f64::INFINITY));
        expect_nonneg_err(clamp_absorption(f64::INFINITY, 0.5));
        // Zero values are valid (the contract is non-negative).
        assert!(approx(clamp_absorption(0.0, 0.0)?, 0.0));
        assert!(approx(clamp_absorption(1.0, 0.0)?, 0.0));
        // Absorption above total beyond roundoff tolerance fails.
        assert!(clamp_absorption(1.0, 1.0 + 1.0e-6).is_err());
        // Within tolerance: clamped to total. total = 2.0 distinguishes
        // tolerance = RTOL * total from the RTOL / total mutant.
        let within = clamp_absorption(2.0, 2.0 + ABSORPTION_ROUNDOFF_RTOL)?;
        assert!(approx(within, 2.0));
        // Below total passes through unchanged.
        assert!(approx(clamp_absorption(2.0, 0.5)?, 0.5));
        Ok(())
    }

    fn synth_ce_grid(len: usize, scale: f64) -> Vec<f64> {
        let e_min = 1.0e-5_f64;
        let e_max = 2.0e7_f64;
        let dln = (e_max / e_min).ln() / f64::from(u32::try_from(len - 1).unwrap_or(1));
        (0..len)
            .map(|i| {
                let base = e_min * (dln * f64::from(u32::try_from(i).unwrap_or(0))).exp();
                if i == 0 {
                    e_min
                } else if i + 1 == len {
                    e_max
                } else {
                    (base * scale).clamp(e_min * 1.000_1, e_max * 0.999_9)
                }
            })
            .collect()
    }

    #[test]
    fn hashed_and_compact_union_match_table_lookup_bit_exact() -> Result<(), McDataError>
    {
        use atome_mc_kernel::rng::{CounterRng, SplitMix64};

        let make_tbl = |grid: Vec<f64>, st: f64, sa: f64, sf: f64| {
            let n = grid.len();
            let ramp = |c: f64| -> Vec<f64> {
                (0..n)
                    .map(|i| c * (1.0 + 0.002 * f64::from(u32::try_from(i).unwrap_or(0))))
                    .collect()
            };
            let mut rx = vec![
                ReactionChannel {
                    mt: 1,
                    values: ramp(st),
                    secondary: None,
                },
                ReactionChannel {
                    mt: 102,
                    values: ramp(sa - sf),
                    secondary: None,
                },
            ];
            if sf > 0.0 {
                rx.push(ReactionChannel {
                    mt: 18,
                    values: ramp(sf),
                    secondary: None,
                });
            }
            TemperatureTable::new(DOPPLER_MIN_K, grid, rx, vec![])
        };

        let tables = vec![
            make_tbl(synth_ce_grid(256, 1.0), 10.0, 2.0, 0.0)?,
            make_tbl(synth_ce_grid(180, 1.013), 8.0, 4.0, 2.5)?,
            make_tbl(synth_ce_grid(300, 0.987), 5.0, 1.2, 0.0)?,
        ];
        let material = Material {
            id: 7,
            nuclides: vec![(0, 0.02), (1, 0.015), (2, 0.04)],
        };

        let hashed = HashedTableLookup::build_default(&tables)?;
        let compact = CompactUnionMaterialTable::build(&tables, 256)?;
        assert!(hashed.memory_bytes() > 0 && compact.memory_bytes() > 0);
        assert_ne!(compact.union_grid(), [0.0_f64; 0]);
        assert_eq!(
            compact.nuclide_indices().len(),
            tables.len() * compact.union_grid().len()
        );
        assert_eq!(compact.hash_grid().n_bins(), 256);

        let dup_bytes = 4 * compact.union_grid().len() * 4 * core::mem::size_of::<f64>();
        assert!(compact.memory_bytes() < dup_bytes);

        let mut rng = SplitMix64::from_state(0xFEED_FACE_1234_5678);
        let (e_min, e_max) = (1.0e-5_f64, 2.0e7_f64);
        let span_ln = (e_max / e_min).ln();
        let mut energies =
            vec![e_min, e_max, tables[1].grid[50], compact.union_grid()[100]];
        for _ in 0..2_000 {
            let u = rng.next_f64().map_err(|err| err_bracket(&err))?;
            energies.push((e_min * (span_ln * u).exp()).clamp(e_min, e_max));
        }
        for e in energies {
            let r = TableLookup.macro_xs(&material, &tables, e)?;
            let h = hashed.macro_xs(&material, &tables, e)?;
            let c = compact.macro_xs_at(&material, &tables, e)?;
            assert_eq!(
                (
                    h.total.to_bits(),
                    h.absorption.to_bits(),
                    h.fission.map(f64::to_bits)
                ),
                (
                    r.total.to_bits(),
                    r.absorption.to_bits(),
                    r.fission.map(f64::to_bits)
                )
            );
            assert_eq!(
                (
                    c.total.to_bits(),
                    c.absorption.to_bits(),
                    c.fission.map(f64::to_bits)
                ),
                (
                    r.total.to_bits(),
                    r.absorption.to_bits(),
                    r.fission.map(f64::to_bits)
                )
            );
            let r_mt = TableLookup.macro_xs_mt(&material, &tables, 102, e)?;
            let h_mt = hashed.macro_xs_mt(&material, &tables, 102, e)?;
            assert_eq!(h_mt.to_bits(), r_mt.to_bits());
        }
        assert!(hashed.macro_xs(&material, &tables, 1.0e-8).is_err());
        assert!(compact.macro_xs_at(&material, &tables, 1.0e9).is_err());
        Ok(())
    }
}
