// SPDX-License-Identifier: MIT

//! # Fusion — Tier 3 D-T tritium breeding & nuclear heating estimators (`MC-7`)
//!
//! Offline Tier 3 fusion blanket tally primitives ready for 14.1 `MeV` D-T
//! breeding blanket decks (`fusion-dt-lipb`, `fusion-dt-ceramic`):
//!
//! - [`TritiumBreedingTally`]: tracks `Li-6(n,t)alpha` (`MT=105`) and
//!   `Li-7(n,n'alpha)t` (`MT=91` / `MT=205`) tritium breeding ratios (`TBR_6`,
//!   `TBR_7`, total `TBR`) via unbiased track-length and collision estimators
//!   with two-pass batch statistics and Wilks 95/95 upper bounds (`n >= 59`).
//! - [`NuclearHeatingTally`]: tracks KERMA-weighted nuclear energy deposition
//!   (`MT=301`, `eV / source-neutron`) and converts to volumetric power density
//!   (`W / cm^3`) and total blanket heating (`MW`) using exact 2019 SI `eV -> J`.

use crate::transport::error::McTransportError;
use crate::transport::tally::wilks_upper_bound;

// - constants section                                                                - //

/// ENDF MT number for `Li-6(n, t)alpha` tritium production.
pub const MT_LI6_TRITIUM: u32 = 105;

/// ENDF MT number for `Li-7(n, n'alpha)t` continuum inelastic tritium channel.
pub const MT_LI7_TRITIUM: u32 = 91;

/// ENDF MT number for total tritium production yield `(n, Xt)`.
pub const MT_LI7_NT_ALPHA: u32 = 205;

/// ENDF MT number for total KERMA nuclear heating (`eV * barn`).
pub const MT_NUCLEAR_HEATING: u32 = 301;

/// Exact 2019 SI conversion factor from electron-volts to joules (`J / eV`).
pub const EV_TO_JOULES: f64 = 1.602_176_634e-19;

/// Nominal D-T fusion source neutron kinetic energy (`eV`, 14.06 `MeV`).
pub const DT_FUSION_ENERGY_EV: f64 = 14.06e6;

// - structures section                                                               - //

/// Summary statistics for a [`TritiumBreedingTally`] over completed batches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TritiumBreedingSummary {
    /// Mean `Li-6` tritium breeding ratio (tritons per source neutron).
    pub tbr_li6_mean: f64,
    /// Mean `Li-7` tritium breeding ratio (tritons per source neutron).
    pub tbr_li7_mean: f64,
    /// Mean total tritium breeding ratio (`tbr_li6 + tbr_li7`).
    pub tbr_total_mean: f64,
    /// Relative standard error (`1-sigma / mean`) of total `TBR`.
    pub tbr_total_rel_err: f64,
    /// Distribution-free Wilks 95/95 upper tolerance bound on batch `TBR` (`n >= 59`).
    pub wilks_95_95_upper: Option<f64>,
    /// Number of completed active batches.
    pub batch_count: usize,
}

/// Summary statistics for a [`NuclearHeatingTally`] over completed batches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NuclearHeatingSummary {
    /// Mean nuclear energy deposited per source neutron (`eV / n`).
    pub ev_per_source_neutron: f64,
    /// Mean volumetric nuclear heating density (`W / cm^3`).
    pub watts_per_cm3: f64,
    /// Mean total nuclear heating power in the scored zone (`MW`).
    pub megawatts_total: f64,
    /// Relative standard error (`1-sigma / mean`) of zone nuclear heating.
    pub rel_err: f64,
    /// Distribution-free Wilks 95/95 upper bound on batch `eV / n` (`n >= 59`).
    pub wilks_95_95_ev_upper: Option<f64>,
    /// Number of completed active batches.
    pub batch_count: usize,
}

/// Batch-level `Li-6` / `Li-7` tritium breeding ratio (TBR) tally accumulator.
#[derive(Debug, Clone, Default)]
pub struct TritiumBreedingTally {
    cur_li6: f64,
    cur_li7: f64,
    batch_li6: Vec<f64>,
    batch_li7: Vec<f64>,
    batch_total: Vec<f64>,
}

/// Batch-level KERMA nuclear-heating tally accumulator (`eV / source-neutron`).
#[derive(Debug, Clone, Default)]
pub struct NuclearHeatingTally {
    cur_ev: f64,
    batch_ev: Vec<f64>,
}

// - implementations section                                                          - //

/// Two-pass sample mean and relative standard error over batch means.
fn batch_mean_and_rel_err(samples: &[f64]) -> (f64, f64) {
    let n = u32::try_from(samples.len()).unwrap_or(u32::MAX);
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let n_f = f64::from(n);
    let mean = samples.iter().sum::<f64>() / n_f;
    if n < 2 {
        return (mean, f64::NAN);
    }
    let ss: f64 = samples
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum();
    let var_mean = ss / (n_f * (n_f - 1.0));
    if mean.abs() < 1.0e-300 {
        return (mean, f64::INFINITY);
    }
    (mean, var_mean.max(0.0).sqrt() / mean.abs())
}

#[allow(
    unused_variables,
    reason = "symbolic Kani builds omit float-to-decimal formatting"
)]
fn validate_nonneg_finite(val: f64, name: &str) -> Result<(), McTransportError> {
    if !val.is_finite() || val < 0.0 {
        #[cfg(kani)]
        return Err(McTransportError::Tally(
            "tally input must be finite and non-negative".into(),
        ));
        #[cfg(not(kani))]
        return Err(McTransportError::Tally(format!(
            "{name} must be finite and non-negative (got {val})"
        )));
    }
    Ok(())
}

impl TritiumBreedingTally {
    /// Creates an empty tritium breeding tally accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Scores unbiased track-length `Li-6` and `Li-7` tritium production:
    /// `score_k = weight * track_len * sigma_k`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] on negative or non-finite inputs.
    pub fn score_track_length(
        &mut self,
        weight: f64,
        track_len_cm: f64,
        macro_sigma_li6_t: f64,
        macro_sigma_li7_t: f64,
    ) -> Result<(), McTransportError> {
        validate_nonneg_finite(weight, "weight")?;
        validate_nonneg_finite(track_len_cm, "track_len_cm")?;
        validate_nonneg_finite(macro_sigma_li6_t, "macro_sigma_li6_t")?;
        validate_nonneg_finite(macro_sigma_li7_t, "macro_sigma_li7_t")?;
        let flux = weight * track_len_cm;
        self.cur_li6 += flux * macro_sigma_li6_t;
        self.cur_li7 += flux * macro_sigma_li7_t;
        Ok(())
    }

    /// Scores unbiased collision-estimator `Li-6` and `Li-7` tritium production:
    /// `score_k = (weight * sigma_k) / sigma_total`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when `macro_sigma_total <= 0` or any
    /// input is negative or non-finite.
    #[allow(
        unused_variables,
        reason = "symbolic Kani builds omit float-to-decimal formatting"
    )]
    pub fn score_collision(
        &mut self,
        weight: f64,
        macro_sigma_total: f64,
        macro_sigma_li6_t: f64,
        macro_sigma_li7_t: f64,
    ) -> Result<(), McTransportError> {
        validate_nonneg_finite(weight, "weight")?;
        if !macro_sigma_total.is_finite() || macro_sigma_total <= 0.0 {
            #[cfg(kani)]
            return Err(McTransportError::Tally(
                "macro_sigma_total must be positive and finite".into(),
            ));
            #[cfg(not(kani))]
            return Err(McTransportError::Tally(format!(
                "macro_sigma_total must be positive and finite (got {macro_sigma_total})"
            )));
        }
        validate_nonneg_finite(macro_sigma_li6_t, "macro_sigma_li6_t")?;
        validate_nonneg_finite(macro_sigma_li7_t, "macro_sigma_li7_t")?;
        self.cur_li6 += (weight * macro_sigma_li6_t) / macro_sigma_total;
        self.cur_li7 += (weight * macro_sigma_li7_t) / macro_sigma_total;
        Ok(())
    }

    /// Commits the current batch normalized by `histories_per_batch` and resets
    /// the in-batch accumulators.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when `histories_per_batch == 0`.
    pub fn finish_batch(
        &mut self,
        histories_per_batch: u64,
    ) -> Result<(), McTransportError> {
        if histories_per_batch == 0 {
            return Err(McTransportError::Tally(
                "histories_per_batch must be positive".into(),
            ));
        }
        let norm = atome_mc_kernel::count_to_f64(histories_per_batch);
        let t6 = self.cur_li6 / norm;
        let t7 = self.cur_li7 / norm;
        self.batch_li6.push(t6);
        self.batch_li7.push(t7);
        self.batch_total.push(t6 + t7);
        self.cur_li6 = 0.0;
        self.cur_li7 = 0.0;
        Ok(())
    }

    /// Summarizes all completed batches (`TBR_6`, `TBR_7`, total `TBR`, relative
    /// standard error, and Wilks 95/95 upper bound when `batch_count >= 59`).
    #[must_use]
    pub fn summarize(&self) -> TritiumBreedingSummary {
        let (tbr_li6_mean, _) = batch_mean_and_rel_err(&self.batch_li6);
        let (tbr_li7_mean, _) = batch_mean_and_rel_err(&self.batch_li7);
        let (tbr_total_mean, tbr_total_rel_err) =
            batch_mean_and_rel_err(&self.batch_total);
        TritiumBreedingSummary {
            tbr_li6_mean,
            tbr_li7_mean,
            tbr_total_mean,
            tbr_total_rel_err,
            wilks_95_95_upper: wilks_upper_bound(&self.batch_total, 0.95, 0.95),
            batch_count: self.batch_total.len(),
        }
    }
}

impl NuclearHeatingTally {
    /// Creates an empty KERMA nuclear-heating tally accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Scores track-length KERMA energy deposition (`eV`):
    /// `score = weight * track_len_cm * macro_kerma_ev_per_cm`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] on negative or non-finite inputs.
    pub fn score_track_length(
        &mut self,
        weight: f64,
        track_len_cm: f64,
        macro_kerma_ev_per_cm: f64,
    ) -> Result<(), McTransportError> {
        validate_nonneg_finite(weight, "weight")?;
        validate_nonneg_finite(track_len_cm, "track_len_cm")?;
        validate_nonneg_finite(macro_kerma_ev_per_cm, "macro_kerma_ev_per_cm")?;
        self.cur_ev += weight * track_len_cm * macro_kerma_ev_per_cm;
        Ok(())
    }

    /// Scores collision-estimator KERMA energy deposition (`eV`):
    /// `score = (weight * macro_kerma_ev_per_cm) / macro_sigma_total`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when `macro_sigma_total <= 0` or any
    /// input is negative or non-finite.
    #[allow(
        unused_variables,
        reason = "symbolic Kani builds omit float-to-decimal formatting"
    )]
    pub fn score_collision(
        &mut self,
        weight: f64,
        macro_sigma_total: f64,
        macro_kerma_ev_per_cm: f64,
    ) -> Result<(), McTransportError> {
        validate_nonneg_finite(weight, "weight")?;
        if !macro_sigma_total.is_finite() || macro_sigma_total <= 0.0 {
            #[cfg(kani)]
            return Err(McTransportError::Tally(
                "macro_sigma_total must be positive and finite".into(),
            ));
            #[cfg(not(kani))]
            return Err(McTransportError::Tally(format!(
                "macro_sigma_total must be positive and finite (got {macro_sigma_total})"
            )));
        }
        validate_nonneg_finite(macro_kerma_ev_per_cm, "macro_kerma_ev_per_cm")?;
        self.cur_ev += (weight * macro_kerma_ev_per_cm) / macro_sigma_total;
        Ok(())
    }

    /// Commits one completed batch normalized by `histories_per_batch`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when `histories_per_batch == 0`.
    pub fn finish_batch(
        &mut self,
        histories_per_batch: u64,
    ) -> Result<(), McTransportError> {
        if histories_per_batch == 0 {
            return Err(McTransportError::Tally(
                "histories_per_batch must be positive".into(),
            ));
        }
        let norm = atome_mc_kernel::count_to_f64(histories_per_batch);
        self.batch_ev.push(self.cur_ev / norm);
        self.cur_ev = 0.0;
        Ok(())
    }

    /// Summarizes nuclear heating scaled by D-T neutron source rate (`n / s`)
    /// and scored zone volume (`cm^3`).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when `source_neutrons_per_s` or
    /// `zone_volume_cm3` is not positive and finite.
    pub fn summarize(
        &self,
        source_neutrons_per_s: f64,
        zone_volume_cm3: f64,
    ) -> Result<NuclearHeatingSummary, McTransportError> {
        if !source_neutrons_per_s.is_finite() || source_neutrons_per_s <= 0.0 {
            return Err(McTransportError::Tally(
                "source_neutrons_per_s must be positive and finite".into(),
            ));
        }
        if !zone_volume_cm3.is_finite() || zone_volume_cm3 <= 0.0 {
            return Err(McTransportError::Tally(
                "zone_volume_cm3 must be positive and finite".into(),
            ));
        }
        let (ev_per_source_neutron, rel_err) = batch_mean_and_rel_err(&self.batch_ev);
        let watts_total = ev_per_source_neutron * EV_TO_JOULES * source_neutrons_per_s;
        Ok(NuclearHeatingSummary {
            ev_per_source_neutron,
            watts_per_cm3: watts_total / zone_volume_cm3,
            megawatts_total: watts_total * 1.0e-6,
            rel_err,
            wilks_95_95_ev_upper: wilks_upper_bound(&self.batch_ev, 0.95, 0.95),
            batch_count: self.batch_ev.len(),
        })
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn tbr_track_length_and_collision_estimators_agree_analytically()
    -> Result<(), McTransportError> {
        // Infinite medium with Sigma_t = 0.20, Sigma_li6 = 0.09, Sigma_li7 = 0.03:
        // Mean track length per collision = 1 / Sigma_t = 5.0 cm.
        // Expected TBR_6 = 0.09 / 0.20 = 0.45, TBR_7 = 0.03 / 0.20 = 0.15.
        let mut tl = TritiumBreedingTally::new();
        let mut col = TritiumBreedingTally::new();
        for batch in 0_u32..60 {
            let jitter = 1.0 + 0.01 * f64::from(batch % 5);
            tl.score_track_length(jitter, 5.0, 0.09, 0.03)?;
            tl.finish_batch(1)?;
            col.score_collision(jitter, 0.20, 0.09, 0.03)?;
            col.finish_batch(1)?;
        }
        let s_tl = tl.summarize();
        let s_col = col.summarize();
        assert_eq!(s_tl.batch_count, 60);
        assert!((s_tl.tbr_li6_mean - s_col.tbr_li6_mean).abs() < 1.0e-12);
        assert!((s_tl.tbr_li7_mean - s_col.tbr_li7_mean).abs() < 1.0e-12);
        assert!((s_tl.tbr_total_mean - s_col.tbr_total_mean).abs() < 1.0e-12);
        let w_tl = s_tl.wilks_95_95_upper.ok_or_else(|| {
            McTransportError::Tally("missing track-length Wilks".into())
        })?;
        let w_col = s_col
            .wilks_95_95_upper
            .ok_or_else(|| McTransportError::Tally("missing collision Wilks".into()))?;
        assert!((w_tl - w_col).abs() < 1.0e-12);
        // Fail-closed validation checks.
        assert!(tl.score_track_length(-1.0, 1.0, 0.1, 0.1).is_err());
        assert!(col.score_collision(1.0, 0.0, 0.1, 0.1).is_err());
        assert!(tl.finish_batch(0).is_err());
        Ok(())
    }

    #[test]
    fn nuclear_heating_converts_exact_si_ev_to_watts_and_mw()
    -> Result<(), McTransportError> {
        // 14.06 MeV deposited per neutron at 1.0e20 n/s over 1.0e7 cm^3:
        // Total power = 14.06e6 * 1.602176634e-19 * 1e20 = 225.2660347404 MW.
        let mut heat = NuclearHeatingTally::new();
        for _ in 0..59 {
            heat.score_track_length(1.0, 1.0, DT_FUSION_ENERGY_EV)?;
            heat.finish_batch(1)?;
        }
        let summary = heat.summarize(1.0e20, 1.0e7)?;
        let expected_mw = DT_FUSION_ENERGY_EV * EV_TO_JOULES * 1.0e20 * 1.0e-6;
        assert!((summary.ev_per_source_neutron - DT_FUSION_ENERGY_EV).abs() < 1.0e-6);
        assert!((summary.megawatts_total - expected_mw).abs() < 1.0e-9);
        assert!((summary.watts_per_cm3 - (expected_mw * 1.0e6 / 1.0e7)).abs() < 1.0e-9);
        assert!(summary.wilks_95_95_ev_upper.is_some());
        assert!(heat.summarize(0.0, 1.0).is_err());
        assert!(heat.summarize(1.0, -5.0).is_err());
        Ok(())
    }
}
