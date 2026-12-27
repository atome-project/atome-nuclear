// SPDX-License-Identifier: MIT

//! # Tally — tally registration, batch statistics, and Wilks coverage
//!
//! Accumulates per-batch scores from `atome-mc-kernel::estimator` into
//! [`BatchTally`], computes two-pass sample means and relative standard errors,
//! and emits distribution-free Wilks 95/95 one-sided upper tolerance bounds
//! ([`wilks_upper_bound`], requiring `>= 59` active batch samples).
//!
//! ## Verification & statistical caveat (`doc/TCB-BOUNDARIES.md`)
//!
//! - Rocq `L1_MC_Wilks.v` proves Wilks order-statistic coverage and the
//!   Bonferroni union bound across tallies (`Qed.`, zero `Admitted`).
//! - Wilks 95/95 is a **probabilistic** tolerance bound, not an unconditional
//!   guarantee, and assumes i.i.d. batch means.

pub use atome_mc_kernel::estimator::EstimatorKind;
use atome_mc_kernel::estimator::{TallyId, TallyKey};

use crate::transport::error::McTransportError;

// - structures section                                                               - //

/// A tally request registered before a run.
#[derive(Debug, Clone, PartialEq)]
pub struct TallyRequest {
    /// Tally identifier.
    pub id: TallyId,
    /// Estimator kind to use.
    pub kind: EstimatorKind,
}

impl TallyRequest {
    /// Complete kernel score key for this request.
    #[must_use]
    pub fn key(&self) -> TallyKey {
        TallyKey::new(self.id.clone(), self.kind)
    }
}

/// Batch-statistics summary for one tally.
#[derive(Debug, Clone, PartialEq)]
pub struct TallySummary {
    /// Tally identifier.
    pub id: TallyId,
    /// Estimator kind, distinguishing equal tally identifiers.
    pub kind: EstimatorKind,
    /// Sample mean over active batches.
    pub mean: f64,
    /// Relative standard deviation (1σ / mean).
    pub rel_err: f64,
    /// Wilks 95/95 order-statistic bound, if computed.
    pub wilks_95_95: Option<f64>,
}

// - traits section                                                                   - //

/// Tally registration and summarization.
pub trait TallyAccumulator {
    /// Registers a tally request.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] on duplicate registration.
    fn register(&mut self, req: &TallyRequest) -> Result<(), McTransportError>;

    /// Summarizes accumulated scores with batch statistics.
    fn summarize(&self) -> Vec<TallySummary>;
}

// - accumulator implementation section                                               - //

/// Batch-statistics tally accumulator (impl target for
/// [`TallyAccumulator`], MVP).
///
/// ```
/// use atome_mc_kernel::estimator::TallyId;
/// use atome_continuous_mc::transport::error::McTransportError;
/// use atome_continuous_mc::transport::tally::{
///     BatchTally, EstimatorKind, TallyAccumulator, TallyRequest,
/// };
///
/// # fn main() -> Result<(), McTransportError> {
/// let mut tally = BatchTally::default();
/// tally.register(&TallyRequest {
///     id: TallyId { cell: 0, reaction: 102, energy_bin: 0 },
///     kind: EstimatorKind::TrackLength,
/// })?;
/// tally.record_batch(&[2.0])?;
/// tally.record_batch(&[4.0])?;
/// let summaries = tally.summarize();
/// let mean = summaries.first().map_or(f64::NAN, |summary| summary.mean);
/// assert!((mean - 3.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct BatchTally {
    /// Registered requests, in registration order.
    requests: Vec<TallyRequest>,
    /// Per-request per-history mean score of each active batch
    /// (parallel to `requests`; raw sums are normalized by the caller).
    batch_scores: Vec<Vec<f64>>,
}

impl BatchTally {
    /// Number of registered requests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Returns `true` when no tally is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// The registered requests, in registration order.
    #[must_use]
    pub fn requests(&self) -> &[TallyRequest] {
        &self.requests
    }

    /// Preallocates per-batch score logs for `additional` active batches.
    pub(crate) fn reserve_batches(&mut self, additional: usize) {
        for log in &mut self.batch_scores {
            log.reserve(additional);
        }
    }

    /// Records one active batch's per-history mean scores (one value per
    /// registered request, in registration order). The caller divides
    /// each raw batch sum by `histories_per_batch` before recording.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] when the score count does
    /// not match the registration count.
    pub fn record_batch(&mut self, scores: &[f64]) -> Result<(), McTransportError> {
        if scores.len() != self.requests.len() {
            return Err(McTransportError::Tally(format!(
                "score count {} != registered tallies {}",
                scores.len(),
                self.requests.len()
            )));
        }
        for (log, score) in self.batch_scores.iter_mut().zip(scores) {
            log.push(*score);
        }
        Ok(())
    }
}

impl TallyAccumulator for BatchTally {
    fn register(&mut self, req: &TallyRequest) -> Result<(), McTransportError> {
        if self.requests.iter().any(|registered| registered == req) {
            return Err(McTransportError::Tally(format!(
                "duplicate tally registration: {:?} {:?}",
                req.id, req.kind
            )));
        }
        self.requests.push(req.clone());
        self.batch_scores.push(Vec::new());
        Ok(())
    }

    fn summarize(&self) -> Vec<TallySummary> {
        self.requests
            .iter()
            .zip(&self.batch_scores)
            .map(|(req, scores)| {
                let (mean, rel_err) = batch_statistics(scores);
                TallySummary {
                    id: req.id.clone(),
                    kind: req.kind,
                    mean,
                    rel_err,
                    wilks_95_95: wilks_upper_bound(scores, 0.95, 0.95),
                }
            })
            .collect()
    }
}

// - statistics and wilks bounds section                                              - //

/// Mean and relative error over per-batch scores (batch means treated
/// as i.i.d.; the batch-mean discipline of Paper 3). Returns
/// `(NaN, NaN)` when no batch was recorded.
fn batch_statistics(scores: &[f64]) -> (f64, f64) {
    // Batch counts are far below u32::MAX; the try_from + f64::from
    // chain keeps the conversion lint-wall compliant (no `as`).
    let n = u32::try_from(scores.len()).unwrap_or(u32::MAX);
    if n < 2 {
        return (f64::NAN, f64::NAN);
    }
    let n_f = f64::from(n);
    let sum: f64 = scores.iter().sum();
    let mean = sum / n_f;
    // Exact two-pass deviations avoid cancellation when the mean is
    // large and the batch-to-batch spread is small.
    let sum_sq_dev: f64 = scores
        .iter()
        .map(|score| {
            let deviation = score - mean;
            deviation * deviation
        })
        .sum();
    // Variance of the mean over batch scores.
    let var_mean = sum_sq_dev / (n_f * (n_f - 1.0));
    if mean.abs() < 1e-300 {
        return (mean, f64::INFINITY);
    }
    let rel_err = var_mean.max(0.0).sqrt() / mean.abs();
    (mean, rel_err)
}

/// Minimum sample count for a one-sided 95%/95% Wilks upper bound (order 1;
/// proved in `rocq/theories/L1_MC_Wilks.v`: `0.95^59 <= 0.05 < 0.95^58`).
pub const WILKS_95_95_MIN_SAMPLES: usize = 59;

/// Distribution-free one-sided upper tolerance bound (Wilks 1941):
/// the sample maximum is an upper bound covering at least the
/// `coverage` fraction of the population with at least `confidence`
/// probability, provided the sample count `n` satisfies
/// `n >= ln(1 - confidence) / ln(coverage)` (95/95 needs n ≥ 59).
///
/// Returns `None` when the sample is too small, empty, contains
/// non-finite scores, or the coverage/confidence pair is invalid
/// (outside (0, 1)). The bound is probabilistic — see the mandatory
/// caveat in the module documentation; the Rocq coverage theorem
/// (`L1_MC_Wilks.v`) remains a proof obligation.
///
/// **Planned reuse (MC-1b):** once the `atome-kernel` dependency
/// activates, delegate to the Creusot-verified `atome_kernel::wilks`
/// module (contract C20: `WILKS_95_95_SIZES = [59, 93, 124]`,
/// order-1..3 and two-sided bounds) per TODO Track 1, keeping this
/// zero-dep formula as the offline fallback.
///
/// ```
/// use atome_continuous_mc::transport::tally::wilks_upper_bound;
///
/// // 58 samples: too few for a 95/95 bound.
/// let few: Vec<f64> = (1..=58).map(f64::from).collect();
/// assert_eq!(wilks_upper_bound(&few, 0.95, 0.95), None);
/// // 59 samples: the bound is the sample maximum.
/// let many: Vec<f64> = (1..=59).map(f64::from).collect();
/// assert_eq!(wilks_upper_bound(&many, 0.95, 0.95), Some(59.0));
/// ```
#[must_use]
pub fn wilks_upper_bound(scores: &[f64], coverage: f64, confidence: f64) -> Option<f64> {
    if !coverage.is_finite()
        || !confidence.is_finite()
        || coverage <= 0.0
        || coverage >= 1.0
        || confidence <= 0.0
        || confidence >= 1.0
    {
        return None;
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return None;
    }
    if coverage.to_bits() == 0.95_f64.to_bits()
        && confidence.to_bits() == 0.95_f64.to_bits()
    {
        if scores.len() < WILKS_95_95_MIN_SAMPLES {
            return None;
        }
        return scores.iter().copied().reduce(f64::max);
    }
    // n >= ln(1 - confidence) / ln(coverage); both logs are negative,
    // so the ratio is positive.
    let required = (1.0 - confidence).ln() / coverage.ln();
    if !required.is_finite() || required <= 0.0 {
        return None;
    }
    let n = f64::from(u32::try_from(scores.len()).unwrap_or(u32::MAX));
    if n < required {
        return None;
    }
    scores.iter().copied().reduce(f64::max)
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn req(reaction: u32) -> TallyRequest {
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        }
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn duplicate_registration_errors_only_for_same_kind() -> Result<(), McTransportError>
    {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        assert!(tally.register(&req(1)).is_err());
        assert!(tally.register(&req(2)).is_ok());
        let mut collision = req(1);
        collision.kind = EstimatorKind::Collision;
        tally.register(&collision)?;
        assert_eq!(tally.len(), 3);
        Ok(())
    }

    #[test]
    fn record_batch_count_mismatch_errors() -> Result<(), McTransportError> {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        assert!(tally.record_batch(&[1.0, 2.0]).is_err());
        tally.record_batch(&[1.0])?;
        Ok(())
    }

    #[test]
    fn summarize_matches_hand_computed() -> Result<(), McTransportError> {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        // Batch scores 2, 4, 6: mean 4, sample variance 4, var of mean
        // 4/3, rel err sqrt(4/3)/4.
        for score in [2.0, 4.0, 6.0] {
            tally.record_batch(&[score])?;
        }
        let summaries = tally.summarize();
        let first = summaries
            .first()
            .ok_or_else(|| McTransportError::Tally("missing summary".into()))?;
        assert!(approx(first.mean, 4.0));
        let expected_rel = (4.0_f64 / 3.0).sqrt() / 4.0;
        assert!(approx(first.rel_err, expected_rel));
        assert_eq!(first.wilks_95_95, None);
        Ok(())
    }

    #[test]
    fn variance_is_stable_for_large_offsets() -> Result<(), McTransportError> {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        for score in [1e12 + 2.0, 1e12 + 4.0, 1e12 + 6.0] {
            tally.record_batch(&[score])?;
        }
        let summaries = tally.summarize();
        let first = summaries
            .first()
            .ok_or_else(|| McTransportError::Tally("missing summary".into()))?;
        // sigma_of_mean = mean * rel_err recovers sqrt(4/3) without
        // comparing two very small relative errors directly.
        let sigma_of_mean = first.mean * first.rel_err;
        assert!(approx(sigma_of_mean, (4.0_f64 / 3.0).sqrt()));
        Ok(())
    }

    #[test]
    fn summarize_without_batches_is_nan() -> Result<(), McTransportError> {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        let summaries = tally.summarize();
        let first = summaries
            .first()
            .ok_or_else(|| McTransportError::Tally("missing summary".into()))?;
        assert!(first.mean.is_nan());
        assert!(first.rel_err.is_nan());
        Ok(())
    }

    #[test]
    fn wilks_bound_needs_59_samples_for_95_95() {
        // ln(0.05)/ln(0.95) = 58.40... -> 59 samples required.
        let scores: Vec<f64> = (1..=58).map(f64::from).collect();
        assert_eq!(wilks_upper_bound(&scores, 0.95, 0.95), None);
        let scores: Vec<f64> = (1..=59).map(f64::from).collect();
        assert_eq!(wilks_upper_bound(&scores, 0.95, 0.95), Some(59.0));
        // The bound is the sample maximum (ordering property).
        let mut shuffled = scores.clone();
        shuffled.reverse();
        assert_eq!(wilks_upper_bound(&shuffled, 0.95, 0.95), Some(59.0));
    }

    #[test]
    fn wilks_bound_rejects_invalid_inputs() {
        let scores = vec![1.0; 100];
        assert_eq!(wilks_upper_bound(&scores, 0.0, 0.95), None);
        assert_eq!(wilks_upper_bound(&scores, 1.0, 0.95), None);
        assert_eq!(wilks_upper_bound(&scores, 0.95, 0.0), None);
        assert_eq!(wilks_upper_bound(&scores, 0.95, 1.0), None);
        assert_eq!(wilks_upper_bound(&scores, f64::NAN, 0.95), None);
        assert_eq!(wilks_upper_bound(&[], 0.95, 0.95), None);
        let mut non_finite = scores.clone();
        non_finite[0] = f64::NAN;
        assert_eq!(wilks_upper_bound(&non_finite, 0.95, 0.95), None);
    }

    #[test]
    fn summarize_reports_wilks_when_enough_batches() -> Result<(), McTransportError> {
        let mut tally = BatchTally::default();
        tally.register(&req(1))?;
        for batch in 1..=59_i32 {
            tally.record_batch(&[f64::from(batch)])?;
        }
        let summaries = tally.summarize();
        let first = summaries
            .first()
            .ok_or_else(|| McTransportError::Tally("missing summary".into()))?;
        assert_eq!(first.wilks_95_95, Some(59.0));
        // Fewer than 59 active batches: no bound.
        let mut small = BatchTally::default();
        small.register(&req(1))?;
        for batch in 1..=58_i32 {
            small.record_batch(&[f64::from(batch)])?;
        }
        let summaries = small.summarize();
        let first = summaries
            .first()
            .ok_or_else(|| McTransportError::Tally("missing summary".into()))?;
        assert_eq!(first.wilks_95_95, None);
        Ok(())
    }
}
