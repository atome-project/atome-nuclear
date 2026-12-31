// SPDX-License-Identifier: MIT

//! Best-Estimate Plus Uncertainty (`BEPU`) Wilks summary driver for `atome-sdk`.

use atome_uq::stats::{moments, wilks_95_95, wilks_two_sided_95_95};

use crate::error::{Result, SdkError};

// - structures section                                                               - //

/// Summary statistics and 95/95 Wilks tolerance limits over an i.i.d. replica sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WilksSummary {
    /// Total number of samples in the ensemble.
    pub n_replicas: usize,
    /// Sample mean.
    pub mean: f64,
    /// Unbiased sample standard deviation (`n - 1` denominator).
    pub std_dev: f64,
    /// One-sided 95/95 Wilks order statistic `m1` (`>= 1` for `N >= 59`).
    pub one_sided_order: usize,
    /// One-sided 95/95 lower tolerance bound.
    pub one_sided_lower: f64,
    /// One-sided 95/95 upper tolerance bound.
    pub one_sided_upper: f64,
    /// Simultaneous two-sided 95/95 Wilks order statistic `m2` (`>= 1` for `N >= 93`).
    pub two_sided_order: usize,
    /// Simultaneous two-sided 95/95 lower tolerance bound.
    pub two_sided_lower: f64,
    /// Simultaneous two-sided 95/95 upper tolerance bound.
    pub two_sided_upper: f64,
}

/// High-level BEPU statistical helper wrapping `atome-uq`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BepuDriver;

impl BepuDriver {
    // functions
    /// Minimum i.i.d. sample count for one-sided 95/95 Wilks bounds (`59`).
    #[must_use]
    pub const fn min_replicas_one_sided_95_95() -> usize {
        59
    }

    /// Minimum i.i.d. sample count for simultaneous two-sided 95/95 Wilks bounds (`93`).
    #[must_use]
    pub const fn min_replicas_two_sided_95_95() -> usize {
        93
    }

    /// Computes sample moments alongside one-sided and simultaneous two-sided 95/95 Wilks
    /// bounds over finite i.i.d. replica outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use atome_sdk::BepuDriver;
    ///
    /// let samples: Vec<f64> = (0..93).map(|i| 1.0 + 1.0e-4 * f64::from(i)).collect();
    /// let s = BepuDriver::summarize_wilks_95_95(&samples)?;
    /// assert_eq!(s.n_replicas, 93);
    /// assert!(s.two_sided_lower <= s.mean && s.mean <= s.two_sided_upper);
    /// # Ok::<(), atome_sdk::SdkError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`SdkError::InvalidSpec`] if `samples` is empty, contains non-finite values,
    /// or has fewer than `93` samples for two-sided 95/95 bounds.
    pub fn summarize_wilks_95_95(samples: &[f64]) -> Result<WilksSummary> {
        if samples.is_empty() {
            return Err(SdkError::InvalidSpec(
                "Wilks summary requires at least one sample".to_string(),
            ));
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(SdkError::InvalidSpec(
                "Wilks summary requires all finite samples".to_string(),
            ));
        }
        let m = moments(samples);
        let w1 = wilks_95_95(samples);
        let w2 = wilks_two_sided_95_95(samples);
        let (Some(lo1), Some(hi1)) = (w1.lower, w1.upper) else {
            return Err(SdkError::InvalidSpec(format!(
                "one-sided 95/95 Wilks requires at least {} samples (got {})",
                Self::min_replicas_one_sided_95_95(),
                samples.len()
            )));
        };
        let (Some(lo2), Some(hi2)) = (w2.lower, w2.upper) else {
            return Err(SdkError::InvalidSpec(format!(
                "two-sided 95/95 Wilks requires at least {} samples (got {})",
                Self::min_replicas_two_sided_95_95(),
                samples.len()
            )));
        };
        Ok(WilksSummary {
            n_replicas: samples.len(),
            mean: m.mean,
            std_dev: m.std,
            one_sided_order: w1.order,
            one_sided_lower: lo1,
            one_sided_upper: hi1,
            two_sided_order: w2.order,
            two_sided_lower: lo2,
            two_sided_upper: hi2,
        })
    }
}
