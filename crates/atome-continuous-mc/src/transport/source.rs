// SPDX-License-Identifier: MIT

//! # Source — external source distributions
//!
//! External neutron source specifications ([`SourceDist`]) and deterministic
//! counter-based sampling ([`SourceSampler`], [`IsotropicSource`]) supporting
//! point isotropic and mono-energetic beam sources (volumetric and 14.1 `MeV`
//! D-T fusion spectra fail closed until their geometry/spectrum hooks land).
//!
//! All randomness comes strictly from counter-based streams in
//! `atome_mc_kernel::rng` so source banks replay bit-for-bit identically.

use atome_mc_kernel::geometry::{Direction, Point};
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::transport::error::McTransportError;
use crate::transport::history::SourceParticle;

// - enumerations section                                                             - //

/// External source distribution (fixed-source and eigenvalue initialization).
#[derive(Debug, Clone, PartialEq)]
pub enum SourceDist {
    /// Point isotropic source.
    Point {
        /// Source position.
        position: Point,
        /// Mono-energetic source energy (eV).
        energy: f64,
    },
    /// Mono-energetic beam source (fixed position and direction).
    ///
    /// MVP addition for analytic slab tests (spec deviation, additive).
    Beam {
        /// Source position.
        position: Point,
        /// Fixed beam direction (unit vector).
        direction: Direction,
        /// Mono-energetic source energy (eV).
        energy: f64,
    },
    /// Uniform volumetric source over a cell.
    Volume {
        /// Cell index.
        cell: u32,
    },
    /// D-T 14.1 `MeV` fusion source spectrum (Tier 3).
    DeuteriumTritium,
}

// - traits and sampler structures section                                            - //

/// Source sampling (counter-based streams only).
pub trait SourceSampler {
    /// Samples the next source particle.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Source`] for distributions not yet
    /// implemented.
    fn sample(
        &self,
        dist: &SourceDist,
        rng: &mut SplitMix64,
    ) -> Result<SourceParticle, McTransportError>;
}

/// Isotropic and fixed-beam source sampler implementing [`SourceSampler`].
///
/// ```
/// use atome_mc_kernel::geometry::Point;
/// use atome_mc_kernel::rng::SplitMix64;
/// use atome_continuous_mc::transport::error::McTransportError;
/// use atome_continuous_mc::transport::source::{IsotropicSource, SourceDist, SourceSampler};
///
/// # fn main() -> Result<(), McTransportError> {
/// let dist = SourceDist::Point {
///     position: Point::new(0.0, 0.0, 0.0),
///     energy: 1.0e6,
/// };
/// let mut rng = SplitMix64::from_state(42);
/// let birth = IsotropicSource.sample(&dist, &mut rng)?;
/// assert!((birth.direction.dot(&birth.direction) - 1.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct IsotropicSource;

// - helper functions section                                                         - //

#[inline]
fn next_source_f64(rng: &mut SplitMix64) -> Result<f64, McTransportError> {
    rng.next_f64()
        .map_err(|err| McTransportError::Source(format!("rng: {err}")))
}

/// Samples an isotropic unit direction (cos θ uniform on [-1, 1],
/// azimuth uniform on [0, 2π)) from a counter-based stream.
///
/// Shared by the point source and the eigenvalue fission banker so
/// both draw from the same distribution with the same draw order.
///
/// # Errors
///
/// Returns [`McTransportError::Source`] on RNG exhaustion or direction
/// construction failure.
#[inline]
pub(crate) fn sample_isotropic_direction(
    rng: &mut SplitMix64,
) -> Result<Direction, McTransportError> {
    let mu = 2.0 * next_source_f64(rng)? - 1.0;
    let phi = 2.0 * std::f64::consts::PI * next_source_f64(rng)?;
    let sin_theta = (1.0 - mu * mu).sqrt();
    let (sin_phi, cos_phi) = phi.sin_cos();
    Direction::new(sin_theta * cos_phi, sin_theta * sin_phi, mu)
        .map_err(|err| McTransportError::Source(format!("direction: {err}")))
}

// - sampler implementation section                                                   - //

impl SourceSampler for IsotropicSource {
    #[inline]
    fn sample(
        &self,
        dist: &SourceDist,
        rng: &mut SplitMix64,
    ) -> Result<SourceParticle, McTransportError> {
        match dist {
            SourceDist::Point { position, energy } => {
                let direction = sample_isotropic_direction(rng)?;
                Ok(SourceParticle {
                    position: position.clone(),
                    direction,
                    energy: *energy,
                })
            }
            SourceDist::Beam {
                position,
                direction,
                energy,
            } => Ok(SourceParticle {
                position: position.clone(),
                direction: direction.clone(),
                energy: *energy,
            }),
            SourceDist::Volume { .. } | SourceDist::DeuteriumTritium => Err(
                McTransportError::Source("distribution not implemented in MVP".into()),
            ),
        }
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn rng() -> SplitMix64 {
        SplitMix64::from_state(0)
    }

    #[test]
    fn beam_source_is_deterministic() -> Result<(), McTransportError> {
        let direction = Direction::new(1.0, 0.0, 0.0)
            .map_err(|err| McTransportError::Source(format!("dir: {err}")))?;
        let dist = SourceDist::Beam {
            position: Point::new(1.0, 2.0, 3.0),
            direction,
            energy: 1.0e6,
        };
        let sampler = IsotropicSource;
        let particle = sampler.sample(&dist, &mut rng())?;
        assert_eq!(particle.position, Point::new(1.0, 2.0, 3.0));
        assert!((particle.direction.u - 1.0).abs() < 1e-12);
        assert!((particle.energy - 1.0e6).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn point_source_direction_is_unit() -> Result<(), McTransportError> {
        let dist = SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: 1.0e6,
        };
        let sampler = IsotropicSource;
        let mut stream = rng();
        for _ in 0..100 {
            let particle = sampler.sample(&dist, &mut stream)?;
            let norm = (particle.direction.u * particle.direction.u
                + particle.direction.v * particle.direction.v
                + particle.direction.w * particle.direction.w)
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn unsupported_distributions_error() {
        let sampler = IsotropicSource;
        assert!(
            sampler
                .sample(&SourceDist::Volume { cell: 0 }, &mut rng())
                .is_err()
        );
        assert!(
            sampler
                .sample(&SourceDist::DeuteriumTritium, &mut rng())
                .is_err()
        );
    }
}
