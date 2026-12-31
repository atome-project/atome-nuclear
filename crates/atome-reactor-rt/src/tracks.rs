// SPDX-License-Identifier: MIT

//! # Live Monte Carlo neutron tracklet cascade generator
//!
//! Generates deterministic free-flight, scatter, capture, and fission-burst
//! tracklets using [`atome_mc_kernel::rng::SplitMix64`] inside the exposed
//! cutaway region (Superphénix) or Cherenkov water channels (PWR). Both CPU
//! and CUDA renderers consume the exact same `SoA` [`TrackletBuffer`].

use crate::scene::{SPX_CORE_HALF_H, SPX_CUTAWAY_HALF_RAD, SceneKind};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use std::f64::consts::TAU;

// - constants section                                                                - //

/// Fixed maximum number of simultaneous tracklets passed to `reactor_rt.cu`.
pub const MAX_TRACKLETS: usize = 96;

/// Fast fission neutron track (`14 MeV`–`2 MeV`, electric white-violet).
pub const TRACK_FAST: u32 = 0;

/// Intermediate scattered neutron track (`100 keV`–`1 MeV`, golden amber).
pub const TRACK_SCATTER: u32 = 1;

/// Thermalized neutron / prompt gamma track (sapphire-cyan).
pub const TRACK_THERMAL: u32 = 2;

/// Compact `SoA` buffer of glowing Monte Carlo neutron tracklet segments.
#[derive(Debug, Clone)]
pub struct TrackletBuffer {
    /// Segment start `x` coordinate.
    pub x0: Vec<f64>,
    /// Segment start `y` coordinate.
    pub y0: Vec<f64>,
    /// Segment start `z` coordinate.
    pub z0: Vec<f64>,
    /// Segment end `x` coordinate.
    pub x1: Vec<f64>,
    /// Segment end `y` coordinate.
    pub y1: Vec<f64>,
    /// Segment end `z` coordinate.
    pub z1: Vec<f64>,
    /// Energy/event classification (`TRACK_FAST`, `TRACK_SCATTER`, `TRACK_THERMAL`).
    pub kind: Vec<u32>,
    /// Luminous weight scaled by local flux & SCRAM suppression.
    pub intensity: Vec<f64>,
}

impl TrackletBuffer {
    /// Active number of tracklets in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.x0.len()
    }

    /// Returns `true` if no tracklets are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x0.is_empty()
    }
}

/// Samples a deterministic isotropic unit direction from `rng`.
fn sample_dir(rng: &mut SplitMix64) -> Result<[f64; 3], McError> {
    let mu = 2.0 * rng.next_f64()? - 1.0;
    let phi = TAU * rng.next_f64()?;
    let st = (1.0 - mu * mu).max(0.0).sqrt();
    Ok([st * phi.cos(), st * phi.sin(), mu])
}

/// Generates a deterministic, SCRAM-reactive cascade of MC neutron tracklets.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::SceneKind;
/// use atome_reactor_rt::tracks::{MAX_TRACKLETS, generate_tracklets};
///
/// let a = generate_tracklets(SceneKind::Spx, 42, 0.35, 0.15)?;
/// let b = generate_tracklets(SceneKind::Spx, 42, 0.35, 0.15)?;
/// assert_eq!(a.len(), MAX_TRACKLETS);
/// assert_eq!(a.x0, b.x0);
/// # Ok::<(), atome_mc_kernel::error::McError>(())
/// ```
///
/// # Errors
/// Returns [`McError`] if the bounded `SplitMix64` stream allocator rejects inputs.
pub fn generate_tracklets(
    scene: SceneKind,
    seed: u64,
    time_phase: f64,
    rod_insertion: f64,
) -> Result<TrackletBuffer, McError> {
    let n_tracks = MAX_TRACKLETS;
    let mut buf = TrackletBuffer {
        x0: Vec::with_capacity(n_tracks),
        y0: Vec::with_capacity(n_tracks),
        z0: Vec::with_capacity(n_tracks),
        x1: Vec::with_capacity(n_tracks),
        y1: Vec::with_capacity(n_tracks),
        z1: Vec::with_capacity(n_tracks),
        kind: Vec::with_capacity(n_tracks),
        intensity: Vec::with_capacity(n_tracks),
    };
    let n_u64 = u64::try_from(n_tracks).unwrap_or(96);
    let alloc = StreamAllocator::new(24, n_u64)?;
    let flux_scale = match scene {
        SceneKind::Spx => {
            (1.0 - 0.78 * rod_insertion.clamp(0.0, 1.0).powf(1.15)).max(0.14)
        }
        SceneKind::Pwr => {
            (1.0 - 0.72 * rod_insertion.clamp(0.0, 1.0).powf(1.10)).max(0.18)
        }
    };
    let phase = time_phase.rem_euclid(1.0);
    let mut idx = 0_u64;
    while idx < n_u64 {
        let range = alloc.allocate(0, idx)?;
        let mut rng = SplitMix64::from_range(seed ^ 0xA701_CAFE_u64, &range)?;
        let born_phase = rng.next_f64()?;
        let life = (phase - born_phase).rem_euclid(1.0);
        // Short bright bursts that travel outward along real straight flight paths.
        let fade = (1.0 - life).powi(2) * (life * 14.0).min(1.0);
        let dir = sample_dir(&mut rng)?;
        let (orig, speed, seg_len, kind) = match scene {
            SceneKind::Spx => {
                // Place neutrons in the visible 120° cutaway cavity so they sparkle clearly.
                let r_birth = 0.25 + 2.05 * rng.next_f64()?.sqrt();
                let ang = (2.0 * rng.next_f64()? - 1.0) * (SPX_CUTAWAY_HALF_RAD * 0.88);
                let z_birth = (2.0 * rng.next_f64()? - 1.0) * (SPX_CORE_HALF_H * 0.92);
                let u = rng.next_f64()?;
                let k = if u < 0.42 {
                    TRACK_FAST
                } else if u < 0.84 {
                    TRACK_SCATTER
                } else {
                    TRACK_THERMAL
                };
                let sp = 0.45 + 0.85 * rng.next_f64()?;
                let sl = 0.22 + 0.34 * rng.next_f64()?;
                (
                    [r_birth * ang.cos(), r_birth * ang.sin(), z_birth],
                    sp,
                    sl,
                    k,
                )
            }
            SceneKind::Pwr => {
                let x = (2.0 * rng.next_f64()? - 1.0) * 0.96;
                let y = (2.0 * rng.next_f64()? - 1.0) * 0.96;
                let z = (2.0 * rng.next_f64()? - 1.0) * 0.95;
                let u = rng.next_f64()?;
                let k = if u < 0.25 {
                    TRACK_FAST
                } else if u < 0.55 {
                    TRACK_SCATTER
                } else {
                    TRACK_THERMAL
                };
                let sp = 0.35 + 0.65 * rng.next_f64()?;
                let sl = 0.18 + 0.28 * rng.next_f64()?;
                ([x, y, z], sp, sl, k)
            }
        };
        let d_start = life * speed;
        let d_end = d_start + seg_len;
        buf.x0.push(orig[0] + dir[0] * d_start);
        buf.y0.push(orig[1] + dir[1] * d_start);
        buf.z0.push(orig[2] + dir[2] * d_start);
        buf.x1.push(orig[0] + dir[0] * d_end);
        buf.y1.push(orig[1] + dir[1] * d_end);
        buf.z1.push(orig[2] + dir[2] * d_end);
        buf.kind.push(kind);
        buf.intensity
            .push(fade * flux_scale * (0.55 + 0.85 * rng.next_f64()?));
        idx += 1;
    }
    Ok(buf)
}
