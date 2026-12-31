// SPDX-License-Identifier: MIT

//! MVP integration tests: analytic slab benchmarks against the CPU
//! reference transport.
//!
//! - Pure absorber beam: leakage fraction must match
//!   `exp(-Sigma_a * (L - x0))` within 5 binomial sigma.
//! - Bit determinism: same seed gives identical results.
//! - Pure scatterer: track-length and collision estimators agree
//!   within combined sigma; every history leaks (no absorption).
//! - Void cell: zero total xs leaks without collisions.
//! - Birth outside the geometry fails closed.

use atome_continuous_mc::data::toy;
use atome_continuous_mc::data::xs::Material;
use atome_continuous_mc::transport::error::McTransportError;
use atome_continuous_mc::transport::history::{
    CpuTransport, HistoryLoop, RunConfig, TransportContext,
};
use atome_continuous_mc::transport::source::SourceDist;
use atome_continuous_mc::transport::tally::{EstimatorKind, TallyRequest};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::estimator::TallyId;
use atome_mc_kernel::geometry::{Direction, Geometry, Point};

// - constants and helpers section                                                    - //

/// Birth x position: strictly inside the slab (CSG regions are open;
/// the analytic target accounts for the offset exactly).
const BIRTH_X: f64 = 1e-6;

/// Fixed master seed for all tests (deterministic replay).
const SEED: u64 = 0x5EED_1234;

fn beam_direction() -> Result<Direction, McTransportError> {
    Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McTransportError::Source(format!("beam direction: {err}")))
}

fn geometry() -> Result<Geometry, McTransportError> {
    Geometry::slab_x(toy::TOY_SLAB_THICKNESS)
        .map_err(|err| McTransportError::History(format!("geometry: {err}")))
}

fn beam_source() -> Result<SourceDist, McTransportError> {
    Ok(SourceDist::Beam {
        position: Point::new(BIRTH_X, 0.0, 0.0),
        direction: beam_direction()?,
        energy: toy::TOY_SOURCE_ENERGY,
    })
}

fn absorber_ctx(
    active_batches: u32,
    histories_per_batch: u64,
) -> Result<TransportContext, McTransportError> {
    Ok(TransportContext {
        geometry: geometry()?,
        materials: vec![toy::slab_material()],
        tables: vec![
            toy::absorber_table()
                .map_err(|err| McTransportError::History(format!("table: {err}")))?,
        ],
        source: beam_source()?,
        config: RunConfig {
            inactive_batches: 0,
            active_batches,
            histories_per_batch,
            seed: SEED,
        },
    })
}

fn tally_request(reaction: u32, kind: EstimatorKind) -> TallyRequest {
    TallyRequest {
        id: TallyId {
            cell: 0,
            reaction,
            energy_bin: 0,
        },
        kind,
    }
}

fn tally_for(
    summary: &atome_continuous_mc::transport::history::FixedSourceSummary,
    kind: EstimatorKind,
) -> Result<&atome_continuous_mc::transport::tally::TallySummary, McTransportError> {
    summary
        .tallies
        .iter()
        .find(|tally| tally.kind == kind)
        .ok_or_else(|| McTransportError::Tally("missing tally summary".into()))
}

// - tests section                                                                    - //

#[test]
fn slab_leakage_matches_analytic() -> Result<(), McTransportError> {
    let ctx = absorber_ctx(10, 10_000)?;
    let mut transport = CpuTransport::new();
    transport.register_tally(&tally_request(102, EstimatorKind::TrackLength))?;
    let summary = transport.run_fixed_source(&ctx)?;

    let n = count_to_f64(summary.histories);
    // Analytic leakage for a pure absorber beam: exp(-Sigma_a * (L-x0)).
    let sigma_a = toy::TOY_ABSORBER_DENSITY * toy::TOY_ABSORBER_SIGMA_A;
    let expected = (-sigma_a * (toy::TOY_SLAB_THICKNESS - BIRTH_X)).exp();
    // Binomial sigma of the leakage-fraction estimator.
    let sigma = (expected * (1.0 - expected) / n).sqrt();
    let deviation = (summary.leakage_fraction - expected).abs();
    assert!(
        deviation <= 5.0 * sigma,
        "leakage {} vs analytic {} (deviation {}, 5 sigma {})",
        summary.leakage_fraction,
        expected,
        deviation,
        5.0 * sigma
    );
    assert_eq!(summary.leaked + summary.absorbed, summary.histories);
    // Capture track-length is normalized per source neutron and has the
    // analytic target 1 - exp(-Sigma_a * L).
    let tally = tally_for(&summary, EstimatorKind::TrackLength)?;
    let expected_capture = 1.0 - expected;
    let tally_sigma = (tally.mean * tally.rel_err).abs();
    assert!(
        (tally.mean - expected_capture).abs() <= 5.0 * tally_sigma,
        "capture tally {} vs analytic {} (5 sigma {})",
        tally.mean,
        expected_capture,
        5.0 * tally_sigma
    );
    assert!(tally.mean > 0.0 && tally.mean < 1.0);
    assert!(tally.rel_err > 0.0 && tally.rel_err < 0.1);
    Ok(())
}

#[test]
fn run_is_bit_deterministic() -> Result<(), McTransportError> {
    let ctx = absorber_ctx(3, 1_000)?;
    let mut first = CpuTransport::new();
    first.register_tally(&tally_request(102, EstimatorKind::TrackLength))?;
    let s1 = first.run_fixed_source(&ctx)?;
    let mut second = CpuTransport::new();
    second.register_tally(&tally_request(102, EstimatorKind::TrackLength))?;
    let s2 = second.run_fixed_source(&ctx)?;
    assert_eq!(s1.histories, s2.histories);
    assert_eq!(s1.leaked, s2.leaked);
    assert_eq!(s1.leakage_fraction.to_bits(), s2.leakage_fraction.to_bits());
    let t1 = tally_for(&s1, EstimatorKind::TrackLength)?;
    let t2 = tally_for(&s2, EstimatorKind::TrackLength)?;
    assert_eq!(t1.kind, t2.kind);
    assert_eq!(t1.mean.to_bits(), t2.mean.to_bits());
    assert_eq!(t1.rel_err.to_bits(), t2.rel_err.to_bits());
    Ok(())
}

#[test]
fn batch_execution_order_does_not_change_streams() -> Result<(), McTransportError> {
    let ctx = absorber_ctx(2, 100)?;
    let mut sequential = CpuTransport::new();
    let first = sequential.run_batch(&ctx, 0)?;
    let second = sequential.run_batch(&ctx, 1)?;

    let mut reversed = CpuTransport::new();
    let reversed_second = reversed.run_batch(&ctx, 1)?;
    let reversed_first = reversed.run_batch(&ctx, 0)?;
    assert_eq!(first, reversed_first);
    assert_eq!(second, reversed_second);
    Ok(())
}

#[test]
fn scatterer_estimators_agree_and_leak() -> Result<(), McTransportError> {
    let ctx = TransportContext {
        geometry: geometry()?,
        materials: vec![toy::scatterer_material()],
        tables: vec![
            toy::scatterer_table()
                .map_err(|err| McTransportError::History(format!("table: {err}")))?,
        ],
        source: beam_source()?,
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 10,
            histories_per_batch: 10_000,
            seed: SEED,
        },
    };
    // Both estimator kinds share one TallyId but must remain distinct
    // accumulators in the same run.
    let mut transport = CpuTransport::new();
    transport.register_tally(&tally_request(1, EstimatorKind::TrackLength))?;
    transport.register_tally(&tally_request(1, EstimatorKind::Collision))?;
    let summary = transport.run_fixed_source(&ctx)?;
    assert_eq!(summary.tallies.len(), 2);

    // No absorption: every history eventually leaks.
    assert_eq!(summary.absorbed, 0);
    assert!(summary.leakage_fraction > 0.99);

    let track = tally_for(&summary, EstimatorKind::TrackLength)?;
    let collision = tally_for(&summary, EstimatorKind::Collision)?;
    let sigma_track = (track.mean * track.rel_err).abs();
    let sigma_collision = (collision.mean * collision.rel_err).abs();
    let combined = 5.0 * (sigma_track + sigma_collision);
    assert!(
        (track.mean - collision.mean).abs() <= combined,
        "estimators disagree: track {} vs collision {} (5 combined sigma {})",
        track.mean,
        collision.mean,
        combined
    );
    Ok(())
}

#[test]
fn inactive_batches_do_not_contaminate_summary() -> Result<(), McTransportError> {
    let mut ctx = absorber_ctx(3, 1_000)?;
    ctx.config.inactive_batches = 2;
    let mut transport = CpuTransport::new();
    let summary = transport.run_fixed_source(&ctx)?;
    let expected = u64::from(ctx.config.active_batches) * ctx.config.histories_per_batch;
    assert_eq!(summary.histories, expected);
    assert_eq!(summary.leaked + summary.absorbed, expected);
    Ok(())
}

#[test]
fn zero_histories_per_batch_fails_closed() -> Result<(), McTransportError> {
    let ctx = absorber_ctx(1, 0)?;
    let mut transport = CpuTransport::new();
    assert!(transport.run_fixed_source(&ctx).is_err());
    Ok(())
}

#[test]
fn void_cell_leaks_without_collision() -> Result<(), McTransportError> {
    let mut ctx = absorber_ctx(2, 100)?;
    // Zero atom density: Sigma_t = 0 everywhere (void).
    ctx.materials = vec![Material {
        id: 0,
        nuclides: vec![(0, 0.0)],
    }];
    let mut transport = CpuTransport::new();
    let summary = transport.run_fixed_source(&ctx)?;
    assert_eq!(summary.leaked, summary.histories);
    assert_eq!(summary.absorbed, 0);
    assert!((summary.leakage_fraction - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn birth_outside_geometry_errors() -> Result<(), McTransportError> {
    let mut ctx = absorber_ctx(1, 10)?;
    ctx.source = SourceDist::Beam {
        position: Point::new(-1.0, 0.0, 0.0),
        direction: beam_direction()?,
        energy: toy::TOY_SOURCE_ENERGY,
    };
    let mut transport = CpuTransport::new();
    assert!(transport.run_fixed_source(&ctx).is_err());
    Ok(())
}

#[test]
fn surface_current_matches_analytic_leakage() -> Result<(), McTransportError> {
    let ctx = absorber_ctx(10, 10_000)?;
    let mut transport = CpuTransport::new();
    // SurfaceCurrent MVP convention: TallyId.reaction carries the
    // surface arena index (slab_x: surface 0 = x=0 plane, surface 1 =
    // x=L plane).
    transport.register_tally(&tally_request(1, EstimatorKind::SurfaceCurrent))?;
    transport.register_tally(&tally_request(0, EstimatorKind::SurfaceCurrent))?;
    let summary = transport.run_fixed_source(&ctx)?;

    // Right boundary (surface 1): net current out estimates the
    // analytic leakage exp(-Sigma_a * (L - x0)).
    let right = summary
        .tallies
        .iter()
        .find(|tally| {
            tally.kind == EstimatorKind::SurfaceCurrent && tally.id.reaction == 1
        })
        .ok_or_else(|| McTransportError::Tally("missing right current tally".into()))?;
    let sigma_a = toy::TOY_ABSORBER_DENSITY * toy::TOY_ABSORBER_SIGMA_A;
    let expected = (-sigma_a * (toy::TOY_SLAB_THICKNESS - BIRTH_X)).exp();
    let sigma = (right.mean * right.rel_err).abs();
    assert!(
        (right.mean - expected).abs() <= 5.0 * sigma,
        "right current {} vs analytic {} (5 sigma {sigma})",
        right.mean,
        expected
    );
    // Left boundary (surface 0): the +x beam born at x≈0 never crosses
    // it, so the net current is exactly zero.
    let left = summary
        .tallies
        .iter()
        .find(|tally| {
            tally.kind == EstimatorKind::SurfaceCurrent && tally.id.reaction == 0
        })
        .ok_or_else(|| McTransportError::Tally("missing left current tally".into()))?;
    assert_eq!(left.mean.to_bits(), 0.0_f64.to_bits());
    Ok(())
}
