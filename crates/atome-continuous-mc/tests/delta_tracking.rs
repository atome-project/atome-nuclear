// SPDX-License-Identifier: MIT

//! Integration tests for the multi-region Woodcock delta-tracking driver
//! (runtime twin of `rocq/L1_MC_Woodcock.v`).
//!
//! Verifies:
//! 1. Multi-region heterogeneous slab statistical parity within 3 sigma
//!    between analog `CpuTransport` and Woodcock delta-tracking (both leakage
//!    fraction and per-region collision-estimator tallies).
//! 2. Fixed-seed bit-determinism of Woodcock delta-tracking.
//! 3. Fail-closed errors on invalid majorant (`Sigma_t > Sigma_maj`) and
//!    virtual-step budget exhaustion (`MAX_DELTA_STEPS`).
//! 4. Virtual-collision diagnostic accounting (`virtual_fraction` matches
//!    theoretical `1 - Sigma_t / Sigma_maj` on a uniform slab within 3 sigma).

use atome_continuous_mc::data::schema::{
    DOPPLER_MIN_K, ReactionChannel, TemperatureTable,
};
use atome_continuous_mc::data::toy;
use atome_continuous_mc::data::xs::Material;
use atome_continuous_mc::transport::error::McTransportError;
use atome_continuous_mc::transport::history::{
    CpuTransport, HistoryOutcome, MAX_DELTA_STEPS, RunConfig, SourceParticle,
    TransportContext,
};
use atome_continuous_mc::transport::source::SourceDist;
use atome_continuous_mc::transport::tally::{EstimatorKind, TallyRequest, TallySummary};
use atome_continuous_mc::transport::woodcock::{
    MaterialTotalXs, MultiRegionTotalXs, RegionMap,
};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::TallyId;
use atome_mc_kernel::geometry::{Direction, Geometry, Point};
use atome_mc_kernel::rng::SplitMix64;
use atome_mc_kernel::woodcock::{DeltaTracking, Majorant, TotalXs};

// - constants and helpers section                                                    - //

const SEED: u64 = 0xDE1A_2026;
const BIRTH_X: f64 = 1.0e-6;

struct ZeroTotalXs;

impl TotalXs for ZeroTotalXs {
    fn total(&self, _position: &Point, _energy: f64) -> Result<f64, McError> {
        Ok(0.0)
    }
}

fn region_table(
    sigma_t: f64,
    sigma_s: f64,
    sigma_c: f64,
) -> Result<TemperatureTable, McTransportError> {
    TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e5, 1.0e6, 1.0e7],
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![sigma_t; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![sigma_s; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![sigma_c; 3],
                secondary: None,
            },
        ],
        vec![],
    )
    .map_err(|err| McTransportError::History(format!("table: {err}")))
}

/// Two-region heterogeneous slab:
/// - Region 0: `[0, 30 cm]`, scattering-dominated (`Sigma_t = 0.04`,
///   `Sigma_s = 0.03`, `Sigma_c = 0.01 /cm`)
/// - Region 1: `[30, 80 cm]`, stronger absorber (`Sigma_t = 0.08`,
///   `Sigma_s = 0.04`, `Sigma_c = 0.04 /cm`)
fn heterogeneous_slab(
    active_batches: u32,
    histories_per_batch: u64,
    seed: u64,
) -> Result<(TransportContext, RegionMap), McTransportError> {
    let (geometry, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])?;
    let tables = vec![region_table(0.4, 0.3, 0.1)?, region_table(0.8, 0.4, 0.4)?];
    let materials = vec![
        Material {
            id: 0,
            nuclides: vec![(0, 0.1)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 0.1)],
        },
    ];
    let direction = Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McTransportError::Source(format!("dir: {err}")))?;
    let ctx = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Beam {
            position: Point::new(BIRTH_X, 0.0, 0.0),
            direction,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches,
            histories_per_batch,
            seed,
        },
    };
    Ok((ctx, regions))
}

fn capture_collision_tally(cell: u32) -> TallyRequest {
    TallyRequest {
        id: TallyId {
            cell,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::Collision,
    }
}

fn find_tally(
    tallies: &[TallySummary],
    cell: u32,
) -> Result<&TallySummary, McTransportError> {
    tallies
        .iter()
        .find(|t| t.id.cell == cell && t.kind == EstimatorKind::Collision)
        .ok_or_else(|| McTransportError::Tally(format!("missing cell {cell} tally")))
}

// - tests section                                                                    - //

#[test]
fn heterogeneous_slab_analog_and_delta_agree_within_3_sigma()
-> Result<(), McTransportError> {
    let (ctx, regions) = heterogeneous_slab(10, 10_000, SEED)?;

    let mut analog = CpuTransport::new().with_regions(regions.clone());
    analog.register_tally(&capture_collision_tally(0))?;
    analog.register_tally(&capture_collision_tally(1))?;
    let analog_summary = analog.run_fixed_source(&ctx)?;

    let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
    let majorant = total_xs
        .majorant_over_tables()
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;
    let mut delta = CpuTransport::new().with_regions(regions.clone());
    delta.register_tally(&capture_collision_tally(0))?;
    delta.register_tally(&capture_collision_tally(1))?;
    let delta_summary = delta.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;

    assert_eq!(analog_summary.histories, delta_summary.histories);
    assert_eq!(
        delta_summary.leaked + delta_summary.absorbed,
        delta_summary.histories
    );
    assert!(delta.delta_tracker().virtual_collisions() > 0);
    assert!(delta.delta_tracker().real_collisions() > 0);

    // 1. Leakage parity within 3 combined binomial sigma.
    let n = count_to_f64(analog_summary.histories);
    let p_a = analog_summary.leakage_fraction;
    let p_d = delta_summary.leakage_fraction;
    let sigma_leak = ((p_a * (1.0 - p_a) + p_d * (1.0 - p_d)) / n).sqrt();
    let z_leak = (p_a - p_d).abs() / sigma_leak;
    assert!(
        z_leak <= 3.0,
        "leakage analog {p_a:.6} vs delta {p_d:.6} (z = {z_leak:.2} > 3.0)"
    );

    // 2. Per-region capture collision-estimator parity within 3 combined sigma.
    for cell in [0_u32, 1_u32] {
        let ta = find_tally(&analog_summary.tallies, cell)?;
        let td = find_tally(&delta_summary.tallies, cell)?;
        let sa = (ta.mean * ta.rel_err).abs();
        let sd = (td.mean * td.rel_err).abs();
        let combined_sigma = sa.hypot(sd);
        let z = (ta.mean - td.mean).abs() / combined_sigma;
        assert!(
            z <= 3.0,
            "cell {cell} capture tally analog {:.6} vs delta {:.6} (z = {z:.2} > 3.0)",
            ta.mean,
            td.mean
        );
    }
    Ok(())
}

#[test]
fn delta_tracking_is_bit_deterministic() -> Result<(), McTransportError> {
    let (ctx, regions) = heterogeneous_slab(4, 1_000, SEED)?;
    let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
    let majorant = total_xs
        .majorant_over_tables()
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;

    let mut run_a = CpuTransport::new().with_regions(regions.clone());
    run_a.register_tally(&capture_collision_tally(0))?;
    run_a.register_tally(&capture_collision_tally(1))?;
    let sa = run_a.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;

    let mut run_b = CpuTransport::new().with_regions(regions.clone());
    run_b.register_tally(&capture_collision_tally(0))?;
    run_b.register_tally(&capture_collision_tally(1))?;
    let sb = run_b.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;

    assert_eq!(sa.histories, sb.histories);
    assert_eq!(sa.leaked, sb.leaked);
    assert_eq!(sa.absorbed, sb.absorbed);
    assert_eq!(sa.leakage_fraction.to_bits(), sb.leakage_fraction.to_bits());
    assert_eq!(
        run_a.delta_tracker().real_collisions(),
        run_b.delta_tracker().real_collisions()
    );
    assert_eq!(
        run_a.delta_tracker().virtual_collisions(),
        run_b.delta_tracker().virtual_collisions()
    );
    assert_eq!(
        run_a.delta_tracker().boundary_events(),
        run_b.delta_tracker().boundary_events()
    );
    for (ta, tb) in sa.tallies.iter().zip(&sb.tallies) {
        assert_eq!(ta.mean.to_bits(), tb.mean.to_bits());
        assert_eq!(ta.rel_err.to_bits(), tb.rel_err.to_bits());
    }
    Ok(())
}

#[test]
fn invalid_majorant_and_virtual_budget_exhaustion_fail_closed()
-> Result<(), McTransportError> {
    let geometry = Geometry::sphere(5_000.0)
        .map_err(|err| McTransportError::History(format!("sphere: {err}")))?;
    let tables = vec![
        toy::fissile_table()
            .map_err(|err| McTransportError::History(format!("table: {err}")))?,
    ];
    let direction = Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McTransportError::Source(format!("dir: {err}")))?;
    let birth = SourceParticle {
        position: Point::new(0.0, 0.0, 0.0),
        direction,
        energy: toy::TOY_SOURCE_ENERGY,
    };
    let ctx = TransportContext {
        geometry,
        materials: vec![toy::fissile_material()],
        tables: tables.clone(),
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 1,
            histories_per_batch: 1,
            seed: SEED,
        },
    };

    // 1. Invalid majorant: material Sigma_t = 0.02 /cm > majorant 0.01 /cm.
    let bad_majorant = Majorant::new(vec![1.0e5, 1.0e7], vec![0.01, 0.01])
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;
    let mat = toy::fissile_material();
    let total_xs = MaterialTotalXs::new(&mat, &tables);
    let mut transport = CpuTransport::new();
    let mut rng = SplitMix64::from_state(0xBAD_0001);
    let err =
        transport.run_delta_history(&ctx, &bad_majorant, &total_xs, &birth, &mut rng);
    assert!(err.is_err(), "Sigma_t > Sigma_maj must fail closed");

    // 2. Virtual-step budget exhaustion: Sigma_t = 0 inside a 5000 cm sphere
    //    with huge majorant Sigma_maj = 1000 /cm hits MAX_DELTA_STEPS before
    //    reaching the boundary (~10 cm flight << 5000 cm).
    let huge_majorant = Majorant::new(vec![1.0e5, 1.0e7], vec![1_000.0, 1_000.0])
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;
    let mut budget_transport = CpuTransport::new();
    let mut budget_rng = SplitMix64::from_state(0xBAD_0002);
    let budget_err = budget_transport.run_delta_history(
        &ctx,
        &huge_majorant,
        &ZeroTotalXs,
        &birth,
        &mut budget_rng,
    );
    assert!(
        budget_err.is_err(),
        "virtual-step budget exhaustion must fail closed"
    );
    assert_eq!(
        budget_transport.delta_tracker().virtual_collisions(),
        MAX_DELTA_STEPS
    );

    // 3. Fission-mode Woodcock history produces valid Fission/Absorbed/Leaked.
    let valid_majorant = Majorant::new(vec![1.0e5, 1.0e7], vec![0.04, 0.04])
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;
    let mut fission_transport = CpuTransport::new();
    let mut fission_rng = SplitMix64::from_state(0xF155_DE1A);
    let mut saw_fission = false;
    for _ in 0..32 {
        let outcome = fission_transport.run_delta_history_with_fission(
            &ctx,
            &valid_majorant,
            &total_xs,
            &birth,
            &mut fission_rng,
            Some(toy::TOY_FISSILE_NU),
        )?;
        if let HistoryOutcome::Fission { secondaries, .. } = outcome {
            assert!((2..=3).contains(&secondaries));
            saw_fission = true;
            break;
        }
    }
    assert!(saw_fission, "expected fission outcome in fissile sphere");
    Ok(())
}

#[test]
fn uniform_slab_virtual_fraction_matches_theoretical_within_3_sigma()
-> Result<(), McTransportError> {
    // Uniform absorber slab: Sigma_t = 0.025 /cm, inflated majorant = 0.10 /cm.
    // Theoretical virtual fraction inside the slab: 1 - 0.025 / 0.10 = 0.75.
    let geometry = Geometry::slab_x(toy::TOY_SLAB_THICKNESS)
        .map_err(|err| McTransportError::History(format!("slab: {err}")))?;
    let tables = vec![
        toy::absorber_table()
            .map_err(|err| McTransportError::History(format!("table: {err}")))?,
    ];
    let direction = Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McTransportError::Source(format!("dir: {err}")))?;
    let ctx = TransportContext {
        geometry,
        materials: vec![toy::slab_material()],
        tables: tables.clone(),
        source: SourceDist::Beam {
            position: Point::new(BIRTH_X, 0.0, 0.0),
            direction,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 5,
            histories_per_batch: 4_000,
            seed: SEED,
        },
    };
    let sigma_maj = 0.10;
    let majorant = Majorant::new(vec![1.0e5, 1.0e7], vec![sigma_maj, sigma_maj])
        .map_err(|err| McTransportError::History(format!("majorant: {err}")))?;
    let total_xs = MultiRegionTotalXs::from_context(&ctx, None);
    let mut delta = CpuTransport::new();
    let summary = delta.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;

    // Analytic leakage matches exp(-0.025 * (100 - BIRTH_X)) within 3 sigma.
    let expected_leak = (-0.025 * (toy::TOY_SLAB_THICKNESS - BIRTH_X)).exp();
    let n_hist = count_to_f64(summary.histories);
    let sigma_leak = (expected_leak * (1.0 - expected_leak) / n_hist).sqrt();
    assert!(
        (summary.leakage_fraction - expected_leak).abs() <= 3.0 * sigma_leak,
        "uniform slab delta leakage {:.6} vs analytic {expected_leak:.6}",
        summary.leakage_fraction
    );

    // Virtual fraction matches theoretical 1 - Sigma_t / Sigma_maj = 0.75 within 3 sigma.
    let dt = delta.delta_tracker();
    let total_events =
        u64::from(dt.real_collisions()) + u64::from(dt.virtual_collisions());
    assert!(total_events > 50_000);
    let p_virt = 1.0 - 0.025 / sigma_maj;
    let sigma_virt = (p_virt * (1.0 - p_virt) / count_to_f64(total_events)).sqrt();
    let measured_virt = dt.virtual_fraction();
    assert!(
        (measured_virt - p_virt).abs() <= 3.0 * sigma_virt,
        "virtual fraction {measured_virt:.6} vs {p_virt:.6} (3 sigma = {:.6})",
        3.0 * sigma_virt
    );
    Ok(())
}
