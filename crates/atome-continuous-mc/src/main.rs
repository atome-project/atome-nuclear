// SPDX-License-Identifier: MIT

//! # atome-mc CLI — benchmark runner
//!
//! Offline CLI interface (hand-rolled argument parsing; clap/serde manifests
//! land with external bundle runs):
//!
//! ```text
//! atome-mc demo slab [--histories N] [--seed S] [--threads T]
//! atome-mc demo eigenvalue [--histories N] [--seed S] [--threads T]
//! atome-mc demo delta [--histories N] [--seed S] [--threads T]
//! atome-mc demo jezebel [--histories N] [--seed S] [--threads T]
//! atome-mc decks
//! atome-mc --deck <name> --info
//! atome-mc --self-test
//! atome-mc --help
//! ```
//!
//! - `demo slab`: fictitious toy absorber slab vs. analytic `exp(-Sigma_a L)`.
//! - `demo eigenvalue`: one-group infinite-medium power iteration vs. analytic
//!   `k_inf`.
//! - `demo delta`: two-region heterogeneous slab comparing analog surface
//!   tracking against Woodcock delta-tracking.
//! - `demo jezebel`: Tier 1 `PU-MET-FAST-001` bare sphere (`R = 6.3849 cm`) on
//!   fictitious fast-fissile toy data (`[toy-xs offline baseline]`, NOT
//!   external `JEFF-3.3` qualification).
//! - `--self-test`: PRNG known-answer and geometry/tracking smoke checks.
//! - `--deck <name> --info`: deck and Tier 1 ICSBEP benchmark metadata.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI entry point reports to stdout/stderr"
)]

use std::process::ExitCode;

use atome_continuous_mc::data::schema::{
    DOPPLER_MIN_K, ReactionChannel, TemperatureTable,
};
use atome_continuous_mc::data::toy;
use atome_continuous_mc::data::xs::Material;
use atome_continuous_mc::decks::{self, Tier1GeometrySpec};
use atome_continuous_mc::transport::eigenvalue::{
    Eigenvalue, EigenvalueConfig, EigenvalueContext, EigenvalueController, FissionModel,
};
use atome_continuous_mc::transport::history::{
    CpuTransport, RunConfig, TransportContext,
};
use atome_continuous_mc::transport::source::SourceDist;
use atome_continuous_mc::transport::tally::{EstimatorKind, TallyRequest};
use atome_continuous_mc::transport::woodcock::{MultiRegionTotalXs, RegionMap};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::estimator::TallyId;
use atome_mc_kernel::geometry::{Direction, Geometry, Point};
use atome_mc_kernel::woodcock::DeltaTracking;

// - constants section                                                                - //

/// Birth x position: strictly inside the slab (CSG regions are open;
/// the analytic target accounts for the offset exactly).
const BIRTH_X: f64 = 1e-6;

/// Number of active batches in the slab demo run.
const DEMO_BATCHES: u32 = 10;

/// Number of active batches in the two-region Woodcock delta demo.
const DEMO_DELTA_BATCHES: u32 = 5;

/// Default histories per batch for the demo run.
const DEFAULT_HISTORIES: u64 = 10_000;

/// Default master seed for the demo run.
const DEFAULT_SEED: u64 = 0x5EED_1234;

/// Sphere radius for the infinite-medium eigenvalue demo:
/// `Sigma_t * R = 100` mean free paths (leakage bias ~exp(-100)).
const DEMO_SPHERE_RADIUS: f64 = 5_000.0;

/// Maximum batches for the eigenvalue demo convergence search.
const DEMO_MAX_BATCHES: u64 = 100;

// - cli parser section                                                               - //

/// Parsed command line.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Command {
    /// `demo slab` with per-batch history count, master seed, and thread count.
    DemoSlab {
        histories: u64,
        seed: u64,
        threads: usize,
    },
    /// `demo eigenvalue` with per-batch history count, master seed, and threads.
    DemoEigenvalue {
        histories: u64,
        seed: u64,
        threads: usize,
    },
    /// `demo delta` analog vs. Woodcock delta-tracking parity demo.
    DemoDelta {
        histories: u64,
        seed: u64,
        threads: usize,
    },
    /// `demo jezebel` Tier 1 Jezebel sphere geometry on toy fast-fissile data.
    DemoJezebel {
        histories: u64,
        seed: u64,
        threads: usize,
    },
    /// `decks` registry listing.
    Decks,
    /// `--deck <name> --info` metadata display.
    DeckInfo { name: String },
    /// `--self-test` kernel smoke checks.
    SelfTest,
    /// Usage display.
    Help,
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some(first) = args.first() else {
        return Ok(Command::Help);
    };
    match first.as_str() {
        "decks" => Ok(Command::Decks),
        "demo" => parse_demo(&args[1..]),
        "--deck" => parse_deck_info(&args[1..]),
        "--self-test" => Ok(Command::SelfTest),
        "--help" | "-h" | "help" => Ok(Command::Help),
        other => Err(format!("unknown command: {other}")),
    }
}

fn parse_deck_info(args: &[String]) -> Result<Command, String> {
    let Some(name) = args.first() else {
        return Err("--deck needs a name".into());
    };
    let rest = &args[1..];
    if rest.is_empty() {
        return Err("--deck <name> needs --info".into());
    }
    if rest[0] != "--info" {
        return Err(format!("unknown --deck argument: {}", rest[0]));
    }
    if rest.len() > 1 {
        return Err(format!("unexpected argument: {}", rest[1]));
    }
    Ok(Command::DeckInfo { name: name.clone() })
}

fn parse_demo(args: &[String]) -> Result<Command, String> {
    let Some(kind) = args.first() else {
        return Err("demo needs a kind (slab|eigenvalue|delta|jezebel)".into());
    };
    let mut histories = DEFAULT_HISTORIES;
    let mut seed = DEFAULT_SEED;
    let mut threads = 1_usize;
    let mut rest = args.iter().skip(1);
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--histories" => {
                let value = rest
                    .next()
                    .ok_or_else(|| "missing value for --histories".to_string())?;
                histories = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --histories value: {value}"))?;
            }
            "--seed" => {
                let value = rest
                    .next()
                    .ok_or_else(|| "missing value for --seed".to_string())?;
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value: {value}"))?;
            }
            "--threads" => {
                let value = rest
                    .next()
                    .ok_or_else(|| "missing value for --threads".to_string())?;
                threads = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value: {value}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if histories == 0 {
        return Err("--histories must be positive".into());
    }
    if threads == 0 {
        return Err("--threads must be positive".into());
    }
    match kind.as_str() {
        "slab" => Ok(Command::DemoSlab {
            histories,
            seed,
            threads,
        }),
        "eigenvalue" => Ok(Command::DemoEigenvalue {
            histories,
            seed,
            threads,
        }),
        "delta" => Ok(Command::DemoDelta {
            histories,
            seed,
            threads,
        }),
        "jezebel" => Ok(Command::DemoJezebel {
            histories,
            seed,
            threads,
        }),
        other => Err(format!("unknown demo kind: {other}")),
    }
}

// - demo runners section                                                             - //

fn demo_context(histories_per_batch: u64, seed: u64) -> Result<TransportContext, String> {
    let direction =
        Direction::new(1.0, 0.0, 0.0).map_err(|err| format!("direction: {err}"))?;
    let geometry = Geometry::slab_x(toy::TOY_SLAB_THICKNESS)
        .map_err(|err| format!("geometry: {err}"))?;
    let table = toy::absorber_table().map_err(|err| format!("table: {err}"))?;
    Ok(TransportContext {
        geometry,
        materials: vec![toy::slab_material()],
        tables: vec![table],
        source: SourceDist::Beam {
            position: Point::new(BIRTH_X, 0.0, 0.0),
            direction,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: DEMO_BATCHES,
            histories_per_batch,
            seed,
        },
    })
}

fn demo_tally() -> TallyRequest {
    TallyRequest {
        id: TallyId {
            cell: 0,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::TrackLength,
    }
}

fn run_demo_slab(
    histories_per_batch: u64,
    seed: u64,
    threads: usize,
) -> Result<(), String> {
    let ctx = demo_context(histories_per_batch, seed)?;
    let mut transport = CpuTransport::new().with_threads(threads);
    transport
        .register_tally(&demo_tally())
        .map_err(|err| format!("tally registration: {err}"))?;
    let summary = transport
        .run_fixed_source(&ctx)
        .map_err(|err| format!("transport: {err}"))?;

    let sigma_a = toy::TOY_ABSORBER_DENSITY * toy::TOY_ABSORBER_SIGMA_A;
    let expected = (-sigma_a * (toy::TOY_SLAB_THICKNESS - BIRTH_X)).exp();
    let n = count_to_f64(summary.histories);
    let sigma = (expected * (1.0 - expected) / n).sqrt();
    let deviation_sigmas = if sigma > 0.0 {
        (summary.leakage_fraction - expected).abs() / sigma
    } else {
        0.0
    };

    println!("atome-mc demo slab - pure absorber (FICTITIOUS toy data)");
    println!(
        "  histories:           {} ({DEMO_BATCHES} x {histories_per_batch})",
        summary.histories
    );
    println!("  seed:                {seed}");
    println!("  Sigma_a:             {sigma_a} /cm");
    println!("  slab thickness:      {} cm", toy::TOY_SLAB_THICKNESS);
    println!("  leakage estimate:    {:.6}", summary.leakage_fraction);
    println!("  analytic exp(-sL):   {expected:.6}");
    println!("  deviation:           {deviation_sigmas:.2} sigma");
    println!("  absorbed:            {}", summary.absorbed);
    for tally in &summary.tallies {
        println!(
            "  tally c{} MT{} b{} {:?}: mean {:.6} rel_err {:.5}",
            tally.id.cell,
            tally.id.reaction,
            tally.id.energy_bin,
            tally.kind,
            tally.mean,
            tally.rel_err
        );
    }
    Ok(())
}

fn k_history_stats(history: &[f64]) -> (f64, f64) {
    let n = count_to_f64(u64::try_from(history.len()).unwrap_or(u64::MAX));
    let mean = history.iter().sum::<f64>() / n;
    let var = if n > 1.0 {
        history.iter().map(|k| (k - mean) * (k - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let sigma_mean = var.sqrt() / n.sqrt();
    (mean, sigma_mean)
}

fn run_demo_eigenvalue(
    histories_per_batch: u64,
    seed: u64,
    threads: usize,
) -> Result<(), String> {
    let geometry =
        Geometry::sphere(DEMO_SPHERE_RADIUS).map_err(|err| format!("geometry: {err}"))?;
    let table = toy::fissile_table().map_err(|err| format!("table: {err}"))?;
    let ctx = TransportContext {
        geometry,
        materials: vec![toy::fissile_material()],
        tables: vec![table],
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed,
        },
    };
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)
        .map_err(|err| format!("fission model: {err}"))?;
    let config =
        EigenvalueConfig::new(0.02, 3, 4).map_err(|err| format!("config: {err}"))?;
    let eigen_ctx = EigenvalueContext {
        transport: &ctx,
        fission: &fission,
        config,
    };
    let mut controller = EigenvalueController::default().with_threads(threads);
    let k_final = controller
        .drive_to_termination(&eigen_ctx, DEMO_MAX_BATCHES)
        .map_err(|err| format!("eigenvalue: {err}"))?;

    let (mean, sigma_mean) = k_history_stats(&controller.k_history);
    let deviation_sigmas = if sigma_mean > 0.0 {
        (mean - toy::TOY_K_INF).abs() / sigma_mean
    } else {
        0.0
    };
    let entropy_last = controller
        .entropy_history
        .last()
        .copied()
        .unwrap_or(f64::NAN);

    println!(
        "atome-mc demo eigenvalue - one-group infinite medium (FICTITIOUS toy data)"
    );
    println!("  histories per batch: {histories_per_batch}");
    println!("  seed:                {seed}");
    println!("  batches:             {}", controller.batch);
    println!("  k (final batch):     {k_final:.6}");
    println!("  k (batch mean):      {mean:.6} +/- {sigma_mean:.6}");
    println!("  analytic k_inf:      {:.6}", toy::TOY_K_INF);
    println!("  deviation:           {deviation_sigmas:.2} sigma");
    println!("  shannon entropy:     {entropy_last:.6}");
    Ok(())
}

fn toy_region_table(
    sigma_t: f64,
    sigma_s: f64,
    sigma_c: f64,
) -> Result<TemperatureTable, String> {
    TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e5, toy::TOY_SOURCE_ENERGY, 1.0e7],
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
    .map_err(|err| format!("region table: {err}"))
}

fn build_delta_demo_context(
    histories_per_batch: u64,
    seed: u64,
) -> Result<(TransportContext, RegionMap), String> {
    let (geometry, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])
        .map_err(|err| format!("two-region slab: {err}"))?;
    let tables = vec![
        toy_region_table(0.4, 0.3, 0.1)?,
        toy_region_table(0.8, 0.4, 0.4)?,
    ];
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
    let direction =
        Direction::new(1.0, 0.0, 0.0).map_err(|err| format!("direction: {err}"))?;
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
            active_batches: DEMO_DELTA_BATCHES,
            histories_per_batch,
            seed,
        },
    };
    Ok((ctx, regions))
}

fn collision_capture_tally(cell: u32) -> TallyRequest {
    TallyRequest {
        id: TallyId {
            cell,
            reaction: 102,
            energy_bin: 0,
        },
        kind: EstimatorKind::Collision,
    }
}

fn run_demo_delta(
    histories_per_batch: u64,
    seed: u64,
    threads: usize,
) -> Result<(), String> {
    let (ctx, regions) = build_delta_demo_context(histories_per_batch, seed)?;
    let req0 = collision_capture_tally(0);
    let req1 = collision_capture_tally(1);

    let mut analog = CpuTransport::new()
        .with_regions(regions.clone())
        .with_threads(threads);
    analog
        .register_tally(&req0)
        .map_err(|err| format!("tally: {err}"))?;
    analog
        .register_tally(&req1)
        .map_err(|err| format!("tally: {err}"))?;
    let analog_sum = analog
        .run_fixed_source(&ctx)
        .map_err(|err| format!("analog transport: {err}"))?;

    let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
    let majorant = total_xs
        .majorant_over_tables()
        .map_err(|err| format!("majorant: {err}"))?;
    let sigma_maj = majorant
        .at(toy::TOY_SOURCE_ENERGY)
        .map_err(|err| format!("majorant lookup: {err}"))?;
    let mut delta = CpuTransport::new()
        .with_regions(regions.clone())
        .with_threads(threads);
    delta
        .register_tally(&req0)
        .map_err(|err| format!("tally: {err}"))?;
    delta
        .register_tally(&req1)
        .map_err(|err| format!("tally: {err}"))?;
    let delta_sum = delta
        .run_delta_fixed_source(&ctx, &majorant, &total_xs)
        .map_err(|err| format!("delta transport: {err}"))?;

    let n = count_to_f64(analog_sum.histories);
    let p_a = analog_sum.leakage_fraction;
    let p_d = delta_sum.leakage_fraction;
    let sigma_leak = ((p_a * (1.0 - p_a) + p_d * (1.0 - p_d)) / n).sqrt();
    let z_leak = if sigma_leak > 0.0 {
        (p_a - p_d).abs() / sigma_leak
    } else {
        0.0
    };
    let dt = delta.delta_tracker();

    println!(
        "atome-mc demo delta - two-region slab analog vs. Woodcock (FICTITIOUS toy data)"
    );
    println!(
        "  histories:           {} ({DEMO_DELTA_BATCHES} x {histories_per_batch})",
        analog_sum.histories
    );
    println!("  seed:                {seed}");
    println!(
        "  regions:             c0 [0, 30] cm (Sigma_t=0.04/cm), \
         c1 [30, 80] cm (Sigma_t=0.08/cm)"
    );
    println!("  majorant Sigma_maj:  {sigma_maj:.4} /cm");
    println!("  leakage (analog):    {p_a:.6}");
    println!("  leakage (Woodcock):  {p_d:.6} (diff {z_leak:.2} sigma)");
    for (ta, td) in analog_sum.tallies.iter().zip(&delta_sum.tallies) {
        let sa = (ta.mean * ta.rel_err).abs();
        let sd = (td.mean * td.rel_err).abs();
        let comb = sa.hypot(sd);
        let z = if comb > 0.0 {
            (ta.mean - td.mean).abs() / comb
        } else {
            0.0
        };
        println!(
            "  capture c{} MT102:    analog {:.6} vs Woodcock {:.6} (diff {z:.2} sigma)",
            ta.id.cell, ta.mean, td.mean
        );
    }
    println!(
        "  Woodcock events:     real={} virtual={} boundary={} (virtual_fraction={:.4})",
        dt.real_collisions(),
        dt.virtual_collisions(),
        dt.boundary_events(),
        dt.virtual_fraction()
    );
    Ok(())
}

fn run_demo_jezebel(
    histories_per_batch: u64,
    seed: u64,
    threads: usize,
) -> Result<(), String> {
    let model =
        decks::build_tier1_sphere_model("icbep-jezebel", histories_per_batch, seed)?;
    let config =
        EigenvalueConfig::new(0.02, 3, 4).map_err(|err| format!("config: {err}"))?;
    let eigen_ctx = EigenvalueContext {
        transport: &model.transport,
        fission: &model.fission,
        config,
    };
    let mut controller = EigenvalueController::default().with_threads(threads);
    let k_final = controller
        .drive_to_termination(&eigen_ctx, DEMO_MAX_BATCHES)
        .map_err(|err| format!("eigenvalue: {err}"))?;

    let (mean, sigma_mean) = k_history_stats(&controller.k_history);
    let entropy_last = controller
        .entropy_history
        .last()
        .copied()
        .unwrap_or(f64::NAN);
    let radius = match model.spec.geometry {
        Tier1GeometrySpec::BareSphere { radius_cm } => radius_cm,
        _ => 0.0,
    };

    println!(
        "atome-mc demo jezebel - Tier 1 {} bare sphere [toy-xs offline baseline]",
        model.spec.icsbep_id
    );
    println!(
        "  baseline note:       [toy-xs offline baseline] fictitious fast-fissile XS; \
         NOT external JEFF-3.3 qualification"
    );
    println!("  deck:                {}", model.spec.id);
    println!("  sphere radius:       {radius:.4} cm");
    println!("  histories per batch: {histories_per_batch}");
    println!("  seed:                {seed}");
    println!("  batches:             {}", controller.batch);
    println!("  k_eff (final batch): {k_final:.6} [toy-xs offline baseline]");
    println!(
        "  k_eff (batch mean):  {mean:.6} +/- {sigma_mean:.6} [toy-xs offline baseline]"
    );
    println!(
        "  ICSBEP k_eff_exp:    {:.4} +/- {:.4} (JEFF-3.3 qualification target)",
        model.spec.k_eff_exp, model.spec.sigma_exp
    );
    println!("  shannon entropy:     {entropy_last:.6}");
    Ok(())
}

// - diagnostics and self-test section                                                - //

fn print_deck_info(name: &str) -> Result<(), String> {
    let deck = decks::deck(name).ok_or_else(|| format!("unknown deck: {name}"))?;
    println!("deck:        {}", deck.id);
    println!("tier:        {}", deck.tier);
    println!("description: {}", deck.description);
    let tier_name = match deck.tier {
        1 => "ICSBEP fast-spectrum criticality (code-to-experiment anchor)",
        2 => "Superphénix 9-state campaign",
        3 => "14.1 MeV D-T fusion breeding blanket",
        _ => "unclassified",
    };
    println!("scope:       {tier_name}");
    if let Some(spec) = decks::tier1_spec(name) {
        println!("icsbep_id:   {}", spec.icsbep_id);
        match spec.geometry {
            Tier1GeometrySpec::BareSphere { radius_cm } => {
                println!("geometry:    bare sphere R = {radius_cm:.4} cm");
            }
            Tier1GeometrySpec::ReflectedSphere {
                core_radius_cm,
                outer_radius_cm,
            } => {
                println!(
                    "geometry:    reflected sphere R_core = {core_radius_cm:.4} cm, \
                     R_outer = {outer_radius_cm:.4} cm"
                );
            }
            Tier1GeometrySpec::CylinderAssembly {
                radius_cm,
                half_height_cm,
            } => {
                println!(
                    "geometry:    cylinder assembly R = {radius_cm:.2} cm, \
                     H/2 = {half_height_cm:.2} cm"
                );
            }
        }
        println!(
            "k_eff_exp:   {:.4} +/- {:.4} (gate: |dk| <= {:.0} pcm)",
            spec.k_eff_exp, spec.sigma_exp, spec.code_to_code_gate_pcm
        );
        println!("temperature: {:.1} K", spec.temperature_k);
        println!("nuclides:    {}", spec.required_nuclides.join(", "));
    } else if let Some(spec) = decks::tier2_spx_spec(name) {
        println!("model_kind:  {:?}", spec.model_kind);
        println!("rod_state:   {:?}", spec.rod_state);
        println!("voided:      {}", spec.sodium_voided);
        println!(
            "geometry:    IC={:.1} OC={:.1} BL={:.1} RF={:.1} cm, H={:.1} cm",
            spec.geometry.inner_core_radius_cm,
            spec.geometry.outer_core_radius_cm,
            spec.geometry.blanket_radius_cm,
            spec.geometry.reflector_radius_cm,
            spec.geometry.active_height_cm
        );
        println!(
            "temperature: fuel={:.1} K, coolant={:.1} K (gate: |dk| <= {:.0} pcm)",
            spec.fuel_temperature_k,
            spec.coolant_temperature_k,
            spec.code_to_code_gate_pcm
        );
        println!("nuclides:    {}", spec.required_nuclides.join(", "));
    }
    Ok(())
}

fn run_self_test() -> Result<(), String> {
    use atome_mc_kernel::geometry::{Direction, Geometry, Point};
    use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};

    println!("atome-mc self-test — kernel smoke checks");

    // (1) PRNG known-answer: first SplitMix64 word from state 0.
    let mut rng = SplitMix64::from_state(0);
    let word = rng.next_word().map_err(|e| format!("rng: {e}"))?;
    let expected_word: u64 = 0xE220_A839_7B1D_CDAF;
    if word != expected_word {
        return Err(format!(
            "PRNG known-answer mismatch: got {word:#018x}, expected {expected_word:#018x}"
        ));
    }
    println!("  PRNG known-answer (state 0, word 0):  OK ({word:#018x})");

    // (2) PRNG next_f64 stays in [0, 1).
    let mut rng = SplitMix64::from_state(42);
    for _ in 0..1_000 {
        let x = rng.next_f64().map_err(|e| format!("rng: {e}"))?;
        if !(0.0..1.0).contains(&x) {
            return Err(format!("PRNG next_f64 out of [0,1): {x}"));
        }
    }
    println!("  PRNG next_f64 in [0,1) x1000:          OK");

    // (3) Stream allocator: disjoint ranges replay bitwise.
    let allocator = StreamAllocator::new(16, 8).map_err(|e| format!("allocator: {e}"))?;
    let range_a = allocator
        .allocate(0, 0)
        .map_err(|e| format!("allocator: {e}"))?;
    let range_b = allocator
        .allocate(0, 1)
        .map_err(|e| format!("allocator: {e}"))?;
    if range_a.base() == range_b.base() {
        return Err("allocator returned aliased ranges".into());
    }
    let mut stream_a =
        SplitMix64::from_range(7, &range_a).map_err(|e| format!("rng: {e}"))?;
    let mut stream_a2 =
        SplitMix64::from_range(7, &range_a).map_err(|e| format!("rng: {e}"))?;
    for _ in 0..16 {
        let w1 = stream_a.next_word().map_err(|e| format!("rng: {e}"))?;
        let w2 = stream_a2.next_word().map_err(|e| format!("rng: {e}"))?;
        if w1 != w2 {
            return Err("stream replay diverged".into());
        }
    }
    println!("  Stream allocator disjoint + replay:    OK");

    // (4) Geometry: slab contains/locate round-trip.
    let geo = Geometry::slab_x(10.0).map_err(|e| format!("geometry: {e}"))?;
    let inside = Point::new(5.0, 0.0, 0.0);
    let outside = Point::new(11.0, 0.0, 0.0);
    if geo.locate(&inside) != Some(0) {
        return Err("slab locate(inside) != Some(0)".into());
    }
    if geo.locate(&outside).is_some() {
        return Err("slab locate(outside) != None".into());
    }
    println!("  Geometry slab locate round-trip:       OK");

    // (5) Direction normalization.
    let dir = Direction::new(3.0, 0.0, 4.0).map_err(|e| format!("direction: {e}"))?;
    let norm = (dir.u * dir.u + dir.v * dir.v + dir.w * dir.w).sqrt();
    if (norm - 1.0).abs() > 1e-12 {
        return Err(format!("direction not normalized: |d| = {norm}"));
    }
    println!("  Direction normalization:               OK");

    println!("all self-tests passed.");
    Ok(())
}

fn print_usage() {
    println!(
        "atome-mc {} - CPU reference Monte Carlo",
        env!("CARGO_PKG_VERSION")
    );
    println!("usage:");
    println!("  atome-mc demo slab [--histories N] [--seed S] [--threads T]");
    println!("      run the toy absorber slab demo (analytic benchmark)");
    println!("  atome-mc demo eigenvalue [--histories N] [--seed S] [--threads T]");
    println!("      run the one-group infinite-medium eigenvalue demo (analytic k_inf)");
    println!("  atome-mc demo delta [--histories N] [--seed S] [--threads T]");
    println!(
        "      compare analog surface tracking vs. Woodcock delta-tracking \
         (2-region slab)"
    );
    println!("  atome-mc demo jezebel [--histories N] [--seed S] [--threads T]");
    println!("      run Tier 1 Jezebel sphere geometry [toy-xs offline baseline]");
    println!("  atome-mc decks");
    println!("      list the registered benchmark decks");
    println!("  atome-mc --deck <name> --info");
    println!("      show metadata for a registered deck");
    println!("  atome-mc --self-test");
    println!("      run kernel smoke checks (PRNG, geometry, tracking)");
    println!("  atome-mc --help");
    println!("      show this usage");
}

fn print_decks() {
    println!("registered decks: {}", decks::deck_count());
    for deck in decks::all() {
        println!("  {} (tier {}): {}", deck.id, deck.tier, deck.description);
    }
}

// - main section                                                                     - //

fn dispatch(cmd: Command) -> Result<(), String> {
    match cmd {
        Command::Help => {
            print_usage();
            Ok(())
        }
        Command::Decks => {
            print_decks();
            Ok(())
        }
        Command::DeckInfo { name } => print_deck_info(&name),
        Command::SelfTest => run_self_test(),
        Command::DemoSlab {
            histories,
            seed,
            threads,
        } => run_demo_slab(histories, seed, threads),
        Command::DemoEigenvalue {
            histories,
            seed,
            threads,
        } => run_demo_eigenvalue(histories, seed, threads),
        Command::DemoDelta {
            histories,
            seed,
            threads,
        } => run_demo_delta(histories, seed, threads),
        Command::DemoJezebel {
            histories,
            seed,
            threads,
        } => run_demo_jezebel(histories, seed, threads),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(cmd) => match dispatch(cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("error: {err}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn no_args_is_help() -> Result<(), String> {
        assert_eq!(parse_args(&[])?, Command::Help);
        Ok(())
    }

    #[test]
    fn decks_command_parses() -> Result<(), String> {
        assert_eq!(parse_args(&args(&["decks"]))?, Command::Decks);
        Ok(())
    }

    #[test]
    fn demo_defaults() -> Result<(), String> {
        assert_eq!(
            parse_args(&args(&["demo", "slab"]))?,
            Command::DemoSlab {
                histories: DEFAULT_HISTORIES,
                seed: DEFAULT_SEED,
                threads: 1,
            }
        );
        assert_eq!(
            parse_args(&args(&["demo", "delta"]))?,
            Command::DemoDelta {
                histories: DEFAULT_HISTORIES,
                seed: DEFAULT_SEED,
                threads: 1,
            }
        );
        assert_eq!(
            parse_args(&args(&["demo", "jezebel"]))?,
            Command::DemoJezebel {
                histories: DEFAULT_HISTORIES,
                seed: DEFAULT_SEED,
                threads: 1,
            }
        );
        Ok(())
    }

    #[test]
    fn demo_with_flags() -> Result<(), String> {
        assert_eq!(
            parse_args(&args(&[
                "demo",
                "slab",
                "--histories",
                "500",
                "--seed",
                "42",
                "--threads",
                "4",
            ]))?,
            Command::DemoSlab {
                histories: 500,
                seed: 42,
                threads: 4,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "demo",
                "delta",
                "--histories",
                "500",
                "--seed",
                "42",
            ]))?,
            Command::DemoDelta {
                histories: 500,
                seed: 42,
                threads: 1,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "demo",
                "jezebel",
                "--histories",
                "500",
                "--seed",
                "42",
            ]))?,
            Command::DemoJezebel {
                histories: 500,
                seed: 42,
                threads: 1,
            }
        );
        Ok(())
    }

    #[test]
    fn invalid_arguments_error() {
        assert!(parse_args(&args(&["bogus"])).is_err());
        assert!(parse_args(&args(&["demo"])).is_err());
        assert!(parse_args(&args(&["demo", "bogus"])).is_err());
        assert!(parse_args(&args(&["demo", "slab", "--bogus"])).is_err());
        assert!(parse_args(&args(&["demo", "slab", "--histories"])).is_err());
        assert!(parse_args(&args(&["demo", "slab", "--histories", "abc"])).is_err());
        assert!(parse_args(&args(&["demo", "slab", "--histories", "0"])).is_err());
    }

    #[test]
    fn self_test_command_parses() -> Result<(), String> {
        assert_eq!(parse_args(&args(&["--self-test"]))?, Command::SelfTest);
        Ok(())
    }

    #[test]
    fn deck_info_command_parses() -> Result<(), String> {
        assert_eq!(
            parse_args(&args(&["--deck", "icbep-jezebel", "--info"]))?,
            Command::DeckInfo {
                name: "icbep-jezebel".to_string()
            }
        );
        Ok(())
    }

    #[test]
    fn deck_info_requires_name_and_info() {
        assert!(parse_args(&args(&["--deck"])).is_err());
        assert!(parse_args(&args(&["--deck", "icbep-jezebel"])).is_err());
        assert!(parse_args(&args(&["--deck", "icbep-jezebel", "--bogus"])).is_err());
        assert!(
            parse_args(&args(&["--deck", "icbep-jezebel", "--info", "extra"])).is_err()
        );
    }

    #[test]
    fn deck_info_unknown_deck_errors() {
        assert!(print_deck_info("nonexistent-deck").is_err());
    }

    #[test]
    fn deck_info_known_deck_succeeds() -> Result<(), String> {
        for id in [
            "icbep-jezebel",
            "icbep-godiva",
            "icbep-flattop",
            "icbep-zppr",
        ] {
            print_deck_info(id)?;
        }
        Ok(())
    }

    #[test]
    fn self_test_passes() -> Result<(), String> {
        run_self_test()
    }

    #[test]
    fn demo_eigenvalue_parses() -> Result<(), String> {
        assert_eq!(
            parse_args(&args(&["demo", "eigenvalue"]))?,
            Command::DemoEigenvalue {
                histories: DEFAULT_HISTORIES,
                seed: DEFAULT_SEED,
                threads: 1,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "demo",
                "eigenvalue",
                "--histories",
                "500",
                "--seed",
                "42",
                "--threads",
                "2",
            ]))?,
            Command::DemoEigenvalue {
                histories: 500,
                seed: 42,
                threads: 2,
            }
        );
        Ok(())
    }

    #[test]
    fn demo_eigenvalue_runs() -> Result<(), String> {
        run_demo_eigenvalue(DEFAULT_HISTORIES, DEFAULT_SEED, 1)
    }

    #[test]
    fn demo_delta_runs() -> Result<(), String> {
        run_demo_delta(1_000, DEFAULT_SEED, 1)
    }

    #[test]
    fn demo_jezebel_runs() -> Result<(), String> {
        run_demo_jezebel(2_000, DEFAULT_SEED, 1)
    }
}
