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
//! atome-mc run --deck <id> [--bundle PATH] [--backend cpu|gpu] [--histories N]
//!              [--batches B] [--inactive I] [--seed S] [--threads T]
//!              [--order stable|energy] [--physics iso|ce] [--out-csv PATH]
//! atome-mc bench-scaling --deck <id> [--bundle PATH] [--backend cpu|gpu]
//!                        [--counts 10000,100000,1000000] [--batches B]
//!                        [--inactive I] [--seed S] [--order stable|energy|both]
//!                        [--out-csv PATH]
//! atome-mc parity-gpu [--histories N] [--batches B] [--seed S] [--out-csv PATH]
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

use std::io;
use std::process::ExitCode;

use atome_continuous_mc::data::error::McDataError;
use atome_continuous_mc::data::schema::{
    DOPPLER_MIN_K, ReactionChannel, TemperatureTable,
};
use atome_continuous_mc::data::toy;
use atome_continuous_mc::data::xs::Material;
use atome_continuous_mc::decks::{self, DeckError, Tier1GeometrySpec};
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
use thiserror::Error;
use tracing_subscriber::EnvFilter;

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

// - error and logging section                                                        - //

#[derive(Debug, Error)]
enum McCliError {
    #[error("{0}")]
    Usage(String),
    #[error(transparent)]
    Deck(#[from] DeckError),
    #[error(transparent)]
    Data(#[from] McDataError),
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
    #[error("{0}")]
    GateFailed(String),
    #[error("{0}")]
    Runtime(String),
}

impl McCliError {
    fn exit_code(&self) -> ExitCode {
        match self {
            Self::Usage(_) => ExitCode::from(2),
            Self::GateFailed(_) => ExitCode::from(3),
            Self::Deck(_) | Self::Data(_) | Self::Io { .. } | Self::Runtime(_) => {
                ExitCode::from(1)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LogFormat {
    #[default]
    Text,
    Json,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct LogConfig {
    level: Option<String>,
    format: LogFormat,
    no_time: bool,
}

fn normalize_log_level(raw: &str) -> Result<String, McCliError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "trace" | "debug" | "info" | "warn" | "error" | "off" => Ok(lower),
        _ => Err(McCliError::Usage(format!(
            "invalid --log-level '{raw}' (expected trace|debug|info|warn|error|off)"
        ))),
    }
}

fn parse_log_format(raw: &str) -> Result<LogFormat, McCliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(LogFormat::Text),
        "json" => Ok(LogFormat::Json),
        _ => Err(McCliError::Usage(format!(
            "invalid --log-format '{raw}' (expected text|json)"
        ))),
    }
}

fn extract_log_flags(args: &[String]) -> Result<(LogConfig, Vec<String>), McCliError> {
    let mut cfg = LogConfig::default();
    let mut rest = Vec::with_capacity(args.len());
    let mut idx = 0_usize;
    let mut passthrough = false;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if passthrough {
            rest.push(args[idx].clone());
            idx += 1;
            continue;
        }
        if arg == "--" {
            passthrough = true;
            rest.push(args[idx].clone());
            idx += 1;
            continue;
        }
        if arg == "--log-level" {
            let Some(val) = args.get(idx + 1) else {
                return Err(McCliError::Usage("missing value for --log-level".into()));
            };
            cfg.level = Some(normalize_log_level(val)?);
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--log-level=") {
            cfg.level = Some(normalize_log_level(val)?);
            idx += 1;
        } else if arg == "--log-format" {
            let Some(val) = args.get(idx + 1) else {
                return Err(McCliError::Usage("missing value for --log-format".into()));
            };
            cfg.format = parse_log_format(val)?;
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--log-format=") {
            cfg.format = parse_log_format(val)?;
            idx += 1;
        } else if arg == "--quiet" || arg == "-q" {
            cfg.level = Some("error".to_owned());
            idx += 1;
        } else if arg == "--log-no-time" {
            cfg.no_time = true;
            idx += 1;
        } else {
            rest.push(args[idx].clone());
            idx += 1;
        }
    }
    Ok((cfg, rest))
}

fn init_logging(cfg: &LogConfig) -> Result<(), McCliError> {
    let spec = if let Some(level) = &cfg.level {
        level.clone()
    } else if let Ok(v) = std::env::var("ATOME_LOG")
        && !v.trim().is_empty()
    {
        v
    } else if let Ok(v) = std::env::var("RUST_LOG")
        && !v.trim().is_empty()
    {
        v
    } else {
        "warn".to_owned()
    };
    let filter = EnvFilter::try_new(&spec)
        .map_err(|e| McCliError::Usage(format!("invalid log filter '{spec}': {e}")))?;
    match (cfg.format, cfg.no_time) {
        (LogFormat::Text, false) => {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(io::stderr)
                .with_ansi(false)
                .with_target(true)
                .try_init();
        }
        (LogFormat::Text, true) => {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(io::stderr)
                .with_ansi(false)
                .with_target(true)
                .without_time()
                .try_init();
        }
        (LogFormat::Json, false) => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_env_filter(filter)
                .with_writer(io::stderr)
                .with_ansi(false)
                .with_target(true)
                .try_init();
        }
        (LogFormat::Json, true) => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_env_filter(filter)
                .with_writer(io::stderr)
                .with_ansi(false)
                .with_target(true)
                .without_time()
                .try_init();
        }
    }
    Ok(())
}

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
    /// `run` executes a Tier 1/2/3 deck on CPU or persistent GPU.
    Run {
        deck: String,
        bundle: Option<String>,
        backend: String,
        histories: u64,
        batches: u64,
        inactive: u64,
        seed: u64,
        threads: usize,
        order: String,
        physics: String,
        out_csv: Option<String>,
    },
    /// `bench-scaling` sweeps particle counts and dispatch orders.
    BenchScaling {
        deck: String,
        bundle: Option<String>,
        backend: String,
        counts: Vec<u64>,
        batches: u64,
        inactive: u64,
        seed: u64,
        order: String,
        out_csv: Option<String>,
    },
    /// `parity-gpu` verifies live-GPU parity vs `CanonicalCpuReference`.
    ParityGpu {
        histories: u64,
        batches: u32,
        seed: u64,
        out_csv: Option<String>,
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

fn parse_args(args: &[String]) -> Result<Command, McCliError> {
    let Some(first) = args.first() else {
        return Ok(Command::Help);
    };
    match first.as_str() {
        "decks" => Ok(Command::Decks),
        "demo" => parse_demo(&args[1..]),
        "run" => parse_run(&args[1..]),
        "bench-scaling" => parse_bench_scaling(&args[1..]),
        "parity-gpu" => parse_parity_gpu(&args[1..]),
        "--deck" => parse_deck_info(&args[1..]),
        "--self-test" => Ok(Command::SelfTest),
        "--help" | "-h" | "help" => Ok(Command::Help),
        other => Err(McCliError::Usage(format!("unknown command: {other}"))),
    }
}

fn parse_deck_info(args: &[String]) -> Result<Command, McCliError> {
    let Some(name) = args.first() else {
        return Err(McCliError::Usage("--deck needs a name".into()));
    };
    let rest = &args[1..];
    if rest.is_empty() {
        return Err(McCliError::Usage("--deck <name> needs --info".into()));
    }
    if rest[0] != "--info" {
        return Err(McCliError::Usage(format!(
            "unknown --deck argument: {}",
            rest[0]
        )));
    }
    if rest.len() > 1 {
        return Err(McCliError::Usage(format!(
            "unexpected argument: {}",
            rest[1]
        )));
    }
    Ok(Command::DeckInfo { name: name.clone() })
}

fn parse_demo(args: &[String]) -> Result<Command, McCliError> {
    let Some(kind) = args.first() else {
        return Err(McCliError::Usage(
            "demo needs a kind (slab|eigenvalue|delta|jezebel)".into(),
        ));
    };
    let mut histories = DEFAULT_HISTORIES;
    let mut seed = DEFAULT_SEED;
    let mut threads = 1_usize;
    let mut rest = args.iter().skip(1);
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--histories" => {
                let value = rest.next().ok_or_else(|| {
                    McCliError::Usage("missing value for --histories".to_owned())
                })?;
                histories = value.parse::<u64>().map_err(|_| {
                    McCliError::Usage(format!("invalid --histories value: {value}"))
                })?;
            }
            "--seed" => {
                let value = rest.next().ok_or_else(|| {
                    McCliError::Usage("missing value for --seed".to_owned())
                })?;
                seed = value.parse::<u64>().map_err(|_| {
                    McCliError::Usage(format!("invalid --seed value: {value}"))
                })?;
            }
            "--threads" => {
                let value = rest.next().ok_or_else(|| {
                    McCliError::Usage("missing value for --threads".to_owned())
                })?;
                threads = value.parse::<usize>().map_err(|_| {
                    McCliError::Usage(format!("invalid --threads value: {value}"))
                })?;
            }
            other => return Err(McCliError::Usage(format!("unknown argument: {other}"))),
        }
    }
    if histories == 0 {
        return Err(McCliError::Usage("--histories must be positive".into()));
    }
    if threads == 0 {
        return Err(McCliError::Usage("--threads must be positive".into()));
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
        other => Err(McCliError::Usage(format!("unknown demo kind: {other}"))),
    }
}

fn next_val<'a>(
    iter: &mut std::slice::Iter<'a, String>,
    flag: &str,
) -> Result<&'a str, McCliError> {
    iter.next()
        .map(String::as_str)
        .ok_or_else(|| McCliError::Usage(format!("missing value for {flag}")))
}

fn parse_backend(s: &str) -> Result<String, McCliError> {
    match s {
        "cpu" | "gpu" => Ok(s.to_owned()),
        _ => Err(McCliError::Usage(format!(
            "invalid --backend '{s}' (expected cpu|gpu)"
        ))),
    }
}

fn parse_order(s: &str, allow_both: bool) -> Result<String, McCliError> {
    match s {
        "stable" | "energy" | "auto" => Ok(s.to_owned()),
        "both" | "all" if allow_both => Ok(s.to_owned()),
        _ => Err(McCliError::Usage(format!("invalid --order '{s}'"))),
    }
}

fn parse_physics(s: &str) -> Result<String, McCliError> {
    match s {
        "iso" | "ce" => Ok(s.to_owned()),
        _ => Err(McCliError::Usage(format!(
            "invalid --physics '{s}' (expected iso|ce)"
        ))),
    }
}

fn parse_run(args: &[String]) -> Result<Command, McCliError> {
    let mut deck = String::new();
    let mut bundle: Option<String> = None;
    let mut backend = "cpu".to_owned();
    let mut histories = DEFAULT_HISTORIES;
    let mut batches = 12_u64;
    let mut inactive = 2_u64;
    let mut seed = 42_u64;
    let mut threads = 1_usize;
    let mut order = "energy".to_owned();
    let mut physics = "ce".to_owned();
    let mut out_csv: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--deck" => next_val(&mut it, "--deck")?.clone_into(&mut deck),
            "--bundle" => bundle = Some(next_val(&mut it, "--bundle")?.to_owned()),
            "--backend" => backend = parse_backend(next_val(&mut it, "--backend")?)?,
            "--histories" => {
                let v = next_val(&mut it, "--histories")?;
                histories = v.parse::<u64>().map_err(|_| {
                    McCliError::Usage(format!("invalid --histories: {v}"))
                })?;
            }
            "--batches" => {
                let v = next_val(&mut it, "--batches")?;
                batches = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --batches: {v}")))?;
            }
            "--inactive" => {
                let v = next_val(&mut it, "--inactive")?;
                inactive = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --inactive: {v}")))?;
            }
            "--seed" => {
                let v = next_val(&mut it, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --seed: {v}")))?;
            }
            "--threads" => {
                let v = next_val(&mut it, "--threads")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| McCliError::Usage(format!("invalid --threads: {v}")))?;
            }
            "--order" => order = parse_order(next_val(&mut it, "--order")?, false)?,
            "--physics" => physics = parse_physics(next_val(&mut it, "--physics")?)?,
            "--out-csv" => out_csv = Some(next_val(&mut it, "--out-csv")?.to_owned()),
            other => {
                return Err(McCliError::Usage(format!("unknown run argument: {other}")));
            }
        }
    }
    if deck.is_empty() {
        return Err(McCliError::Usage("run requires --deck <id>".into()));
    }
    if histories == 0 || batches == 0 || threads == 0 || inactive >= batches {
        return Err(McCliError::Usage(
            "run requires histories>0, batches>0, threads>0, inactive<batches".into(),
        ));
    }
    Ok(Command::Run {
        deck,
        bundle,
        backend,
        histories,
        batches,
        inactive,
        seed,
        threads,
        order,
        physics,
        out_csv,
    })
}

fn parse_bench_scaling(args: &[String]) -> Result<Command, McCliError> {
    let mut deck = "spx-cmp-het".to_owned();
    let mut bundle: Option<String> = None;
    let mut backend = "gpu".to_owned();
    let mut counts = vec![10_000_u64, 100_000, 1_000_000];
    let mut batches = 8_u64;
    let mut inactive = 2_u64;
    let mut seed = 42_u64;
    let mut order = "both".to_owned();
    let mut out_csv: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--deck" => next_val(&mut it, "--deck")?.clone_into(&mut deck),
            "--bundle" => bundle = Some(next_val(&mut it, "--bundle")?.to_owned()),
            "--backend" => backend = parse_backend(next_val(&mut it, "--backend")?)?,
            "--counts" => {
                let raw = next_val(&mut it, "--counts")?;
                counts = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<u64>()
                            .map_err(|_| McCliError::Usage(format!("invalid count: {s}")))
                    })
                    .collect::<Result<Vec<u64>, McCliError>>()?;
            }
            "--batches" => {
                let v = next_val(&mut it, "--batches")?;
                batches = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --batches: {v}")))?;
            }
            "--inactive" => {
                let v = next_val(&mut it, "--inactive")?;
                inactive = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --inactive: {v}")))?;
            }
            "--seed" => {
                let v = next_val(&mut it, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --seed: {v}")))?;
            }
            "--order" => order = parse_order(next_val(&mut it, "--order")?, true)?,
            "--out-csv" => out_csv = Some(next_val(&mut it, "--out-csv")?.to_owned()),
            other => {
                return Err(McCliError::Usage(format!(
                    "unknown bench-scaling argument: {other}"
                )));
            }
        }
    }
    if counts.is_empty() || counts.contains(&0) || batches == 0 || inactive >= batches {
        return Err(McCliError::Usage(
            "bench-scaling requires non-empty positive counts and inactive<batches"
                .into(),
        ));
    }
    Ok(Command::BenchScaling {
        deck,
        bundle,
        backend,
        counts,
        batches,
        inactive,
        seed,
        order,
        out_csv,
    })
}

fn parse_parity_gpu(args: &[String]) -> Result<Command, McCliError> {
    let mut histories = 1_024_u64;
    let mut batches = 4_u32;
    let mut seed = 42_u64;
    let mut out_csv: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--histories" => {
                let v = next_val(&mut it, "--histories")?;
                histories = v.parse::<u64>().map_err(|_| {
                    McCliError::Usage(format!("invalid --histories: {v}"))
                })?;
            }
            "--batches" => {
                let v = next_val(&mut it, "--batches")?;
                batches = v
                    .parse::<u32>()
                    .map_err(|_| McCliError::Usage(format!("invalid --batches: {v}")))?;
            }
            "--seed" => {
                let v = next_val(&mut it, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| McCliError::Usage(format!("invalid --seed: {v}")))?;
            }
            "--out-csv" => out_csv = Some(next_val(&mut it, "--out-csv")?.to_owned()),
            other => {
                return Err(McCliError::Usage(format!(
                    "unknown parity-gpu argument: {other}"
                )));
            }
        }
    }
    if histories == 0 || batches == 0 {
        return Err(McCliError::Usage(
            "parity-gpu requires histories>0 and batches>0".into(),
        ));
    }
    Ok(Command::ParityGpu {
        histories,
        batches,
        seed,
        out_csv,
    })
}

// - demo runners section                                                             - //

fn demo_context(
    histories_per_batch: u64,
    seed: u64,
) -> Result<TransportContext, McCliError> {
    let direction = Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McCliError::Runtime(format!("direction: {err}")))?;
    let geometry = Geometry::slab_x(toy::TOY_SLAB_THICKNESS)
        .map_err(|err| McCliError::Runtime(format!("geometry: {err}")))?;
    let table = toy::absorber_table()?;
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
) -> Result<(), McCliError> {
    let ctx = demo_context(histories_per_batch, seed)?;
    let mut transport = CpuTransport::new().with_threads(threads);
    transport
        .register_tally(&demo_tally())
        .map_err(|err| McCliError::Runtime(format!("tally registration: {err}")))?;
    let summary = transport
        .run_fixed_source(&ctx)
        .map_err(|err| McCliError::Runtime(format!("transport: {err}")))?;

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
) -> Result<(), McCliError> {
    let geometry = Geometry::sphere(DEMO_SPHERE_RADIUS)
        .map_err(|err| McCliError::Runtime(format!("geometry: {err}")))?;
    let table = toy::fissile_table()?;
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
        .map_err(|err| McCliError::Runtime(format!("fission model: {err}")))?;
    let config = EigenvalueConfig::new(0.02, 3, 4)
        .map_err(|err| McCliError::Runtime(format!("config: {err}")))?;
    let eigen_ctx = EigenvalueContext {
        transport: &ctx,
        fission: &fission,
        config,
    };
    let mut controller = EigenvalueController::default().with_threads(threads);
    let k_final = controller
        .drive_to_termination(&eigen_ctx, DEMO_MAX_BATCHES)
        .map_err(|err| McCliError::Runtime(format!("eigenvalue: {err}")))?;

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
) -> Result<TemperatureTable, McCliError> {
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
    .map_err(McCliError::Data)
}

fn build_delta_demo_context(
    histories_per_batch: u64,
    seed: u64,
) -> Result<(TransportContext, RegionMap), McCliError> {
    let (geometry, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])
        .map_err(|err| McCliError::Runtime(format!("two-region slab: {err}")))?;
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
    let direction = Direction::new(1.0, 0.0, 0.0)
        .map_err(|err| McCliError::Runtime(format!("direction: {err}")))?;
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
) -> Result<(), McCliError> {
    let (ctx, regions) = build_delta_demo_context(histories_per_batch, seed)?;
    let req0 = collision_capture_tally(0);
    let req1 = collision_capture_tally(1);

    let mut analog = CpuTransport::new()
        .with_regions(regions.clone())
        .with_threads(threads);
    analog
        .register_tally(&req0)
        .map_err(|err| McCliError::Runtime(format!("tally: {err}")))?;
    analog
        .register_tally(&req1)
        .map_err(|err| McCliError::Runtime(format!("tally: {err}")))?;
    let analog_sum = analog
        .run_fixed_source(&ctx)
        .map_err(|err| McCliError::Runtime(format!("analog transport: {err}")))?;

    let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
    let majorant = total_xs
        .majorant_over_tables()
        .map_err(|err| McCliError::Runtime(format!("majorant: {err}")))?;
    let sigma_maj = majorant
        .at(toy::TOY_SOURCE_ENERGY)
        .map_err(|err| McCliError::Runtime(format!("majorant lookup: {err}")))?;
    let mut delta = CpuTransport::new()
        .with_regions(regions.clone())
        .with_threads(threads);
    delta
        .register_tally(&req0)
        .map_err(|err| McCliError::Runtime(format!("tally: {err}")))?;
    delta
        .register_tally(&req1)
        .map_err(|err| McCliError::Runtime(format!("tally: {err}")))?;
    let delta_sum = delta
        .run_delta_fixed_source(&ctx, &majorant, &total_xs)
        .map_err(|err| McCliError::Runtime(format!("delta transport: {err}")))?;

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
) -> Result<(), McCliError> {
    let model =
        decks::build_tier1_sphere_model("icbep-jezebel", histories_per_batch, seed)?;
    let config = EigenvalueConfig::new(0.02, 3, 4)
        .map_err(|err| McCliError::Runtime(format!("config: {err}")))?;
    let eigen_ctx = EigenvalueContext {
        transport: &model.transport,
        fission: &model.fission,
        config,
    };
    let mut controller = EigenvalueController::default().with_threads(threads);
    let k_final = controller
        .drive_to_termination(&eigen_ctx, DEMO_MAX_BATCHES)
        .map_err(|err| McCliError::Runtime(format!("eigenvalue: {err}")))?;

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

fn print_deck_info(name: &str) -> Result<(), McCliError> {
    let deck = decks::deck(name)
        .ok_or_else(|| McCliError::Deck(DeckError::UnknownDeck(name.to_owned())))?;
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
    } else if let Some(spec) = decks::tier3_fusion_spec(name) {
        println!(
            "radii_cm:    [{:.1}, {:.1}, {:.1}, {:.1}]",
            spec.radii_cm[0], spec.radii_cm[1], spec.radii_cm[2], spec.radii_cm[3]
        );
        println!("source_e_ev: {:.3e}", spec.source_energy_ev);
        println!(
            "tbr_gate:    |dTBR| <= {:.3} (heating <= {:.1}%)",
            spec.tbr_gate, spec.heating_gate_pct
        );
        println!("nuclides:    {}", spec.required_nuclides.join(", "));
    }
    Ok(())
}

fn run_self_test() -> Result<(), McCliError> {
    use atome_mc_kernel::geometry::{Direction, Geometry, Point};
    use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};

    println!("atome-mc self-test — kernel smoke checks");

    // (1) PRNG known-answer: first SplitMix64 word from state 0.
    let mut rng = SplitMix64::from_state(0);
    let word = rng
        .next_word()
        .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
    let expected_word: u64 = 0xE220_A839_7B1D_CDAF;
    if word != expected_word {
        return Err(McCliError::GateFailed(format!(
            "PRNG known-answer mismatch: got {word:#018x}, expected {expected_word:#018x}"
        )));
    }
    println!("  PRNG known-answer (state 0, word 0):  OK ({word:#018x})");

    // (2) PRNG next_f64 stays in [0, 1).
    let mut rng = SplitMix64::from_state(42);
    for _ in 0..1_000 {
        let x = rng
            .next_f64()
            .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
        if !(0.0..1.0).contains(&x) {
            return Err(McCliError::GateFailed(format!(
                "PRNG next_f64 out of [0,1): {x}"
            )));
        }
    }
    println!("  PRNG next_f64 in [0,1) x1000:          OK");

    // (3) Stream allocator: disjoint ranges replay bitwise.
    let allocator = StreamAllocator::new(16, 8)
        .map_err(|e| McCliError::Runtime(format!("allocator: {e}")))?;
    let range_a = allocator
        .allocate(0, 0)
        .map_err(|e| McCliError::Runtime(format!("allocator: {e}")))?;
    let range_b = allocator
        .allocate(0, 1)
        .map_err(|e| McCliError::Runtime(format!("allocator: {e}")))?;
    if range_a.base() == range_b.base() {
        return Err(McCliError::GateFailed(
            "allocator returned aliased ranges".into(),
        ));
    }
    let mut stream_a = SplitMix64::from_range(7, &range_a)
        .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
    let mut stream_a2 = SplitMix64::from_range(7, &range_a)
        .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
    for _ in 0..16 {
        let w1 = stream_a
            .next_word()
            .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
        let w2 = stream_a2
            .next_word()
            .map_err(|e| McCliError::Runtime(format!("rng: {e}")))?;
        if w1 != w2 {
            return Err(McCliError::GateFailed("stream replay diverged".into()));
        }
    }
    println!("  Stream allocator disjoint + replay:    OK");

    // (4) Geometry: slab contains/locate round-trip.
    let geo = Geometry::slab_x(10.0)
        .map_err(|e| McCliError::Runtime(format!("geometry: {e}")))?;
    let inside = Point::new(5.0, 0.0, 0.0);
    let outside = Point::new(11.0, 0.0, 0.0);
    if geo.locate(&inside) != Some(0) {
        return Err(McCliError::GateFailed(
            "slab locate(inside) != Some(0)".into(),
        ));
    }
    if geo.locate(&outside).is_some() {
        return Err(McCliError::GateFailed(
            "slab locate(outside) != None".into(),
        ));
    }
    println!("  Geometry slab locate round-trip:       OK");

    // (5) Direction normalization.
    let dir = Direction::new(3.0, 0.0, 4.0)
        .map_err(|e| McCliError::Runtime(format!("direction: {e}")))?;
    let norm = (dir.u * dir.u + dir.v * dir.v + dir.w * dir.w).sqrt();
    if (norm - 1.0).abs() > 1e-12 {
        return Err(McCliError::GateFailed(format!(
            "direction not normalized: |d| = {norm}"
        )));
    }
    println!("  Direction normalization:               OK");

    println!("all self-tests passed.");
    Ok(())
}

// - tier 1/2/3 deck runners and gpu parity section                                   - //

fn append_csv_line(path: &str, header: &str, line: &str) -> Result<(), McCliError> {
    use std::io::Write as _;
    let p = std::path::Path::new(path);
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| McCliError::Io {
            context: format!("mkdir csv {}", parent.display()),
            source,
        })?;
    }
    let write_hdr = !p.exists();
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .map_err(|source| McCliError::Io {
            context: format!("open {path}"),
            source,
        })?;
    if write_hdr {
        writeln!(f, "{header}").map_err(|source| McCliError::Io {
            context: format!("write hdr {path}"),
            source,
        })?;
    }
    writeln!(f, "{line}").map_err(|source| McCliError::Io {
        context: format!("write csv {path}"),
        source,
    })
}

struct LoadedDeck {
    ctx: TransportContext,
    regions: Option<RegionMap>,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "consumed by GPU backend under --features cuda")
    )]
    woodcock: Option<decks::SpxWoodcockPinZone>,
    fission: Option<FissionModel>,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "consumed by GPU backend under --features cuda")
    )]
    ce_mats: Option<Vec<atome_continuous_mc::transport::history::CeMaterialData>>,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "consumed by GPU backend under --features cuda")
    )]
    blanket_cell: Option<u32>,
    is_toy_xs: bool,
}

fn load_deck(
    deck_id: &str,
    bundle_path: Option<&str>,
    histories: u64,
    seed: u64,
) -> Result<LoadedDeck, McCliError> {
    let loaded_bundle = if let Some(bp) = bundle_path {
        use atome_continuous_mc::data::bundle::{BundleReader, Hdf5BundleReader};
        let b = Hdf5BundleReader.open(std::path::Path::new(bp))?;
        Some(b)
    } else {
        None
    };
    let ce_mats = loaded_bundle
        .as_ref()
        .map(|b| decks::ce_materials_for_deck(b, deck_id))
        .transpose()?;
    if decks::tier1_spec(deck_id).is_some() {
        let m = match &loaded_bundle {
            Some(b) => decks::build_tier1_from_bundle(b, deck_id, histories, seed)?,
            None => decks::build_tier1_sphere_model(deck_id, histories, seed)?,
        };
        return Ok(LoadedDeck {
            ctx: m.transport,
            regions: m.regions,
            woodcock: None,
            fission: Some(m.fission),
            ce_mats,
            blanket_cell: None,
            is_toy_xs: m.is_toy_xs,
        });
    }
    if decks::tier2_spx_spec(deck_id).is_some() {
        let m = match &loaded_bundle {
            Some(b) => decks::build_tier2_spx_from_bundle(b, deck_id, histories, seed)?,
            None => decks::build_tier2_spx_model(deck_id, histories, seed)?,
        };
        return Ok(LoadedDeck {
            ctx: m.transport,
            regions: Some(m.macro_regions),
            woodcock: m.woodcock_pin_zone,
            fission: Some(m.fission),
            ce_mats,
            blanket_cell: None,
            is_toy_xs: m.is_toy_xs,
        });
    }
    if decks::tier3_fusion_spec(deck_id).is_some() {
        let m = match &loaded_bundle {
            Some(b) => {
                decks::build_tier3_fusion_from_bundle(b, deck_id, histories, seed)?
            }
            None => decks::build_tier3_fusion_model(deck_id, histories, seed)?,
        };
        return Ok(LoadedDeck {
            ctx: m.transport,
            regions: Some(m.regions),
            woodcock: None,
            fission: None,
            ce_mats,
            blanket_cell: Some(m.blanket_cell),
            is_toy_xs: m.is_toy_xs,
        });
    }
    Err(McCliError::Deck(DeckError::UnknownDeck(deck_id.to_owned())))
}

struct DeckRunMetrics {
    k_mean: f64,
    se_pcm: f64,
    active_histories: u64,
    wall_s: f64,
    rate_p_s: f64,
    total_rounds: u64,
    is_toy_xs: bool,
}

#[allow(clippy::too_many_arguments, reason = "flat CLI runner parameters")]
fn execute_deck_once(
    deck: &str,
    bundle: Option<&str>,
    backend: &str,
    histories: u64,
    batches: u64,
    inactive: u64,
    seed: u64,
    threads: usize,
    order: &str,
    physics: &str,
) -> Result<DeckRunMetrics, McCliError> {
    let mut loaded = load_deck(deck, bundle, histories, seed)?;
    loaded.ctx.config.inactive_batches = u32::try_from(inactive).unwrap_or(0);
    loaded.ctx.config.active_batches =
        u32::try_from(batches.saturating_sub(inactive)).unwrap_or(1);

    if backend == "gpu" {
        return execute_deck_gpu(&loaded, batches, inactive, order, physics);
    }

    let t0 = std::time::Instant::now();
    if let Some(fission) = &loaded.fission {
        let cfg = EigenvalueConfig::new(0.05, 1, 2)
            .map_err(|e| McCliError::Runtime(format!("eig: {e}")))?;
        let mut ctrl = EigenvalueController::default().with_threads(threads);
        let ect = EigenvalueContext {
            transport: &loaded.ctx,
            fission,
            config: cfg,
        };
        let _ = ctrl
            .drive_to_termination(&ect, batches)
            .map_err(|e| McCliError::Runtime(format!("cpu eig: {e}")))?;
        let wall_s = t0.elapsed().as_secs_f64().max(1.0e-9);
        let skip = usize::try_from(inactive)
            .unwrap_or(0)
            .min(ctrl.k_history.len());
        let active = &ctrl.k_history[skip..];
        let (k_mean, se) = k_history_stats(active);
        let active_h = u64::try_from(active.len())
            .unwrap_or(0)
            .saturating_mul(histories);
        return Ok(DeckRunMetrics {
            k_mean,
            se_pcm: se * 1.0e5,
            active_histories: active_h,
            wall_s,
            rate_p_s: count_to_f64(active_h) / wall_s,
            total_rounds: batches,
            is_toy_xs: loaded.is_toy_xs,
        });
    }
    let mut cpu = CpuTransport::new().with_threads(threads);
    if let Some(r) = loaded.regions.clone() {
        cpu = cpu.with_regions(r);
    }
    let sum = cpu
        .run_fixed_source(&loaded.ctx)
        .map_err(|e| McCliError::Runtime(format!("cpu fixed: {e}")))?;
    let wall_s = t0.elapsed().as_secs_f64().max(1.0e-9);
    Ok(DeckRunMetrics {
        k_mean: sum.leakage_fraction,
        se_pcm: 0.0,
        active_histories: sum.histories,
        wall_s,
        rate_p_s: count_to_f64(sum.histories) / wall_s,
        total_rounds: batches,
        is_toy_xs: loaded.is_toy_xs,
    })
}

#[cfg(feature = "cuda")]
fn execute_deck_gpu(
    loaded: &LoadedDeck,
    batches: u64,
    inactive: u64,
    order: &str,
    physics: &str,
) -> Result<DeckRunMetrics, McCliError> {
    use atome_continuous_mc::gpu::device::GpuTransportEngine;
    use atome_continuous_mc::gpu::queues::{DispatchOrder, EventRunOptions};
    use atome_continuous_mc::transport::fusion::{
        MT_LI6_TRITIUM, MT_LI7_TRITIUM, MT_NUCLEAR_HEATING,
    };
    use atome_continuous_mc::transport::history::PhysicsMode;
    use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

    let rt = CudaRuntime::try_init(0)
        .map_err(|e| McCliError::Runtime(format!("cuda init: {e}")))?;
    let cache = PtxDiskCache::from_env_or_temp("atome_cont_mc_cli");
    let max_h = usize::try_from(loaded.ctx.config.histories_per_batch)
        .map_err(|_| McCliError::Usage("histories overflow usize".to_owned()))?;
    let dispatch = match order {
        "energy" => DispatchOrder::ByEnergy,
        "auto" => DispatchOrder::Auto,
        _ => DispatchOrder::Stable,
    };
    let opts = EventRunOptions {
        dispatch,
        cta_schedule: None,
    };
    let pmode = if physics == "ce" {
        PhysicsMode::ContinuousEnergy
    } else {
        PhysicsMode::IsoMvp
    };
    let mut engine = GpuTransportEngine::new(rt, &cache, max_h, 3)
        .map_err(|e| McCliError::Runtime(format!("gpu engine: {e}")))?;
    if let Some(fission) = &loaded.fission {
        let cfg = EigenvalueConfig::new(0.05, 1, 2)
            .map_err(|e| McCliError::Runtime(format!("eig: {e}")))?;
        let r = engine
            .run_eigenvalue(
                &loaded.ctx,
                loaded.regions.as_ref(),
                loaded.woodcock.as_ref(),
                loaded.ce_mats.as_deref(),
                fission,
                cfg,
                batches,
                inactive,
                &opts,
                pmode,
            )
            .map_err(|e| McCliError::Runtime(format!("gpu eig: {e}")))?;
        return Ok(DeckRunMetrics {
            k_mean: r.k_mean,
            se_pcm: r.se_pcm,
            active_histories: r.active_histories,
            wall_s: r.wall_s,
            rate_p_s: r.active_particles_per_s,
            total_rounds: r.total_rounds,
            is_toy_xs: loaded.is_toy_xs,
        });
    }
    let cell = loaded.blanket_cell.unwrap_or(0);
    let tallies = [
        TallyRequest {
            id: TallyId {
                cell,
                reaction: MT_LI6_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell,
                reaction: MT_LI7_TRITIUM,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell,
                reaction: MT_NUCLEAR_HEATING,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
    ];
    let r = engine
        .run_fixed_source(
            &loaded.ctx,
            loaded.regions.as_ref(),
            None,
            &tallies,
            loaded.ce_mats.as_deref(),
            &opts,
            pmode,
        )
        .map_err(|e| McCliError::Runtime(format!("gpu fixed: {e}")))?;
    Ok(DeckRunMetrics {
        k_mean: r.summary.leakage_fraction,
        se_pcm: 0.0,
        active_histories: r.summary.histories,
        wall_s: r.wall_s,
        rate_p_s: r.active_particles_per_s,
        total_rounds: r.total_rounds,
        is_toy_xs: loaded.is_toy_xs,
    })
}

#[cfg(not(feature = "cuda"))]
fn execute_deck_gpu(
    _loaded: &LoadedDeck,
    _batches: u64,
    _inactive: u64,
    _order: &str,
    _physics: &str,
) -> Result<DeckRunMetrics, McCliError> {
    Err(McCliError::Usage(
        "GPU backend requires building with --features cuda".into(),
    ))
}

#[allow(clippy::too_many_arguments, reason = "flat CLI runner parameters")]
fn run_deck_cmd(
    deck: &str,
    bundle: Option<&str>,
    backend: &str,
    histories: u64,
    batches: u64,
    inactive: u64,
    seed: u64,
    threads: usize,
    order: &str,
    physics: &str,
    out_csv: Option<&str>,
) -> Result<(), McCliError> {
    let m = execute_deck_once(
        deck, bundle, backend, histories, batches, inactive, seed, threads, order,
        physics,
    )?;
    println!(
        "run deck={deck} backend={backend} order={order} physics={physics} \
         toy={} k_or_leak={:.6} se_pcm={:.2} active_h={} wall_s={:.4} \
         rate_p_s={:.1} rounds={}",
        m.is_toy_xs,
        m.k_mean,
        m.se_pcm,
        m.active_histories,
        m.wall_s,
        m.rate_p_s,
        m.total_rounds
    );
    if let Some(csv) = out_csv {
        let hdr = "deck,backend,order,physics,is_toy_xs,histories_per_batch,\
                   active_histories,k_mean,se_pcm,wall_s,active_p_per_s,total_rounds";
        let row = format!(
            "{deck},{backend},{order},{physics},{},{histories},{},{:.6},{:.2},\
             {:.6},{:.1},{}",
            m.is_toy_xs,
            m.active_histories,
            m.k_mean,
            m.se_pcm,
            m.wall_s,
            m.rate_p_s,
            m.total_rounds
        );
        append_csv_line(csv, hdr, &row)?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "flat CLI scaling sweep parameters"
)]
fn run_bench_scaling_cmd(
    deck: &str,
    bundle: Option<&str>,
    backend: &str,
    counts: &[u64],
    batches: u64,
    inactive: u64,
    seed: u64,
    order: &str,
    out_csv: Option<&str>,
) -> Result<(), McCliError> {
    let orders: &[&str] = match order {
        "both" => &["stable", "energy"],
        "all" => &["stable", "energy", "auto"],
        _ => &[order],
    };
    let hdr = "deck,backend,order,histories_per_batch,active_histories,k_mean,\
               se_pcm,wall_s,active_p_per_s,total_rounds,vram_est_mib";
    for &n in counts {
        let vram_est = count_to_f64(n) * 192.0 / (1024.0 * 1024.0);
        for &ord in orders {
            let m = execute_deck_once(
                deck, bundle, backend, n, batches, inactive, seed, 1, ord, "ce",
            )?;
            println!(
                "scaling deck={deck} backend={backend} order={ord} n={n} \
                 rate={:.1} p/s wall={:.4}s rounds={} est_vram={:.1} MiB",
                m.rate_p_s, m.wall_s, m.total_rounds, vram_est
            );
            if let Some(csv) = out_csv {
                let row = format!(
                    "{deck},{backend},{ord},{n},{},{:.6},{:.2},{:.6},{:.1},{},{:.2}",
                    m.active_histories,
                    m.k_mean,
                    m.se_pcm,
                    m.wall_s,
                    m.rate_p_s,
                    m.total_rounds,
                    vram_est
                );
                append_csv_line(csv, hdr, &row)?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_parity_gpu_cmd(
    histories: u64,
    batches: u32,
    seed: u64,
    out_csv: Option<&str>,
) -> Result<(), McCliError> {
    use atome_continuous_mc::gpu::device::GpuTransportEngine;
    use atome_continuous_mc::gpu::queues::{DispatchOrder, EventRunOptions};
    use atome_continuous_mc::transport::history::PhysicsMode;
    use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

    let ulp = |a: f64, b: f64| -> u64 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        let ord = |x: f64| -> u64 {
            let bits = x.to_bits();
            if (bits >> 63) != 0 {
                !bits
            } else {
                bits ^ (1_u64 << 63)
            }
        };
        ord(a).abs_diff(ord(b))
    };
    let table = toy::absorber_table()?;
    let ctx = TransportContext {
        geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)
            .map_err(|e| McCliError::Runtime(format!("geo: {e}")))?,
        materials: vec![toy::slab_material()],
        tables: vec![table],
        source: SourceDist::Beam {
            position: Point::new(BIRTH_X, 0.0, 0.0),
            direction: Direction::new(1.0, 0.0, 0.0)
                .map_err(|e| McCliError::Runtime(format!("dir: {e}")))?,
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: batches,
            histories_per_batch: histories,
            seed,
        },
    };
    let tallies = [
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        },
        TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::Collision,
        },
    ];
    let (cpu_s, _) = atome_continuous_mc::gpu::queues::CanonicalCpuReference
        .run_fixed_source(&ctx, &tallies)
        .map_err(|e| McCliError::Runtime(format!("cpu: {e}")))?;
    let rt = CudaRuntime::try_init(0)
        .map_err(|e| McCliError::Runtime(format!("cuda init: {e}")))?;
    let cache = PtxDiskCache::from_env_or_temp("atome_cont_mc_parity");
    let cap = usize::try_from(histories)
        .map_err(|_| McCliError::Usage("histories overflow".to_owned()))?;
    let mut gpu = GpuTransportEngine::new(rt, &cache, cap, tallies.len())
        .map_err(|e| McCliError::Runtime(format!("gpu init: {e}")))?;
    let gs = gpu
        .run_fixed_source(
            &ctx,
            None,
            None,
            &tallies,
            None,
            &EventRunOptions {
                dispatch: DispatchOrder::Stable,
                cta_schedule: None,
            },
            PhysicsMode::IsoMvp,
        )
        .map_err(|e| McCliError::Runtime(format!("gpu stable: {e}")))?;
    let ge = gpu
        .run_fixed_source(
            &ctx,
            None,
            None,
            &tallies,
            None,
            &EventRunOptions {
                dispatch: DispatchOrder::ByEnergy,
                cta_schedule: None,
            },
            PhysicsMode::IsoMvp,
        )
        .map_err(|e| McCliError::Runtime(format!("gpu energy: {e}")))?;
    let mut max_ulp = ulp(cpu_s.leakage_fraction, gs.summary.leakage_fraction);
    let mut sort_ulp = ulp(gs.summary.leakage_fraction, ge.summary.leakage_fraction);
    for ((ct, st), et) in cpu_s
        .tallies
        .iter()
        .zip(&gs.summary.tallies)
        .zip(&ge.summary.tallies)
    {
        max_ulp = max_ulp.max(ulp(ct.mean, st.mean));
        sort_ulp = sort_ulp.max(ulp(st.mean, et.mean));
    }
    let pass = max_ulp <= 2 && sort_ulp == 0 && cpu_s.leaked == gs.summary.leaked;
    println!("parity-gpu max_ulp={max_ulp} sort_ulp={sort_ulp} pass={pass}");
    if let Some(csv) = out_csv {
        let hdr = "case,histories,batches,max_ulp,sort_ulp,pass";
        let row =
            format!("slab_and_sort,{histories},{batches},{max_ulp},{sort_ulp},{pass}");
        append_csv_line(csv, hdr, &row)?;
    }
    if !pass {
        return Err(McCliError::GateFailed(format!(
            "parity-gpu failed: max_ulp={max_ulp} sort_ulp={sort_ulp}"
        )));
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn run_parity_gpu_cmd(
    _histories: u64,
    _batches: u32,
    _seed: u64,
    _out_csv: Option<&str>,
) -> Result<(), McCliError> {
    Err(McCliError::Usage(
        "parity-gpu requires building with --features cuda".into(),
    ))
}

fn usage_text() -> String {
    format!(
        "atome-mc {} - CPU reference Monte Carlo\n\
usage:\n\
  atome-mc demo slab [--histories N] [--seed S] [--threads T]\n\
      run the toy absorber slab demo (analytic benchmark)\n\
  atome-mc demo eigenvalue [--histories N] [--seed S] [--threads T]\n\
      run the one-group infinite-medium eigenvalue demo (analytic k_inf)\n\
  atome-mc demo delta [--histories N] [--seed S] [--threads T]\n\
      compare analog surface tracking vs. Woodcock delta-tracking (2-region slab)\n\
  atome-mc demo jezebel [--histories N] [--seed S] [--threads T]\n\
      run Tier 1 Jezebel sphere geometry [toy-xs offline baseline]\n\
  atome-mc run --deck <id> [--bundle PATH] [--backend cpu|gpu] [--out-csv PATH]\n\
  atome-mc bench-scaling --deck <id> [--counts N1,N2] [--order stable|energy|both]\n\
  atome-mc parity-gpu [--histories N] [--batches B] [--seed S] [--out-csv PATH]\n\
  atome-mc decks\n\
      list the registered benchmark decks\n\
  atome-mc --deck <name> --info\n\
      show metadata for a registered deck\n\
  atome-mc --self-test\n\
      run kernel smoke checks (PRNG, geometry, tracking)\n\
  atome-mc --help\n\
      show this usage\n\
logging flags (written to stderr):\n\
  --log-level <level>   trace|debug|info|warn|error|off (env: ATOME_LOG, RUST_LOG)\n\
  --log-format <fmt>    text|json (default: text)\n\
  -q, --quiet           shortcut for --log-level error\n\
  --log-no-time         omit timestamps from log lines",
        env!("CARGO_PKG_VERSION")
    )
}

fn print_usage() {
    println!("{}", usage_text());
}

fn print_usage_stderr() {
    eprintln!("{}", usage_text());
}

fn print_decks() {
    println!("registered decks: {}", decks::deck_count());
    for deck in decks::all() {
        println!("  {} (tier {}): {}", deck.id, deck.tier, deck.description);
    }
}

// - main section                                                                     - //

fn dispatch(cmd: Command) -> Result<(), McCliError> {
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
        Command::Run {
            deck,
            bundle,
            backend,
            histories,
            batches,
            inactive,
            seed,
            threads,
            order,
            physics,
            out_csv,
        } => run_deck_cmd(
            &deck,
            bundle.as_deref(),
            &backend,
            histories,
            batches,
            inactive,
            seed,
            threads,
            &order,
            &physics,
            out_csv.as_deref(),
        ),
        Command::BenchScaling {
            deck,
            bundle,
            backend,
            counts,
            batches,
            inactive,
            seed,
            order,
            out_csv,
        } => run_bench_scaling_cmd(
            &deck,
            bundle.as_deref(),
            &backend,
            &counts,
            batches,
            inactive,
            seed,
            &order,
            out_csv.as_deref(),
        ),
        Command::ParityGpu {
            histories,
            batches,
            seed,
            out_csv,
        } => run_parity_gpu_cmd(histories, batches, seed, out_csv.as_deref()),
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let (log_cfg, args) = match extract_log_flags(&raw_args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            print_usage_stderr();
            return err.exit_code();
        }
    };
    if let Err(err) = init_logging(&log_cfg) {
        eprintln!("error: {err}");
        return err.exit_code();
    }
    match parse_args(&args) {
        Ok(cmd) => {
            tracing::debug!(command = ?cmd, "dispatching atome-continuous-mc command");
            match dispatch(cmd) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    tracing::error!(error = %err, "command failed");
                    eprintln!("error: {err}");
                    err.exit_code()
                }
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            print_usage_stderr();
            err.exit_code()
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
    fn no_args_is_help() -> Result<(), McCliError> {
        assert_eq!(parse_args(&[])?, Command::Help);
        Ok(())
    }

    #[test]
    fn decks_command_parses() -> Result<(), McCliError> {
        assert_eq!(parse_args(&args(&["decks"]))?, Command::Decks);
        Ok(())
    }

    #[test]
    fn demo_defaults() -> Result<(), McCliError> {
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
    fn demo_with_flags() -> Result<(), McCliError> {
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
    fn self_test_command_parses() -> Result<(), McCliError> {
        assert_eq!(parse_args(&args(&["--self-test"]))?, Command::SelfTest);
        Ok(())
    }

    #[test]
    fn deck_info_command_parses() -> Result<(), McCliError> {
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
    fn deck_info_known_deck_succeeds() -> Result<(), McCliError> {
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
    fn self_test_passes() -> Result<(), McCliError> {
        run_self_test()
    }

    #[test]
    fn demo_eigenvalue_parses() -> Result<(), McCliError> {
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
    fn demo_eigenvalue_runs() -> Result<(), McCliError> {
        run_demo_eigenvalue(DEFAULT_HISTORIES, DEFAULT_SEED, 1)
    }

    #[test]
    fn demo_delta_runs() -> Result<(), McCliError> {
        run_demo_delta(1_000, DEFAULT_SEED, 1)
    }

    #[test]
    fn demo_jezebel_runs() -> Result<(), McCliError> {
        run_demo_jezebel(2_000, DEFAULT_SEED, 1)
    }

    #[test]
    fn run_bench_and_parity_parse_and_validate() -> Result<(), McCliError> {
        assert!(parse_args(&args(&["run"])).is_err());
        assert!(
            parse_args(&args(&["run", "--deck", "spx-cmp", "--backend", "tpu"])).is_err()
        );
        assert!(matches!(
            parse_args(&args(&[
                "run",
                "--deck",
                "spx-cmp",
                "--backend",
                "cpu",
                "--histories",
                "256",
                "--batches",
                "4",
                "--inactive",
                "1",
                "--order",
                "energy",
                "--physics",
                "ce"
            ]))?,
            Command::Run { .. }
        ));
        assert!(matches!(
            parse_args(&args(&[
                "bench-scaling",
                "--deck",
                "spx-cmp-het",
                "--counts",
                "100,200",
                "--order",
                "both"
            ]))?,
            Command::BenchScaling { .. }
        ));
        assert!(parse_args(&args(&["bench-scaling", "--counts", "0"])).is_err());
        assert!(matches!(
            parse_args(&args(&[
                "parity-gpu",
                "--histories",
                "512",
                "--batches",
                "2"
            ]))?,
            Command::ParityGpu { .. }
        ));
        assert!(parse_args(&args(&["parity-gpu", "--histories", "0"])).is_err());
        print_deck_info("fusion-dt-lipb")?;
        print_deck_info("fusion-dt-ceramic")?;
        Ok(())
    }
}
