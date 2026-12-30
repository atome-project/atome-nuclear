// SPDX-License-Identifier: MIT

//! # `atome-reactor-rt` CLI — 4K nuclear reactor cutaway & SCRAM animations

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI binary reports render progress and parity metrics"
)]

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use atome_reactor_rt::scene::{
    ReactorConfig, SceneKind, ToneMapMode, animate_frame_params,
};
use atome_reactor_rt::trace::{
    apply_bloom_inplace, compare_frames, encode_ppm_p6, render_frame_cpu, sha256_hex,
    write_ppm_file,
};
use thiserror::Error;
use tracing_subscriber::EnvFilter;

// - error and logging section                                                        - //

#[derive(Debug, Error)]
enum ReactorRtError {
    #[error("{0}")]
    Usage(String),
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

impl ReactorRtError {
    fn exit_code(&self) -> ExitCode {
        match self {
            Self::Usage(_) => ExitCode::from(2),
            Self::GateFailed(_) => ExitCode::from(3),
            Self::Io { .. } | Self::Runtime(_) => ExitCode::from(1),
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

fn normalize_log_level(raw: &str) -> Result<String, ReactorRtError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "trace" | "debug" | "info" | "warn" | "error" | "off" => Ok(lower),
        _ => Err(ReactorRtError::Usage(format!(
            "invalid --log-level '{raw}' (expected trace|debug|info|warn|error|off)"
        ))),
    }
}

fn parse_log_format(raw: &str) -> Result<LogFormat, ReactorRtError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(LogFormat::Text),
        "json" => Ok(LogFormat::Json),
        _ => Err(ReactorRtError::Usage(format!(
            "invalid --log-format '{raw}' (expected text|json)"
        ))),
    }
}

fn init_logging(cfg: &LogConfig) -> Result<(), ReactorRtError> {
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
    let filter = EnvFilter::try_new(&spec).map_err(|e| {
        ReactorRtError::Usage(format!("invalid log filter '{spec}': {e}"))
    })?;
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

// - cli parsing section                                                              - //

const USAGE: &str = "\
usage: atome-reactor-rt --mode parity|hero|scram --scene spx|pwr \
[--gpu] [--bloom] [--resume] [--width N] [--height N] \
[--tile-height N] [--spp N] [--frames N] [--rod-ins F] \
[--tonemap asinh|aces] [--seed U64] [--out-dir DIR] \
[--log-level trace|debug|info|warn|error|off] [--log-format text|json] \
[-q|--quiet] [--log-no-time]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Parity,
    Hero,
    Scram,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "flat CLI flag bag mirrors command-line switches directly"
)]
#[derive(Debug, Clone)]
struct CliOpts {
    mode: Mode,
    scene: SceneKind,
    gpu: bool,
    bloom: bool,
    resume: bool,
    width: Option<usize>,
    height: Option<usize>,
    tile_height: usize,
    spp: Option<u32>,
    frames: u32,
    rod_ins: Option<f64>,
    tonemap: ToneMapMode,
    seed: Option<u64>,
    out_dir: PathBuf,
    log: LogConfig,
    help: bool,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            mode: Mode::Hero,
            scene: SceneKind::Spx,
            gpu: false,
            bloom: false,
            resume: false,
            width: None,
            height: None,
            tile_height: 512,
            spp: None,
            frames: 180,
            rod_ins: None,
            tonemap: ToneMapMode::LuptonAsinh,
            seed: None,
            out_dir: PathBuf::from("export/reactor"),
            log: LogConfig::default(),
            help: false,
        }
    }
}

fn next_val(
    args: &[String],
    idx: &mut usize,
    flag: &str,
) -> Result<String, ReactorRtError> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| ReactorRtError::Usage(format!("missing value for {flag}")))
}

#[expect(
    clippy::too_many_lines,
    reason = "single flat argument parser loop covering render and logging flags"
)]
fn parse_args(args: &[String]) -> Result<CliOpts, ReactorRtError> {
    let mut opts = CliOpts::default();
    let mut i = 1_usize;
    while i < args.len() {
        let arg = args.get(i).map_or("", String::as_str);
        if let Some(val) = arg.strip_prefix("--log-level=") {
            opts.log.level = Some(normalize_log_level(val)?);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--log-format=") {
            opts.log.format = parse_log_format(val)?;
            i += 1;
            continue;
        }
        match arg {
            "--log-level" => {
                let raw = next_val(args, &mut i, "--log-level")?;
                opts.log.level = Some(normalize_log_level(&raw)?);
            }
            "--log-format" => {
                let raw = next_val(args, &mut i, "--log-format")?;
                opts.log.format = parse_log_format(&raw)?;
            }
            "-q" | "--quiet" => opts.log.level = Some("error".to_owned()),
            "--log-no-time" => opts.log.no_time = true,
            "--mode" => {
                opts.mode = match next_val(args, &mut i, "--mode")?.as_str() {
                    "parity" => Mode::Parity,
                    "hero" => Mode::Hero,
                    "scram" => Mode::Scram,
                    other => {
                        return Err(ReactorRtError::Usage(format!(
                            "unknown --mode '{other}'"
                        )));
                    }
                };
            }
            "--scene" => {
                opts.scene = match next_val(args, &mut i, "--scene")?.as_str() {
                    "spx" => SceneKind::Spx,
                    "pwr" => SceneKind::Pwr,
                    other => {
                        return Err(ReactorRtError::Usage(format!(
                            "unknown --scene '{other}'"
                        )));
                    }
                };
            }
            "--gpu" => opts.gpu = true,
            "--bloom" => opts.bloom = true,
            "--resume" => opts.resume = true,
            "--width" => {
                opts.width = Some(
                    next_val(args, &mut i, "--width")?
                        .parse::<usize>()
                        .map_err(|e| {
                            ReactorRtError::Usage(format!("invalid --width: {e}"))
                        })?,
                );
            }
            "--height" => {
                opts.height = Some(
                    next_val(args, &mut i, "--height")?
                        .parse::<usize>()
                        .map_err(|e| {
                            ReactorRtError::Usage(format!("invalid --height: {e}"))
                        })?,
                );
            }
            "--tile-height" => {
                opts.tile_height = next_val(args, &mut i, "--tile-height")?
                    .parse::<usize>()
                    .map_err(|e| {
                        ReactorRtError::Usage(format!("invalid --tile-height: {e}"))
                    })?
                    .max(1);
            }
            "--spp" => {
                opts.spp =
                    Some(next_val(args, &mut i, "--spp")?.parse::<u32>().map_err(
                        |e| ReactorRtError::Usage(format!("invalid --spp: {e}")),
                    )?);
            }
            "--frames" => {
                opts.frames = next_val(args, &mut i, "--frames")?
                    .parse::<u32>()
                    .map_err(|e| ReactorRtError::Usage(format!("invalid --frames: {e}")))?
                    .max(1);
            }
            "--rod-ins" => {
                opts.rod_ins = Some(
                    next_val(args, &mut i, "--rod-ins")?
                        .parse::<f64>()
                        .map_err(|e| {
                            ReactorRtError::Usage(format!("invalid --rod-ins: {e}"))
                        })?
                        .clamp(0.0, 1.0),
                );
            }
            "--tonemap" => {
                opts.tonemap = match next_val(args, &mut i, "--tonemap")?.as_str() {
                    "asinh" => ToneMapMode::LuptonAsinh,
                    "aces" => ToneMapMode::AcesFilmic,
                    other => {
                        return Err(ReactorRtError::Usage(format!(
                            "unknown --tonemap '{other}'"
                        )));
                    }
                };
            }
            "--seed" => {
                let raw = next_val(args, &mut i, "--seed")?;
                let parsed = if let Some(hex) =
                    raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))
                {
                    u64::from_str_radix(hex, 16)
                } else {
                    raw.parse::<u64>()
                };
                opts.seed = Some(parsed.map_err(|e| {
                    ReactorRtError::Usage(format!("invalid --seed: {e}"))
                })?);
            }
            "--out-dir" => {
                opts.out_dir = PathBuf::from(next_val(args, &mut i, "--out-dir")?);
            }
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            other => {
                return Err(ReactorRtError::Usage(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }
    Ok(opts)
}

// - rendering dispatch section                                                       - //

#[cfg(feature = "cuda")]
struct GpuCtx {
    rt: atome_mc_cuda::driver::CudaRuntime,
    renderer: atome_reactor_rt::gpu::GpuReactorRenderer,
}

#[cfg(not(feature = "cuda"))]
struct GpuCtx;

fn init_gpu(requested: bool) -> Result<Option<GpuCtx>, ReactorRtError> {
    if !requested {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let rt = atome_mc_cuda::driver::CudaRuntime::try_init(0)
            .map_err(|e| ReactorRtError::Runtime(format!("CUDA init failed: {e}")))?;
        let cache =
            atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp("atome_reactor_rt");
        let renderer = atome_reactor_rt::gpu::GpuReactorRenderer::new(&rt, &cache)
            .map_err(|e| {
                ReactorRtError::Runtime(format!("reactor_rt NVRTC failed: {e}"))
            })?;
        Ok(Some(GpuCtx { rt, renderer }))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(ReactorRtError::Usage(
            "--gpu requested but binary built without --features cuda".to_owned(),
        ))
    }
}

fn render_with_backend(
    cfg: &ReactorConfig,
    tile_height: usize,
    gpu: Option<&GpuCtx>,
) -> Result<atome_reactor_rt::trace::FrameBuffer, ReactorRtError> {
    if let Some(ctx) = gpu {
        #[cfg(feature = "cuda")]
        {
            ctx.renderer
                .render_frame_tiled(&ctx.rt, cfg, tile_height)
                .map_err(|e| ReactorRtError::Runtime(format!("GPU render failed: {e}")))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (ctx, tile_height);
            Err(ReactorRtError::Runtime(
                "unreachable without cuda feature".to_owned(),
            ))
        }
    } else {
        let _ = tile_height;
        render_frame_cpu(cfg)
            .map_err(|e| ReactorRtError::Runtime(format!("CPU render failed: {e}")))
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "dispatches parity, hero, and scram CLI modes concisely"
)]
fn run(opts: &CliOpts) -> Result<(), ReactorRtError> {
    let gpu = init_gpu(opts.gpu)?;
    let t0 = Instant::now();
    tracing::debug!(
        mode = ?opts.mode,
        scene = opts.scene.slug(),
        gpu = opts.gpu,
        "starting reactor-rt run"
    );
    match opts.mode {
        Mode::Parity => {
            let cfg = ReactorConfig::parity_default(opts.scene);
            let cpu = render_frame_cpu(&cfg)
                .map_err(|e| ReactorRtError::Runtime(format!("CPU parity: {e}")))?;
            let out_frame = if gpu.is_some() {
                let g = render_with_backend(&cfg, opts.tile_height, gpu.as_ref())?;
                let cmp = compare_frames(&cpu, &g)
                    .map_err(|e| ReactorRtError::GateFailed(format!("compare: {e}")))?;
                println!(
                    "REACTOR_PARITY scene={} max_ulp={} max_abs_diff={:.3e}",
                    opts.scene.slug(),
                    cmp.max_ulp_diff,
                    cmp.max_abs_diff
                );
                g
            } else {
                cpu
            };
            let ppm = encode_ppm_p6(&out_frame, cfg.exposure, opts.tonemap);
            let path = opts
                .out_dir
                .join(format!("{}_parity.ppm", opts.scene.slug()));
            write_ppm_file(&path, &ppm).map_err(|source| ReactorRtError::Io {
                context: format!("write ppm {}", path.display()),
                source,
            })?;
            println!(
                "wrote {} sha256={} ({:.2}s)",
                path.display(),
                sha256_hex(&ppm),
                t0.elapsed().as_secs_f64()
            );
        }
        Mode::Hero => {
            let mut cfg = ReactorConfig::hero_default(opts.scene);
            if let Some(w) = opts.width {
                cfg.width = w;
            }
            if let Some(h) = opts.height {
                cfg.height = h;
            }
            if let Some(s) = opts.spp {
                cfg.spp = s.max(1);
            }
            if let Some(r) = opts.rod_ins {
                cfg.rod_insertion = r;
            }
            if let Some(seed) = opts.seed {
                cfg.seed = seed;
            }
            cfg.tonemap = opts.tonemap;
            cfg.bloom = opts.bloom;
            let mut fb = render_with_backend(&cfg, opts.tile_height, gpu.as_ref())?;
            if opts.bloom {
                apply_bloom_inplace(&mut fb);
            }
            let ppm = encode_ppm_p6(&fb, cfg.exposure, opts.tonemap);
            let path = opts.out_dir.join(format!("{}_hero.ppm", opts.scene.slug()));
            write_ppm_file(&path, &ppm).map_err(|source| ReactorRtError::Io {
                context: format!("write ppm {}", path.display()),
                source,
            })?;
            println!(
                "done mode=hero scene={} {}x{} spp={} rod={:.2} sha256={} ({:.2}s) -> {}",
                opts.scene.slug(),
                cfg.width,
                cfg.height,
                cfg.spp,
                cfg.rod_insertion,
                sha256_hex(&ppm),
                t0.elapsed().as_secs_f64(),
                path.display()
            );
        }
        Mode::Scram => {
            let mut base = ReactorConfig::hero_default(opts.scene);
            base.width = opts.width.unwrap_or(1920);
            base.height = opts.height.unwrap_or(1080);
            base.spp = opts.spp.unwrap_or(32).max(1);
            if let Some(seed) = opts.seed {
                base.seed = seed;
            }
            base.tonemap = opts.tonemap;
            base.bloom = opts.bloom;
            for f in 0..opts.frames {
                let path = opts
                    .out_dir
                    .join(format!("{}_frame_{f:04}.ppm", opts.scene.slug()));
                if opts.resume && path.exists() {
                    continue;
                }
                let (az, rod, phase) = animate_frame_params(opts.scene, f, opts.frames);
                let mut cfg = base.clone();
                cfg.cam_az = az;
                cfg.rod_insertion = rod;
                cfg.time_phase = phase;
                cfg.frame_index = u64::from(f);
                let mut fb = render_with_backend(&cfg, opts.tile_height, gpu.as_ref())?;
                if opts.bloom {
                    apply_bloom_inplace(&mut fb);
                }
                let ppm = encode_ppm_p6(&fb, cfg.exposure, opts.tonemap);
                write_ppm_file(&path, &ppm).map_err(|source| ReactorRtError::Io {
                    context: format!("write frame {}", path.display()),
                    source,
                })?;
                if f % 15 == 0 || f + 1 == opts.frames {
                    println!(
                        "frame {}/{} scene={} az={:.3} rod={:.2} elapsed={:.1}s",
                        f + 1,
                        opts.frames,
                        opts.scene.slug(),
                        az,
                        rod,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            println!(
                "done mode=scram scene={} frames={} {}x{} spp={} ({:.2}s)",
                opts.scene.slug(),
                opts.frames,
                base.width,
                base.height,
                base.spp,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("error: {err}");
            return err.exit_code();
        }
    };
    if let Err(err) = init_logging(&opts.log) {
        eprintln!("error: {err}");
        return err.exit_code();
    }
    if opts.help {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!(error = %err, "reactor-rt failed");
            eprintln!("error: {err}");
            err.exit_code()
        }
    }
}
