// SPDX-License-Identifier: MIT

//! Reactor-agnostic inspection CLI library for the Atome multiphysics solver stack.
//!
//! Provides lightweight diagnostics (`info`, `inspect-bundle`, `inspect-core-map`, and
//! optional `check-gpu` under `--features cuda`) without embedding plant-specific models.
//!
//! # Examples
//!
//! ```
//! use atome_cli::{CliError, Command, parse_args};
//!
//! # fn main() -> Result<(), CliError> {
//! let cmd = parse_args(&["info".to_owned()])?;
//! assert_eq!(cmd, Command::Info);
//! # Ok(())
//! # }
//! ```

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "atome-cli is the sole outer CLI boundary permitted to write stdout/stderr"
)]

use std::path::{Path, PathBuf};

use atome_sdk::BundleHandle;
use atome_sdk::atome_data::CoreMap;
use atome_sdk::atome_io::load_core_map;

pub mod error;
pub mod logging;
pub use error::{CliError, Result};

// - constants section                                                                - //

/// Usage banner printed for `--help` and invalid invocations.
pub const USAGE: &str = "\
usage: atome-cli [logging-flags] <command>

commands:
  info                      Show engine crates and active compile-time features
  inspect-bundle <dir>      Load a nuclear data bundle directory and print its manifest
  inspect-core-map <json>   Validate a CoreMap JSON file and print zone counts
  check-gpu                 Probe CUDA runtime availability (requires --features cuda)

logging flags (written to stderr):
  --log-level <level>       trace|debug|info|warn|error|off (env: ATOME_LOG, RUST_LOG)
  --log-format <fmt>        text|json (default: text)
  -q, --quiet               Shortcut for --log-level error
  --log-no-time             Omit timestamps from log lines";

// - enumerations section                                                             - //

/// Parsed reactor-agnostic CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Prints crate/feature summary.
    Info,
    /// Loads and summarizes a nuclear data bundle directory.
    InspectBundle(PathBuf),
    /// Loads and validates a `CoreMap` JSON specification.
    InspectCoreMap(PathBuf),
    /// Probes CUDA device visibility (enabled only with `--features cuda`).
    #[cfg(feature = "cuda")]
    CheckGpu,
    /// Prints CLI usage to stdout and exits `0`.
    Help,
}

// - functions section                                                                - //

/// Parses CLI arguments (excluding `argv[0]`) into a validated [`Command`].
///
/// # Errors
/// Returns [`CliError::Usage`] if no subcommand, an unknown flag, or wrong arity is passed.
pub fn parse_args(args: &[String]) -> Result<Command> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(CliError::Usage(USAGE.to_owned()));
    };
    match cmd {
        "info" if args.len() == 1 => Ok(Command::Info),
        "inspect-bundle" if args.len() == 2 => {
            Ok(Command::InspectBundle(PathBuf::from(&args[1])))
        }
        "inspect-core-map" if args.len() == 2 => {
            Ok(Command::InspectCoreMap(PathBuf::from(&args[1])))
        }
        #[cfg(feature = "cuda")]
        "check-gpu" if args.len() == 1 => Ok(Command::CheckGpu),
        #[cfg(not(feature = "cuda"))]
        "check-gpu" => Err(CliError::Usage(
            "'check-gpu' requires rebuilding atome-cli with --features cuda".to_owned(),
        )),
        "-h" | "--help" | "help" => Ok(Command::Help),
        other => Err(CliError::Usage(format!(
            "unknown command or invalid arity for '{other}'\n\n{USAGE}"
        ))),
    }
}

/// Dispatches a parsed [`Command`], writing formatted diagnostics to stdout.
///
/// # Errors
/// Returns [`CliError`] if loading a bundle, core map, or CUDA device fails.
pub fn run_command(cmd: &Command) -> Result<()> {
    match cmd {
        Command::Info => print!("{}", format_info_report()),
        Command::InspectBundle(dir) => print!("{}", inspect_bundle_report(dir)?),
        Command::InspectCoreMap(path) => {
            let map = load_core_map(path)?;
            print!("{}", format_core_map_report(&map));
        }
        #[cfg(feature = "cuda")]
        Command::CheckGpu => {
            let rt = atome_cuda::CudaRuntime::try_init(0)?;
            let vram_gib =
                atome_sdk::atome_kernel::cast::usize_to_f64(rt.info.total_vram_bytes)
                    / (1024.0 * 1024.0 * 1024.0);
            println!(
                "CUDA device 0: {} (cc {}.{}, total_vram={vram_gib:.2} GiB, ecc={})",
                rt.info.name, rt.info.arch.major, rt.info.arch.minor, rt.info.ecc_enabled,
            );
        }
        Command::Help => println!("{USAGE}"),
    }
    Ok(())
}

/// Formats the static engine and feature summary for `atome-cli info`.
#[must_use]
pub fn format_info_report() -> String {
    let cuda_enabled = cfg!(feature = "cuda");
    format!(
        "atome-nuclear {}\nsdk_sfr=true\ncuda={cuda_enabled}\ncrates: \
         atome-kernel, atome-nuclear-kernel, atome-data, atome-io, atome-mesh, \
         atome-neutronics, atome-depletion, atome-th, atome-viz, atome-uq, \
         atome-sfr, atome-sdk\n",
        env!("CARGO_PKG_VERSION"),
    )
}

/// Loads `dir` via [`BundleHandle::load`] and formats a concise manifest report.
///
/// # Errors
/// Returns [`CliError::Sdk`] if the bundle directory cannot be read or fails validation.
pub fn inspect_bundle_report(dir: &Path) -> Result<String> {
    let handle = BundleHandle::load(dir)?;
    let manifest = handle.bundle().manifest();
    Ok(format!(
        "library_id: {}\nschema_version: {}\ngroups: {}\ndelayed_groups: {}\n\
         legendre_order_max: {}\nupscatter: {}\nnuclides: {}\ntemperature_points: {}\n",
        manifest.library_id,
        manifest.schema_version,
        manifest.num_groups,
        manifest.delayed_group_count,
        manifest.legendre_order_max,
        manifest.allow_upscatter,
        handle.bundle().nuclides().len(),
        manifest.temperature_grid_k.len(),
    ))
}

/// Formats assembly counts and geometry metadata for a validated [`CoreMap`].
#[must_use]
pub fn format_core_map_report(map: &CoreMap) -> String {
    use std::fmt::Write as _;
    let mut zone_counts = std::collections::BTreeMap::<String, usize>::new();
    for slot in &map.assemblies {
        *zone_counts.entry(format!("{:?}", slot.zone)).or_insert(0) += 1;
    }
    let mut out = format!(
        "name: {}\nouter_ring: {}\nsector_120: {}\npitch_cold_cm: {:.4}\n\
         assemblies: {}\n",
        map.name,
        map.outer_ring,
        map.sector_120,
        map.pitch_cold_cm,
        map.assemblies.len(),
    );
    for (zone, count) in zone_counts {
        let _ = writeln!(out, "  zone {zone}: {count}");
    }
    out
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_core_agnostic_commands() {
        assert_eq!(parse_args(&["info".to_owned()]).ok(), Some(Command::Info));
        assert_eq!(
            parse_args(&["inspect-bundle".to_owned(), "/tmp/b".to_owned()]).ok(),
            Some(Command::InspectBundle(PathBuf::from("/tmp/b")))
        );
        assert_eq!(
            parse_args(&["inspect-core-map".to_owned(), "core.json".to_owned()]).ok(),
            Some(Command::InspectCoreMap(PathBuf::from("core.json")))
        );
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&["unknown".to_owned()]).is_err());
        assert!(parse_args(&["info".to_owned(), "extra".to_owned()]).is_err());
    }

    #[test]
    fn info_report_lists_engine_crates() {
        let report = format_info_report();
        assert!(report.contains("atome-nuclear"));
        assert!(report.contains("atome-nuclear-kernel"));
        assert!(report.contains("atome-sdk"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_feature_gate_cli_parses_check_gpu() {
        assert_eq!(
            parse_args(&["check-gpu".to_owned()]).ok(),
            Some(Command::CheckGpu)
        );
        assert!(parse_args(&["check-gpu".to_owned(), "0".to_owned()]).is_err());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn check_gpu_requires_cuda_feature() {
        let err = parse_args(&["check-gpu".to_owned()]).err();
        assert!(err.is_some());
    }
}
