// SPDX-License-Identifier: MIT

//! Binary entry point for the reactor-agnostic `atome-cli` inspection tool.

#![allow(
    clippy::print_stderr,
    reason = "binary entry point reports top-level CLI errors to stderr"
)]

use std::env;
use std::process::ExitCode;

use atome_cli::logging::{extract_log_flags, init_logging};
use atome_cli::{CliError, parse_args, run_command};

// ------------------------------------------------------------------------------------ //
// - main section                                                                     - //
// ------------------------------------------------------------------------------------ //

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let (log_cfg, args) = match extract_log_flags(&raw_args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = init_logging(&log_cfg) {
        eprintln!("error: {err}");
        return ExitCode::from(2);
    }
    let cmd = match parse_args(&args) {
        Ok(cmd) => cmd,
        Err(err @ CliError::Usage(_)) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
        Err(err) => {
            tracing::error!(error = %err, "command parse failed");
            return ExitCode::FAILURE;
        }
    };
    tracing::debug!(command = ?cmd, "dispatching atome-cli command");
    if let Err(err) = run_command(&cmd) {
        tracing::error!(error = %err, "command failed");
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
