// SPDX-License-Identifier: MIT

//! Binary entry point for the reactor-agnostic `atome-cli` inspection tool.

#![allow(
    clippy::print_stderr,
    reason = "binary entry point reports top-level CLI errors to stderr"
)]

use std::env;
use std::process::ExitCode;

use atome_cli::{parse_args, run_command};

// ------------------------------------------------------------------------------------ //
// - main section                                                                     - //
// ------------------------------------------------------------------------------------ //

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = match parse_args(&args) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = run_command(&cmd) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
