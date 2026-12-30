// SPDX-License-Identifier: MIT

//! Integration tests for `atome-reactor-rt` exit codes and unified `tracing` logging.

#![allow(
    clippy::expect_used,
    reason = "integration tests fail fast if spawning the CLI binary fails"
)]

use std::process::Command;

// - tests section                                                                    - //

#[test]
fn help_prints_to_stdout_and_exits_zero() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-reactor-rt"))
        .arg("--help")
        .output()
        .expect("spawn atome-reactor-rt --help");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stdout.contains("usage: atome-reactor-rt"),
        "stdout={stdout}"
    );
    assert!(stdout.contains("--log-format"), "stdout={stdout}");
    assert!(stderr.is_empty(), "expected clean stderr, got: {stderr}");
}

#[test]
fn unknown_flag_exits_two_on_stderr() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-reactor-rt"))
        .arg("--unknown-flag")
        .output()
        .expect("spawn atome-reactor-rt --unknown-flag");
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty(), "stdout should be empty");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown flag"), "stderr={stderr}");
}

#[test]
fn bad_mode_with_json_debug_logging_exits_two() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-reactor-rt"))
        .args([
            "--log-format",
            "json",
            "--log-level",
            "debug",
            "--mode",
            "invalid",
        ])
        .output()
        .expect("spawn atome-reactor-rt --mode invalid");
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "stderr={stderr}");
    assert!(stderr.contains("unknown --mode"), "stderr={stderr}");
}

#[test]
fn missing_width_value_exits_two_and_json_flag_parses_cleanly() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-reactor-rt"))
        .args(["--log-format=json", "--log-level=debug", "--width"])
        .output()
        .expect("spawn atome-reactor-rt missing width");
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("missing value for --width"),
        "stderr={stderr}"
    );
}
