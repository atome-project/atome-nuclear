// SPDX-License-Identifier: MIT

//! Integration tests for `atome-continuous-mc` exit codes and unified `tracing` logging.

#![allow(
    clippy::expect_used,
    reason = "integration tests fail fast if spawning the CLI binary fails"
)]

use std::process::Command;

// - tests section                                                                    - //

#[test]
fn help_prints_to_stdout_and_exits_zero() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-continuous-mc"))
        .arg("--help")
        .output()
        .expect("spawn atome-continuous-mc --help");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stdout.contains("usage:"), "stdout={stdout}");
    assert!(stdout.contains("--log-format"), "stdout={stdout}");
    assert!(stderr.is_empty(), "expected clean stderr, got: {stderr}");
}

#[test]
fn unknown_command_exits_two_with_usage_on_stderr() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-continuous-mc"))
        .arg("--unknown-flag")
        .output()
        .expect("spawn atome-continuous-mc --unknown-flag");
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        out.stdout.as_slice(),
        &[],
        "stdout must be empty on parse error, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("usage:"), "stderr={stderr}");
}

#[test]
fn bad_log_flag_exits_two_and_unknown_deck_emits_json_stderr() {
    let bad = Command::new(env!("CARGO_BIN_EXE_atome-continuous-mc"))
        .args(["--log-level", "bogus", "decks"])
        .output()
        .expect("spawn bad log level");
    assert_eq!(bad.status.code(), Some(2));
    assert_eq!(bad.stdout.as_slice(), &[]);

    let missing = Command::new(env!("CARGO_BIN_EXE_atome-continuous-mc"))
        .args([
            "--log-format",
            "json",
            "--log-level",
            "debug",
            "--deck",
            "no-such-deck",
            "--info",
        ])
        .output()
        .expect("spawn unknown deck");
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(missing.stdout.as_slice(), &[]);
    let stderr = String::from_utf8_lossy(&missing.stderr);
    assert!(!stderr.contains("panicked"), "stderr={stderr}");
    assert!(
        stderr
            .lines()
            .any(|l| l.trim_start().starts_with('{') && l.contains("\"level\"")),
        "expected JSON log line on stderr, got: {stderr}"
    );
}

#[test]
fn json_debug_logging_keeps_run_stdout_contract_clean() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-continuous-mc"))
        .args([
            "--log-format",
            "json",
            "--log-level",
            "debug",
            "run",
            "--deck",
            "fusion-dt-lipb",
            "--backend",
            "cpu",
            "--histories",
            "64",
            "--batches",
            "2",
            "--inactive",
            "1",
        ])
        .output()
        .expect("spawn run cpu");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stdout.starts_with("run deck=fusion-dt-lipb backend=cpu "),
        "stdout={stdout}"
    );
    assert!(!stdout.contains("{\"timestamp\""), "stdout={stdout}");
    assert!(
        stderr
            .lines()
            .any(|l| l.trim_start().starts_with('{') && l.contains("\"level\"")),
        "expected JSON log line on stderr, got: {stderr}"
    );
}
