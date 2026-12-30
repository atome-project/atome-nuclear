// SPDX-License-Identifier: MIT

//! Integration tests for `atome-cli` exit codes and unified `tracing` logging.

#![allow(
    clippy::expect_used,
    reason = "integration tests fail fast if spawning the CLI binary fails"
)]

use std::process::Command;

// - tests section                                                                    - //

#[test]
fn help_prints_to_stdout_and_exits_zero() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-cli"))
        .arg("--help")
        .output()
        .expect("spawn atome-cli --help");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stdout.contains("usage: atome-cli"), "stdout={stdout}");
    assert!(stdout.contains("--log-format"), "stdout={stdout}");
    assert!(stderr.is_empty(), "expected clean stderr, got: {stderr}");
}

#[test]
fn unknown_command_exits_two_on_stderr() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-cli"))
        .arg("--no-such-flag")
        .output()
        .expect("spawn atome-cli --no-such-flag");
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), &[], "stdout should be empty");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("usage error"), "stderr={stderr}");
}

#[test]
fn missing_file_with_json_debug_logging_writes_structured_stderr() {
    let out = Command::new(env!("CARGO_BIN_EXE_atome-cli"))
        .args([
            "--log-format",
            "json",
            "--log-level",
            "debug",
            "inspect-core-map",
            "/nonexistent/atome_missing_core_map.json",
        ])
        .output()
        .expect("spawn atome-cli inspect-core-map");
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        out.stdout.as_slice(),
        &[],
        "stdout should be empty on failure"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "stderr={stderr}");
    assert!(
        stderr
            .lines()
            .any(|l| l.trim_start().starts_with('{') && l.contains("\"level\"")),
        "expected JSON log line on stderr, got: {stderr}"
    );
}
