// SPDX-License-Identifier: MIT

//! Unified `tracing` initialization and CLI flag extraction targeting `stderr`.
//!
//! Supports `--log-level <trace|debug|info|warn|error|off>` (and `=`),
//! `--log-format <text|json>` (and `=`), `--quiet` / `-q` (forces `error`),
//! and `--log-no-time`, with `ATOME_LOG` / `RUST_LOG` environment fallbacks.

use std::io;

use thiserror::Error;
use tracing_subscriber::EnvFilter;

// - enumerations section                                                             - //

/// Output format for structured `tracing` diagnostics written to `stderr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogFormat {
    /// Human-readable compact text lines (default).
    #[default]
    Text,
    /// Single-line JSON objects suitable for automated log ingestion.
    Json,
}

/// Errors produced while parsing unified logging flags or initializing `tracing`.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LogConfigError {
    /// Invalid or missing value for a logging flag.
    #[error("{0}")]
    InvalidFlag(String),
    /// Invalid `tracing_subscriber` filter directive.
    #[error("invalid log filter '{filter}': {detail}")]
    InvalidFilter {
        /// Filter string that failed to parse.
        filter: String,
        /// Underlying parser error message.
        detail: String,
    },
}

// - structures section                                                               - //

/// Parsed logging configuration applied before dispatching any subcommand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogConfig {
    /// Explicit `--log-level` / `--quiet` directive overriding env vars.
    pub level: Option<String>,
    /// Output format (`text` or `json`).
    pub format: LogFormat,
    /// Omit timestamps when `true`.
    pub no_time: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: None,
            format: LogFormat::Text,
            no_time: false,
        }
    }
}

// - functions section                                                                - //

fn normalize_level(raw: &str) -> Result<String, LogConfigError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "trace" | "debug" | "info" | "warn" | "error" | "off" => Ok(lower),
        _ => Err(LogConfigError::InvalidFlag(format!(
            "invalid --log-level '{raw}' (expected trace|debug|info|warn|error|off)"
        ))),
    }
}

fn parse_format(raw: &str) -> Result<LogFormat, LogConfigError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(LogFormat::Text),
        "json" => Ok(LogFormat::Json),
        _ => Err(LogConfigError::InvalidFlag(format!(
            "invalid --log-format '{raw}' (expected text|json)"
        ))),
    }
}

/// Extracts unified logging flags from `args`, returning `(config, remaining_args)`.
///
/// Arguments after `--` are passed through untouched.
///
/// # Errors
/// Returns [`LogConfigError::InvalidFlag`] if a logging flag lacks a value or carries an
/// unrecognized level or format.
pub fn extract_log_flags(
    args: &[String],
) -> Result<(LogConfig, Vec<String>), LogConfigError> {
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
                return Err(LogConfigError::InvalidFlag(
                    "missing value for --log-level".to_owned(),
                ));
            };
            cfg.level = Some(normalize_level(val)?);
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--log-level=") {
            cfg.level = Some(normalize_level(val)?);
            idx += 1;
        } else if arg == "--log-format" {
            let Some(val) = args.get(idx + 1) else {
                return Err(LogConfigError::InvalidFlag(
                    "missing value for --log-format".to_owned(),
                ));
            };
            cfg.format = parse_format(val)?;
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--log-format=") {
            cfg.format = parse_format(val)?;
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

fn resolve_filter(cfg: &LogConfig) -> Result<EnvFilter, LogConfigError> {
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
    EnvFilter::try_new(&spec).map_err(|e| LogConfigError::InvalidFilter {
        filter: spec,
        detail: e.to_string(),
    })
}

/// Initializes the global `tracing` subscriber writing exclusively to `stderr`.
///
/// Repeated calls within the same process (e.g. unit tests) are ignored gracefully.
///
/// # Errors
/// Returns [`LogConfigError::InvalidFilter`] if the effective filter expression is invalid.
pub fn init_logging(cfg: &LogConfig) -> Result<(), LogConfigError> {
    let filter = resolve_filter(cfg)?;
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

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn extracts_flags_and_preserves_subcommand() {
        let input = s(&[
            "--log-level",
            "debug",
            "--log-format=json",
            "--log-no-time",
            "info",
        ]);
        let parsed = extract_log_flags(&input);
        assert_eq!(
            parsed,
            Ok((
                LogConfig {
                    level: Some("debug".to_owned()),
                    format: LogFormat::Json,
                    no_time: true,
                },
                s(&["info"]),
            ))
        );
    }

    #[test]
    fn quiet_sets_error_and_rejects_bad_values() {
        let parsed = extract_log_flags(&s(&["-q", "info"]));
        assert_eq!(
            parsed.as_ref().ok().and_then(|(c, _)| c.level.as_deref()),
            Some("error")
        );
        assert!(extract_log_flags(&s(&["--log-level", "verbose"])).is_err());
        assert!(extract_log_flags(&s(&["--log-format", "xml"])).is_err());
        assert!(extract_log_flags(&s(&["--log-level"])).is_err());
    }
}
