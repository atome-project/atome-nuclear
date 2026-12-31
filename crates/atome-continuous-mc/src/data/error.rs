// SPDX-License-Identifier: MIT

//! # Error type for `atome-mc-data`
//!
//! Domain error type derived via `thiserror`.
//!
//! ## Verification boundary
//!
//! `thiserror`'s derive proc-macro is **incompatible with Creusot**
//! (`creusot-rs/creusot#454`). This crate may use `thiserror` because no
//! module in `atome-mc-data` carries Creusot verification obligations and
//! the crate is outside `[workspace.metadata.creusot]`, mirroring the
//! org's two-tier pattern (manual `Display` in Creusot-verified kernel
//! crates, `thiserror` in host/data crates).
//!
//! Rocq Layer 1 proofs are unaffected by Rust error-handling style.

use thiserror::Error;

// - enumerations section                                                             - //

/// Errors raised by continuous-energy data handling.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum McDataError {
    /// Bundle I/O, digest, or schema-version failure.
    #[error("bundle error: {0}")]
    Bundle(String),
    /// Data-model violation (monotonicity, temperature range, missing MT).
    #[error("schema error: {0}")]
    Schema(String),
    /// ACE parsing failure.
    #[error("ace error: {0}")]
    Ace(String),
    /// Cross-validation failure between ingestion paths.
    #[error("cross-validation error: {0}")]
    CrossValidation(String),
}
