// SPDX-License-Identifier: MIT

//! # Error type for `atome-mc-transport`
//!
//! Domain error type with manual `Display` and `Error` implementations.
//!
//! ## Verification boundary
//!
//! `thiserror`'s derive proc-macro is incompatible with Creusot
//! (`creusot-rs/creusot#454`). This crate retains manual `Display`/`Error`
//! implementations because host transport controllers (`history.rs`,
//! `eigenvalue.rs`, `tally.rs`) carry documented Layer 2 verification
//! obligations in `doc/BRIDGE-MAP.md`. Rocq Layer 1 proofs are unaffected.

use std::fmt;

// - enumerations section                                                             - //

/// Errors raised by the CPU reference transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McTransportError {
    /// History transport failure (lost particle, tracking error).
    History(String),
    /// Collision physics failure (invalid xs, sampling error).
    Collision(String),
    /// Eigenvalue iteration failure (non-convergence, bank error).
    Eigenvalue(String),
    /// Tally failure (unregistered tally, accumulation error).
    Tally(String),
    /// Source sampling failure.
    Source(String),
}

// - trait implementations section                                                    - //

impl fmt::Display for McTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::History(msg) => write!(f, "history error: {msg}"),
            Self::Collision(msg) => write!(f, "collision error: {msg}"),
            Self::Eigenvalue(msg) => write!(f, "eigenvalue error: {msg}"),
            Self::Tally(msg) => write!(f, "tally error: {msg}"),
            Self::Source(msg) => write!(f, "source error: {msg}"),
        }
    }
}

impl std::error::Error for McTransportError {}
