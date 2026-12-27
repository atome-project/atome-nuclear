// SPDX-License-Identifier: MIT

//! # atome-continuous-mc — continuous-energy nuclear & fusion Monte Carlo solver
//!
//! Domain-specific nuclear and fusion Monte Carlo transport solver inside
//! `atome-nuclear`, built on top of the physics-agnostic verified `atome-mc`
//! substrate (`atome-mc-kernel`, `atome-mc-adapter`, `atome-mc-cuda`).
//!
//! ## Modules
//!
//! - [`data`]: Schema `3.0.0-ce` HDF5 bundles, independent ASCII Type-1 ACE
//!   ingestion, cross-validation, URR probability tables, and unionized XS.
//! - [`transport`]: CPU gold history loop, MF=4/MF=5/MF=6 collision physics,
//!   D-T fusion `Li-6`/`Li-7` TBR & KERMA tallies, `k`-eigenvalue power
//!   iteration, multi-region Woodcock delta-tracking, and Wilks 95/95 tallies.
//! - [`gpu`]: Event-based GPU transport engine (`EventEngine`), `0`-ULP
//!   CPU↔GPU parity harness (`BitwiseParityHarness`), and the embedded nuclear
//!   CUDA C++20 kernel catalog (`xs_lookup`, `advance_track`, `surface_cross`,
//!   `collision`).
//! - [`decks`]: Typed Tier 1 ICSBEP (`Jezebel`, `Godiva`, `Flattop`) and
//!   Tier 2 Superphénix 9-state (`7` homogeneous + `2` heterogeneous) builders.

#![forbid(unsafe_code)]
#![allow(
    clippy::module_name_repetitions,
    reason = "domain MC types preserve established module-qualified vocabulary"
)]

// - modules section                                                                  - //

pub mod data;
pub mod decks;
pub mod gpu;
pub mod transport;

#[cfg(kani)]
mod kani_harnesses;
