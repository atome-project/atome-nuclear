// SPDX-License-Identifier: MIT

//! # Event-based nuclear GPU backend and bitwise parity harness
//!
//! Built directly on `atome-mc-cuda`'s physics-agnostic `ParticleBank`,
//! `CheckedLaunch`/`Registry`, `PtxDiskCache`/`CudaRuntime`, and canonical
//! two-pass reduction (`reduce_tallies.cu` + `compact_queue.cu`), adding the
//! nuclear event-based transport engine ([`queues`]), `0`-ULP CPU↔GPU parity
//! gate ([`parity`]), and embedded nuclear `.cu` kernel catalog ([`catalog`]).

// - modules section                                                                  - //

pub mod catalog;
pub mod device;
#[cfg(all(test, feature = "cuda"))]
mod gpu_tests;
pub mod parity;
pub mod queues;
