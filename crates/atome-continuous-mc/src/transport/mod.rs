// SPDX-License-Identifier: MIT

//! # Continuous-energy nuclear & fusion CPU reference transport
//!
//! Auditable history-based continuous-energy neutron and fusion transport
//! reference built on `atome-mc-kernel` (`SplitMix64`, `CsTracker`,
//! `DeltaTracker`, `TallyStore`), serving as the bitwise gold oracle for
//! [`crate::gpu`].

// - modules section                                                                  - //

pub mod collision;
pub mod eigenvalue;
pub mod error;
pub mod fusion;
pub mod history;
pub mod source;
pub mod tally;
pub mod woodcock;
