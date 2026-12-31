// SPDX-License-Identifier: MIT

//! # Continuous-energy nuclear data
//!
//! Schema `3.0.0-ce` HDF5 bundle reader (`Hdf5BundleReader`), independent
//! ASCII Type-1 ACE reader (`AsciiAceReader`), bundle-vs-ACE
//! `PathCrossValidator`, URR probability tables, unionized macro cross-section
//! lookup, and analytic toy verification datasets.

// - modules section                                                                  - //

pub mod ace;
pub mod bundle;
pub mod error;
pub mod schema;
pub mod toy;
pub mod xs;
