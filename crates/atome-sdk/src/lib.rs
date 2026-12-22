// SPDX-License-Identifier: MIT

//! Reactor-family-agnostic public SDK facade for the Atome multiphysics solver stack.
//!
//! External reactor studies (in separate study repositories)
//! depend on `atome-sdk` as their sole entry point. Reactor-family physics live in
//! feature-gated crates re-exported here (currently [`sfr`] under `features = ["sfr"]`,
//! with future families such as `pwr`, `htgr`, or `msr` following the same pattern).

#[cfg(feature = "cuda")]
pub use atome_cuda;
pub use atome_data;
pub use atome_depletion;
pub use atome_io;
pub use atome_kernel;
pub use atome_mesh;
pub use atome_neutronics;
pub use atome_nuclear_kernel;
#[cfg(feature = "sfr")]
pub use atome_sfr as sfr;
pub use atome_th;
pub use atome_uq;
pub use atome_viz;

pub mod bepu;
pub mod error;
pub mod pipeline;

pub use bepu::{BepuDriver, WilksSummary};
pub use error::{Result, SdkError};
pub use pipeline::{BundleHandle, EigenRunConfig, EigenRunOutput, SolverSession};

/// Convenience prelude re-exporting reactor-family-agnostic SDK types.
pub mod prelude {
    pub use crate::atome_data::{
        CsrMatrixF64, DecayHeatMetadata, EscapeXsMetadata, MacroXsField, MacroXsState,
        Manifest, NuclearDataBundle, f64_order_key,
    };
    pub use crate::atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
    pub use crate::atome_neutronics::TransportMode;
    pub use crate::bepu::{BepuDriver, WilksSummary};
    pub use crate::error::{Result, SdkError};
    pub use crate::pipeline::{
        BundleHandle, EigenRunConfig, EigenRunOutput, SolverSession,
    };
}
