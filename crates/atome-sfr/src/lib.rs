// SPDX-License-Identifier: MIT

//! Sodium-cooled Fast Reactor (`SFR`) family crate for the Atome solver stack.
//!
//! Houses SFR-specific core specifications, multi-segment axial stacks (supporting
//! heterogeneous axial-blanket and sodium-plenum core designs), liquid-sodium
//! thermal-hydraulic closures, safety-margin evaluators, and rod-worth / S-curve
//! pipelines while leaving lower solver crates reactor-family-agnostic.
//!
//! # Examples
//!
//! ```
//! let limits = atome_sfr::SfrSafetyLimits::default();
//! assert!(limits.min_boiling_margin_k > 0.0);
//! ```

#[cfg(feature = "cuda")]
pub use atome_cuda;
pub use atome_data;
pub use atome_depletion;
pub use atome_io;
pub use atome_kernel;
pub use atome_mesh;
pub use atome_neutronics;
pub use atome_nuclear_kernel;
pub use atome_th;
pub use atome_uq;
pub use atome_viz;

pub mod error;
pub mod model;
pub mod pipeline;
pub mod th;

pub use error::{Result, SfrError};
pub use model::{
    AxialSegmentSpec, AxialStackSpec, ControlBankSpec, SfrCoreSpec, SfrThClosureSpec,
    load_sfr_core_map,
};
pub use pipeline::{
    RodWorthResult, SCurvePoint, SfrEigenConfig, SfrEigenOutput, SfrPipeline,
};
pub use th::{SfrSafetyLimits, SfrSafetyMargins, evaluate_sfr_safety_margins};

// - prelude section                                                                  - //

/// Convenience prelude re-exporting SFR family models, closures, and pipeline types.
pub mod prelude {
    pub use crate::atome_data::{
        AssemblyEntry, AssemblyZone, ControlRodBank, CoreMap, CsrMatrixF64,
        DecayHeatMetadata, EscapeXsMetadata, MacroXsField, MacroXsState, Manifest,
        NuclearDataBundle, f64_order_key,
    };
    pub use crate::atome_mesh::{BoundaryCond, HexSubdivision};
    pub use crate::atome_neutronics::TransportMode;
    pub use crate::error::{Result, SfrError};
    pub use crate::model::{
        AxialSegmentSpec, AxialStackSpec, ControlBankSpec, SfrCoreSpec, SfrThClosureSpec,
        load_sfr_core_map,
    };
    pub use crate::pipeline::{
        RodWorthResult, SCurvePoint, SfrEigenConfig, SfrEigenOutput, SfrPipeline,
    };
    pub use crate::th::{
        BundleGeometry, Clad316TiSpec, CoreZoneChannelMap, GapModel, MoxFuelSpec,
        MultiChannelThModel, NusseltModel, OrificeSchedule, PinGeometry, SfrSafetyLimits,
        SfrSafetyMargins, SodiumFinkLeibowitz, SubchannelGraph, ThModelConfig,
        ThermalExpansionParams, ZoneChannelSpec, build_core_channels,
        evaluate_sfr_safety_margins,
    };
}
