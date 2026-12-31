// SPDX-License-Identifier: MIT

//! Radial MOX fuel-pin `TDMA` conduction, conservative liquid-sodium channels,
//! and Anderson-accelerated multiphysics coupling.
//!
//! Layers the thermal-hydraulics stack from verified `atome_nuclear_kernel::closures`
//! and `atome_nuclear_kernel::coolant_eos`: `eos` and `coolants` supply sodium, light-water,
//! helium, molten-salt, and liquid-lead EOS implementations; `materials` supplies
//! MOX/cladding/gap closures; `pin` solves 1D radial conduction; `channel`,
//! `subchannel`/`subchannel_graph`, and `two_phase` handle axial enthalpy, pressure drop,
//! and boiling correlations; `plant_loop` couples primary/secondary loops with ULOF natural
//! circulation; `feedback` and `core_mechanics` compute thermal-mechanical expansion,
//! bowing/contact pads, and reactivity feedback; and `coupling` drives steady/implicit
//! coupled solves.
//!
//! # Examples
//!
//! ```
//! use atome_data::{Kelvin, Pascal};
//! use atome_th::{CoolantEos, LeadEos, WaterEos};
//!
//! assert!(atome_th::NA_T_MELT_K < atome_th::NA_T_CP_MAX_K);
//! assert!(atome_th::NA_T_CP_MAX_K < atome_th::NA_T_CRIT_K);
//! assert!(WaterEos.density(Kelvin::new(573.15), Pascal::new(15.5e6))? > 700.0);
//! assert!(LeadEos.density(Kelvin::new(700.0), Pascal::new(1.0e5))? > 10_000.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub use atome_data::ThermalHydraulicsModel;
use atome_data::{JPerKg, Kelvin, Pascal};

pub mod channel;
pub mod coolants;
pub mod core_mechanics;
pub mod coupling;
pub mod eos;
pub mod error;
pub mod feedback;
pub mod materials;
pub mod pin;
pub mod plant_loop;
pub mod subchannel;
pub mod subchannel_graph;
pub mod two_phase;

pub use error::{Result as ThResult, ThError};

pub use channel::{
    ChannelEnergySolution, ChannelHydraulics, FlowSplitMode, GRAVITY_G0,
    channel_pressure_and_boiling, solve_channel_enthalpy, solve_core_flow_split,
};
pub use coolants::{
    FLIBE_T_MAX_K, FLIBE_T_MIN_K, HeliumEos, LeadEos, NAFZRF4_T_MAX_K, NAFZRF4_T_MIN_K,
    SaltComposition, SaltEos, WATER_MOLAR_MASS_KG_MOL, WaterEos,
};
pub use core_mechanics::{
    AssemblyBowInput, AssemblyBowResult, CoreMechanicsConfig, CoreMechanicsFeedback,
    CoreMechanicsState, PadContactState, evaluate_core_mechanics,
};
pub use coupling::{
    AndersonPicardConfig, AndersonPicardCoupler, ChannelKind, ChannelSpec, ClosureScales,
    CoreZoneChannelMap, CoupledSteadySolution, IwfLink, MultiChannelThModel,
    OrificeSchedule, PeakPinSummary, PicardIterRecord, ThModelConfig, ThSpatialMapper,
    ThSteadyProfile, ZoneChannelSpec, build_core_channels, check_th_boiling_limits,
    solve_paired_peak_pins, steady_energy_balance_rel_error,
};
pub use eos::{
    AVOGADRO_MOL_INV, NA_MOLAR_MASS_KG_MOL, NA_T_CP_MAX_K, NA_T_CRIT_K, NA_T_MELT_K,
    SodiumFinkLeibowitz,
};
pub use feedback::{
    AxialExpansionMode, ExpansionStrains, StructuralLagState, ThermalExpansionParams,
    alpha_304l_diagrid_k_inv, alpha_316ti_k_inv, diluted_fuel_density,
    diluted_solid_density, homogenized_sodium_density, integrated_strain_316ti,
};
pub use materials::{
    BundleGeometry, CLAD_316TI_RHO_KG_M3, CLAD_316TI_SOLIDUS_K, Clad316TiSpec, GapModel,
    MoxFuelSpec, NusseltModel, RossStouteParams, STEFAN_BOLTZMANN,
};
pub use pin::{
    PinGeometry, PinSolution, PinSolverConfig, RadialMesh, solve_pin_steady,
    solve_pin_steady_shell_sources, solve_pin_step, solve_pin_step_shell_sources,
};
pub use plant_loop::{
    N_PRIMARY_NODES, N_SECONDARY_NODES, PlantLoopConfig, PlantLoopSolver, PlantLoopState,
    PlantLoopStepResult, pump_coastdown_head_pa,
};
pub use subchannel::{
    SubchannelAssemblySolution, SubchannelAssemblySpec, SubchannelConfig,
    SubchannelThModel, compute_subchannel_flow_split, solve_subchannel_assembly_steady,
    solve_subchannel_assembly_step, solve_subchannel_assembly_step_with_prev_power,
};
pub use subchannel_graph::{
    SUB_KIND_CORNER, SUB_KIND_EDGE, SUB_KIND_INTERIOR, SubchannelGraph,
};
pub use two_phase::{
    ChenBoilingInput, SahaZuberInput, TwoPhaseFrictionInput, TwoPhaseMultiplierModel,
    W3ChfInput, chen_boiling_htc, compute_dnbr, drift_flux_void_fraction,
    equilibrium_quality, saha_zuber_nvg_quality, saha_zuber_subcooled_quality,
    thom_boiling_htc, two_phase_friction_multiplier, w3_chf_w_m2,
};

// - constants section                                                                - //

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-th";

// - traits section                                                                   - //

/// Thermophysical equation of state for single-phase liquid reactor coolants.
pub trait CoolantEos: Send + Sync {
    // required functions
    /// Returns bulk coolant temperature `[K]` from enthalpy `h` `[J/kg]` and pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `ThError` if pressure or enthalpy lies outside the single-phase correlation domain.
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError>;

    /// Returns specific enthalpy `[J/kg]` relative to `h(T_m) = 0` from `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if pressure or temperature lies outside the EOS domain.
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError>;

    /// Returns coolant mass density `[kg/m^3]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns coolant thermal conductivity `[W/(m*K)]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns dynamic viscosity `[Pa*s]` at `(t, p)`.
    ///
    /// # Errors
    /// Returns `ThError` if `t` or `p` lies outside the EOS domain.
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError>;

    /// Returns coolant saturation temperature `[K]` at pressure `p` `[Pa]`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` lies outside the saturation vapor-pressure domain.
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError>;
}

// - functions section                                                                - //

/// Cross-crate workspace wiring smoke helper.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
