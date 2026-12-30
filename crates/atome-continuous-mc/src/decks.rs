// SPDX-License-Identifier: MIT

//! # Benchmark deck registry & Tier 1 ICSBEP builders
//!
//! Every deck references a geometry model, material map, nuclear data
//! bundle, tally requests, and its acceptance gate in
//! `doc/VALIDATION-THRESHOLDS.md`.
//!
//! ## Tiers (Paper 3 pre-registration)
//!
//! - Tier 1: ICSBEP fast-spectrum criticality (code-to-experiment
//!   anchor — never replaced; see `doc/VALIDATION-THRESHOLDS.md`). Typed
//!   [`DeckSpec`] metadata and runnable offline spherical builders
//!   ([`build_tier1_sphere_model`] and
//!   [`build_tier1_sphere_model_with_tables`]) are ready to plug in
//!   external `JEFF-3.3` HDF5 bundles.
//! - Tier 2: Superphénix 9-state campaign (7 hom + 2 het).
//! - Tier 3: 14.1 `MeV` D-T fusion breeding blankets.

use crate::data::error::McDataError;
use crate::data::schema::{DOPPLER_MIN_K, ReactionChannel, TemperatureTable};
use crate::data::xs::Material;
use crate::transport::eigenvalue::FissionModel;
use crate::transport::error::McTransportError;
use crate::transport::history::{RunConfig, TransportContext};
use crate::transport::source::SourceDist;
use crate::transport::woodcock::RegionMap;
use atome_mc_adapter::lattice::LatticeQuery;
use atome_mc_kernel::geometry::{Geometry, HexLattice, Point};
use thiserror::Error;

// - error section                                                                    - //

/// Errors returned by benchmark deck lookup and model builders.
#[derive(Debug, Error)]
pub enum DeckError {
    /// Requested deck identifier is not registered or unsupported for this builder.
    #[error("unknown deck: {0}")]
    UnknownDeck(String),
    /// A required nuclide (or its temperature table) is absent from the bundle.
    #[error("bundle missing required nuclide '{nuclide}' for deck '{deck}'")]
    MissingNuclide {
        /// Deck identifier requesting the nuclide.
        deck: String,
        /// Missing nuclide name.
        nuclide: String,
    },
    /// Nuclear-data schema or bundle error.
    #[error(transparent)]
    Data(#[from] McDataError),
    /// Transport configuration or eigenvalue model error.
    #[error(transparent)]
    Transport(#[from] McTransportError),
    /// Invalid deck configuration, geometry, or material count.
    #[error("invalid deck configuration: {0}")]
    InvalidConfig(String),
}

// - structures and enumerations section                                              - //

/// One benchmark deck summary entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deck {
    /// Deck identifier (CLI `--deck` value).
    pub id: &'static str,
    /// Validation tier (1 = ICSBEP, 2 = Superphénix, 3 = fusion).
    pub tier: u32,
    /// Short description.
    pub description: &'static str,
}

/// Geometry specification for a Tier 1 ICSBEP fast-critical assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tier1GeometrySpec {
    /// Bare homogeneous sphere centered at the origin.
    BareSphere {
        /// Core outer radius (cm).
        radius_cm: f64,
    },
    /// Concentric two-region reflected sphere centered at the origin.
    ReflectedSphere {
        /// Fissile core outer radius (cm).
        core_radius_cm: f64,
        /// Outer reflector radius (cm).
        outer_radius_cm: f64,
    },
    /// Equivalent homogeneous cylindrical fast critical assembly.
    CylinderAssembly {
        /// Equivalent core radius (cm).
        radius_cm: f64,
        /// Equivalent core half-height (cm).
        half_height_cm: f64,
    },
}

/// Typed specification for a Tier 1 ICSBEP fast-critical benchmark deck.
#[derive(Debug, Clone, PartialEq)]
pub struct DeckSpec {
    /// Deck identifier matching [`Deck::id`].
    pub id: &'static str,
    /// ICSBEP / `IRPhEP` evaluation identifier (e.g. `"PU-MET-FAST-001"`).
    pub icsbep_id: &'static str,
    /// Validation tier (`1` for ICSBEP fast criticality).
    pub tier: u32,
    /// Short human-readable benchmark description.
    pub description: &'static str,
    /// Benchmark geometry dimensions.
    pub geometry: Tier1GeometrySpec,
    /// Evaluated experimental benchmark `k_eff`.
    pub k_eff_exp: f64,
    /// 1-sigma experimental evaluation uncertainty on `k_eff_exp`.
    pub sigma_exp: f64,
    /// Code-to-code acceptance gate in pcm (`doc/VALIDATION-THRESHOLDS.md`).
    pub code_to_code_gate_pcm: f64,
    /// Nominal benchmark temperature (K) for Doppler-broadened CE bundles.
    pub temperature_k: f64,
    /// Nuclide set required when plugging in an external `JEFF-3.3` bundle.
    pub required_nuclides: &'static [&'static str],
    /// Prompt fission neutron yield `nu` for offline toy-xs baseline runs.
    pub toy_fission_nu: f64,
}

/// Runnable benchmark model assembled from a Tier 1 spherical [`DeckSpec`].
///
/// Carries authentic ICSBEP benchmark geometry (plus [`RegionMap`] for
/// two-region reflected spheres such as `icbep-flattop`) paired with either
/// external nuclear-data tables (`is_toy_xs == false`) or an explicit
/// `[toy-xs offline baseline]` fast-fissile data set (`is_toy_xs == true`).
#[derive(Debug, Clone)]
pub struct Tier1SphereModel {
    /// Source benchmark specification.
    pub spec: &'static DeckSpec,
    /// Transport context (geometry, materials, tables, source, run config).
    pub transport: TransportContext,
    /// Optional multi-region partition (`Some` for reflected spheres).
    pub regions: Option<RegionMap>,
    /// Fission model paired with the benchmark transport context.
    pub fission: FissionModel,
    /// `true` when constructed with fictitious offline toy cross sections.
    pub is_toy_xs: bool,
}

/// Modeling fidelity for a Tier 2 Superphénix state (`MC-6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpxModelKind {
    /// 3D macro-zone homogeneous fast core + blanket + reflector.
    Homogeneous3D,
    /// 1D radial-equivalent homogeneous core + blanket + reflector.
    Homogeneous1D,
    /// 3D hybrid macro-surface core with heterogeneous pin-lattice Woodcock zone.
    Heterogeneous3D,
}

/// Control-rod insertion configuration for a Tier 2 Superphénix state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpxRodState {
    /// All control rods withdrawn (ARO).
    AllRodsOut,
    /// All control rods inserted (ARI, B4C absorber worth state).
    AllRodsIn,
}

/// Superphénix macro-zone and pin-lattice dimensions (cm).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpxZoneGeometry {
    /// Inner core (low-Pu MOX) outer radius (cm).
    pub inner_core_radius_cm: f64,
    /// Outer core (high-Pu MOX) outer radius (cm).
    pub outer_core_radius_cm: f64,
    /// Radial fertile UO2 blanket outer radius (cm).
    pub blanket_radius_cm: f64,
    /// Radial sodium/steel reflector outer radius (cm).
    pub reflector_radius_cm: f64,
    /// Active fissile core height (cm).
    pub active_height_cm: f64,
    /// Hexagonal subassembly flat-to-flat pitch (cm).
    pub assembly_pitch_cm: f64,
    /// Number of hexagonal pin rings in the Woodcock pin-lattice zone.
    pub pin_rings: u32,
    /// Fuel-pin lattice flat-to-flat pitch (cm).
    pub pin_pitch_cm: f64,
    /// Fuel-pellet outer radius (cm).
    pub fuel_pin_radius_cm: f64,
    /// Steel cladding outer radius (cm).
    pub clad_outer_radius_cm: f64,
}

/// Typed specification for one of the 9 Tier 2 Superphénix states (`7` hom + `2` het).
#[derive(Debug, Clone, PartialEq)]
pub struct Tier2SpxSpec {
    /// Deck identifier matching [`Deck::id`].
    pub id: &'static str,
    /// Validation tier (`2` for Superphénix).
    pub tier: u32,
    /// Short human-readable state description.
    pub description: &'static str,
    /// Homogeneous vs. hybrid heterogeneous pin-lattice fidelity.
    pub model_kind: SpxModelKind,
    /// Control-rod state (ARO or ARI).
    pub rod_state: SpxRodState,
    /// `true` when sodium coolant is voided from the active core.
    pub sodium_voided: bool,
    /// Fuel Doppler temperature (K).
    pub fuel_temperature_k: f64,
    /// Sodium coolant / structural temperature (K).
    pub coolant_temperature_k: f64,
    /// Core macro-zone and heterogeneous pin-lattice geometry parameters.
    pub geometry: SpxZoneGeometry,
    /// Code-to-code acceptance gate in pcm (`doc/VALIDATION-THRESHOLDS.md`).
    pub code_to_code_gate_pcm: f64,
    /// Required nuclide set when plugging in external `JEFF-3.3` HDF5 bundles.
    pub required_nuclides: &'static [&'static str],
    /// Prompt fission yield `nu` for offline synthetic smoke runs.
    pub toy_fission_nu: f64,
}

/// Typed specification for a Tier 3 `14.06 MeV` D-T fusion breeding blanket deck.
#[derive(Debug, Clone, PartialEq)]
pub struct Tier3FusionSpec {
    /// Deck identifier matching [`Deck::id`].
    pub id: &'static str,
    /// Validation tier (`3` for D-T fusion blankets).
    pub tier: u32,
    /// Short human-readable blanket description.
    pub description: &'static str,
    /// Concentric spherical radii `[plasma_cavity, w_armor, blanket, shield]` (cm).
    pub radii_cm: [f64; 4],
    /// Source neutron energy (eV, nominal `14.06 MeV`).
    pub source_energy_ev: f64,
    /// Acceptance gate on total tritium breeding ratio (`|ΔTBR|`).
    pub tbr_gate: f64,
    /// Acceptance gate on nuclear heating relative difference (`%`).
    pub heating_gate_pct: f64,
    /// Required nuclides for a real `Schema 3.0.0-ce` `JEFF-4.0` / `JEFF-3.3` bundle.
    pub required_nuclides: &'static [&'static str],
}

/// Runnable Tier 3 D-T fusion breeding blanket model (`fusion-dt-lipb`,
/// `fusion-dt-ceramic`).
#[derive(Debug, Clone)]
pub struct Tier3FusionModel {
    /// Source fusion blanket specification.
    pub spec: &'static Tier3FusionSpec,
    /// Transport context (`[void_cavity, w_armor, blanket, eurofer_shield]`).
    pub transport: TransportContext,
    /// Four-region concentric spherical partition.
    pub regions: RegionMap,
    /// Blanket zone index (`2`) scored for `TBR` and `KERMA` heating.
    pub blanket_cell: u32,
    /// `true` when constructed with synthetic offline cross sections.
    pub is_toy_xs: bool,
}

/// Heterogeneous hexagonal fuel-pin lattice tracked by Woodcock delta-tracking
/// inside the macro-surface core envelope (`spx-cmp-het`, `spx-cmp-het-ari`).
#[derive(Debug, Clone)]
pub struct SpxWoodcockPinZone {
    /// Pointy-top hexagonal pin lattice (`atome-mc-kernel::geometry::HexLattice`).
    pub lattice: HexLattice,
    /// Fuel-pellet radius inside each hexagonal pin cell (cm).
    pub fuel_pin_radius_cm: f64,
    /// Cladding outer radius inside each hexagonal pin cell (cm).
    pub clad_outer_radius_cm: f64,
    /// Material index assigned to fuel pellets.
    pub fuel_material_id: u32,
    /// Material index assigned to stainless-steel cladding.
    pub clad_material_id: u32,
    /// Material index assigned to interstitial sodium coolant (or voided gas).
    pub coolant_material_id: u32,
}

impl SpxWoodcockPinZone {
    /// Resolves the local material ID (`fuel`, `clad`, or `coolant`) at `p`
    /// inside the heterogeneous hexagonal pin lattice, or `None` outside.
    #[must_use]
    pub fn locate_pin_material(&self, p: &Point) -> Option<u32> {
        let (ring, sector) = self.lattice.locate(p)?;
        let center = self.lattice.center(ring, sector)?;
        let dx = p.x - center.x;
        let dy = p.y - center.y;
        let r2 = dx * dx + dy * dy;
        let fuel_r2 = self.fuel_pin_radius_cm * self.fuel_pin_radius_cm;
        let clad_r2 = self.clad_outer_radius_cm * self.clad_outer_radius_cm;
        if r2 <= fuel_r2 {
            Some(self.fuel_material_id)
        } else if r2 <= clad_r2 {
            Some(self.clad_material_id)
        } else {
            Some(self.coolant_material_id)
        }
    }
}

/// Runnable hybrid macro-surface + optional Woodcock pin-lattice model for a
/// Tier 2 Superphénix state (`MC-6`), ready for external `JEFF-3.3` tables.
#[derive(Debug, Clone)]
pub struct Tier2SpxModel {
    /// Source Superphénix state specification.
    pub spec: &'static Tier2SpxSpec,
    /// Macro-surface transport context (inner/outer core, blanket, reflector).
    pub transport: TransportContext,
    /// Four-region concentric macro-zone partition `[IC, OC, blanket, reflector]`.
    pub macro_regions: RegionMap,
    /// Optional hexagonal Woodcock pin-lattice zone (`Some` for heterogeneous states).
    pub woodcock_pin_zone: Option<SpxWoodcockPinZone>,
    /// Fission model paired with the state's transport context.
    pub fission: FissionModel,
    /// `true` when constructed with synthetic offline cross sections.
    pub is_toy_xs: bool,
}

// - registry constants section                                                       - //

/// All registered decks (Tier 1/2/3 per `doc/VALIDATION-THRESHOLDS.md`).
pub const DECKS: &[Deck] = &[
    Deck {
        id: "icbep-jezebel",
        tier: 1,
        description: "Jezebel Pu-239 sphere",
    },
    Deck {
        id: "icbep-godiva",
        tier: 1,
        description: "Godiva U-235 sphere",
    },
    Deck {
        id: "icbep-flattop",
        tier: 1,
        description: "Flattop Pu/U reflected",
    },
    Deck {
        id: "icbep-zppr",
        tier: 1,
        description: "ZPPR fast critical assembly",
    },
    Deck {
        id: "spx-cmp",
        tier: 2,
        description: "SPX comparable hom nominal",
    },
    Deck {
        id: "spx-c1d",
        tier: 2,
        description: "SPX 1D hom model",
    },
    Deck {
        id: "spx-nominal",
        tier: 2,
        description: "SPX nominal hom state",
    },
    Deck {
        id: "spx-cmp-void",
        tier: 2,
        description: "SPX sodium-voided state",
    },
    Deck {
        id: "spx-cmp-ari",
        tier: 2,
        description: "SPX control-rod state (ARI)",
    },
    Deck {
        id: "spx-cmp-dop600",
        tier: 2,
        description: "SPX Doppler 600 K state",
    },
    Deck {
        id: "spx-cmp-dop2500",
        tier: 2,
        description: "SPX Doppler 2500 K state",
    },
    Deck {
        id: "spx-cmp-het",
        tier: 2,
        description: "SPX heterogeneous (ARO)",
    },
    Deck {
        id: "spx-cmp-het-ari",
        tier: 2,
        description: "SPX het rod state (ARI)",
    },
    Deck {
        id: "fusion-dt-lipb",
        tier: 3,
        description: "D-T LiPb breeding blanket",
    },
    Deck {
        id: "fusion-dt-ceramic",
        tier: 3,
        description: "D-T ceramic blanket",
    },
];

/// Typed Tier 1 ICSBEP fast-critical benchmark specifications.
///
/// Experimental `k_eff ± sigma_exp` and core/reflector dimensions follow the
/// ICSBEP / `IRPhEP` benchmark evaluations (`PU-MET-FAST-001`,
/// `HEU-MET-FAST-001`, `PU-MET-FAST-006`, `ZPPR-LMFR-EXP-002`).
pub const TIER1_SPECS: &[DeckSpec] = &[
    DeckSpec {
        id: "icbep-jezebel",
        icsbep_id: "PU-MET-FAST-001",
        tier: 1,
        description: "Jezebel bare delta-phase Pu-239 sphere",
        geometry: Tier1GeometrySpec::BareSphere { radius_cm: 6.3849 },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0020,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["Pu-239", "Pu-240", "Pu-241", "Ga-69", "Ga-71"],
        toy_fission_nu: 3.17,
    },
    DeckSpec {
        id: "icbep-godiva",
        icsbep_id: "HEU-MET-FAST-001",
        tier: 1,
        description: "Godiva bare highly-enriched U-235 sphere",
        geometry: Tier1GeometrySpec::BareSphere { radius_cm: 8.7407 },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0010,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["U-235", "U-238", "U-234"],
        toy_fission_nu: 2.60,
    },
    DeckSpec {
        id: "icbep-flattop",
        icsbep_id: "PU-MET-FAST-006",
        tier: 1,
        description: "Flattop-Pu Pu-239 core reflected by natural uranium",
        geometry: Tier1GeometrySpec::ReflectedSphere {
            core_radius_cm: 4.5332,
            outer_radius_cm: 24.142,
        },
        k_eff_exp: 1.0000,
        sigma_exp: 0.0030,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &[
            "Pu-239", "Pu-240", "Pu-241", "Ga-69", "Ga-71", "U-238", "U-235",
        ],
        toy_fission_nu: 3.17,
    },
    DeckSpec {
        id: "icbep-zppr",
        icsbep_id: "ZPPR-LMFR-EXP-002",
        tier: 1,
        description: "ZPPR fast MOX/sodium critical assembly",
        geometry: Tier1GeometrySpec::CylinderAssembly {
            radius_cm: 90.0,
            half_height_cm: 45.78,
        },
        k_eff_exp: 1.0011,
        sigma_exp: 0.0012,
        code_to_code_gate_pcm: 10.0,
        temperature_k: DOPPLER_MIN_K,
        required_nuclides: &["Pu-239", "Pu-240", "U-238", "Na-23", "Fe-56", "O-16"],
        toy_fission_nu: 2.95,
    },
];

/// Fast-spectrum mono-energetic source energy (eV) used for offline toy-xs
/// Tier 1 sphere baseline runs.
const TOY_FAST_ENERGY_EV: f64 = 2.0e6;

/// Canonical Superphénix core macro-zone and pin-lattice dimensions (cm).
const SPX_BASE_GEOMETRY: SpxZoneGeometry = SpxZoneGeometry {
    inner_core_radius_cm: 129.0,
    outer_core_radius_cm: 184.0,
    blanket_radius_cm: 229.0,
    reflector_radius_cm: 274.0,
    active_height_cm: 100.0,
    assembly_pitch_cm: 17.9,
    pin_rings: 9,
    pin_pitch_cm: 0.98,
    fuel_pin_radius_cm: 0.357,
    clad_outer_radius_cm: 0.425,
};

/// Canonical Superphénix MOX / sodium / steel / B4C nuclide set for `JEFF-3.3`.
const SPX_NUCLIDES_ARO: &[&str] = &[
    "Pu-239", "Pu-240", "Pu-241", "U-238", "U-235", "O-16", "Na-23", "Fe-56", "Cr-52",
    "Ni-58",
];

/// Superphénix nuclide set including `B-10`/`B-11`/`C-nat` control-rod absorber.
const SPX_NUCLIDES_ARI: &[&str] = &[
    "Pu-239", "Pu-240", "Pu-241", "U-238", "U-235", "O-16", "Na-23", "Fe-56", "Cr-52",
    "Ni-58", "B-10", "B-11", "C-12",
];

/// Typed specifications for all 9 Tier 2 Superphénix states (`7` hom + `2` het).
pub const TIER2_SPX_SPECS: &[Tier2SpxSpec] = &[
    Tier2SpxSpec {
        id: "spx-cmp",
        tier: 2,
        description: "SPX comparable 3D homogeneous nominal state (ARO)",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-c1d",
        tier: 2,
        description: "SPX 1D radial-equivalent homogeneous model",
        model_kind: SpxModelKind::Homogeneous1D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-nominal",
        tier: 2,
        description: "SPX full-power nominal homogeneous state",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-cmp-void",
        tier: 2,
        description: "SPX core sodium-voided homogeneous state",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: true,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.95,
    },
    Tier2SpxSpec {
        id: "spx-cmp-ari",
        tier: 2,
        description: "SPX homogeneous control-rod inserted state (ARI)",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsIn,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARI,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-cmp-dop600",
        tier: 2,
        description: "SPX homogeneous isothermal Doppler 600 K state",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 600.0,
        coolant_temperature_k: 600.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-cmp-dop2500",
        tier: 2,
        description: "SPX homogeneous hot-fuel Doppler 2500 K state",
        model_kind: SpxModelKind::Homogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 2_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-cmp-het",
        tier: 2,
        description: "SPX 3D hybrid heterogeneous pin-lattice state (ARO)",
        model_kind: SpxModelKind::Heterogeneous3D,
        rod_state: SpxRodState::AllRodsOut,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARO,
        toy_fission_nu: 2.93,
    },
    Tier2SpxSpec {
        id: "spx-cmp-het-ari",
        tier: 2,
        description: "SPX 3D hybrid heterogeneous control-rod state (ARI)",
        model_kind: SpxModelKind::Heterogeneous3D,
        rod_state: SpxRodState::AllRodsIn,
        sodium_voided: false,
        fuel_temperature_k: 1_500.0,
        coolant_temperature_k: 740.0,
        geometry: SPX_BASE_GEOMETRY,
        code_to_code_gate_pcm: 10.0,
        required_nuclides: SPX_NUCLIDES_ARI,
        toy_fission_nu: 2.93,
    },
];

/// Typed specifications for both Tier 3 `14.06 MeV` D-T fusion blankets.
pub const TIER3_FUSION_SPECS: &[Tier3FusionSpec] = &[
    Tier3FusionSpec {
        id: "fusion-dt-lipb",
        tier: 3,
        description: "D-T Pb-17Li breeding blanket (W armor + Eurofer-97 shield)",
        radii_cm: [200.0, 202.0, 272.0, 302.0],
        source_energy_ev: crate::transport::fusion::DT_FUSION_ENERGY_EV,
        tbr_gate: 0.002,
        heating_gate_pct: 0.5,
        required_nuclides: &["W-184", "Pb-208", "Li-6", "Li-7", "Fe-56", "Cr-52"],
    },
    Tier3FusionSpec {
        id: "fusion-dt-ceramic",
        tier: 3,
        description: "D-T Li4SiO4/Be ceramic breeding blanket (W armor + Eurofer-97)",
        radii_cm: [200.0, 202.0, 262.0, 292.0],
        source_energy_ev: crate::transport::fusion::DT_FUSION_ENERGY_EV,
        tbr_gate: 0.002,
        heating_gate_pct: 0.5,
        required_nuclides: &["W-184", "Li-6", "Li-7", "Be-9", "O-16", "Fe-56", "Cr-52"],
    },
];

// - lookup functions section                                                         - //

/// Returns the deck with the given identifier, if registered.
///
/// ```
/// use atome_continuous_mc::decks;
///
/// let jezebel = decks::deck("icbep-jezebel");
/// assert_eq!(jezebel.map(|d| d.tier), Some(1));
/// assert_eq!(decks::deck("unknown"), None);
/// ```
#[must_use = "the deck lookup result should be checked"]
pub fn deck(id: &str) -> Option<&'static Deck> {
    DECKS.iter().find(|d| d.id == id)
}

/// Returns the typed Tier 1 [`DeckSpec`] for `id`, if it is a Tier 1 ICSBEP
/// benchmark deck.
///
/// ```
/// use atome_continuous_mc::decks::{Tier1GeometrySpec, tier1_spec};
///
/// let spec = tier1_spec("icbep-jezebel");
/// assert_eq!(spec.map(|s| s.icsbep_id), Some("PU-MET-FAST-001"));
/// assert_eq!(
///     spec.map(|s| s.geometry),
///     Some(Tier1GeometrySpec::BareSphere { radius_cm: 6.3849 })
/// );
/// ```
#[must_use = "the Tier 1 deck specification should be checked"]
pub fn tier1_spec(id: &str) -> Option<&'static DeckSpec> {
    TIER1_SPECS.iter().find(|spec| spec.id == id)
}

/// Returns all typed Tier 1 ICSBEP benchmark specifications.
#[must_use = "the Tier 1 specifications are meant to be inspected"]
pub fn tier1_specs() -> &'static [DeckSpec] {
    TIER1_SPECS
}

/// Returns the typed Tier 2 Superphénix [`Tier2SpxSpec`] for `id`, if any.
#[must_use = "the Tier 2 Superphenix specification should be checked"]
pub fn tier2_spx_spec(id: &str) -> Option<&'static Tier2SpxSpec> {
    TIER2_SPX_SPECS.iter().find(|spec| spec.id == id)
}

/// Returns all 9 typed Tier 2 Superphénix specifications (`7` hom + `2` het).
#[must_use = "the Tier 2 specifications are meant to be inspected"]
pub fn tier2_spx_specs() -> &'static [Tier2SpxSpec] {
    TIER2_SPX_SPECS
}

/// Returns the typed Tier 3 [`Tier3FusionSpec`] for `id`, if any.
#[must_use = "the Tier 3 fusion specification should be checked"]
pub fn tier3_fusion_spec(id: &str) -> Option<&'static Tier3FusionSpec> {
    TIER3_FUSION_SPECS.iter().find(|spec| spec.id == id)
}

/// Returns both typed Tier 3 D-T fusion blanket specifications.
#[must_use = "the Tier 3 specifications are meant to be inspected"]
pub fn tier3_fusion_specs() -> &'static [Tier3FusionSpec] {
    TIER3_FUSION_SPECS
}

/// Number of registered decks.
#[must_use = "the deck count is meant to be displayed or checked"]
pub fn deck_count() -> usize {
    DECKS.len()
}

/// All registered decks, in registration order.
#[must_use = "the deck list is meant to be displayed or checked"]
pub fn all() -> &'static [Deck] {
    DECKS
}

// - model builders section                                                           - //

/// Builds a fictitious constant one-group fast-fissile toy table for offline
/// smoke baselines (NOT nuclear data and NOT JEFF-3.3 qualification).
fn toy_fast_table(
    sigma_t: f64,
    sigma_s: f64,
    sigma_f: Option<f64>,
    sigma_c: f64,
) -> Result<TemperatureTable, DeckError> {
    let mut reactions = vec![
        ReactionChannel {
            mt: 1,
            values: vec![sigma_t; 3],
            secondary: None,
        },
        ReactionChannel {
            mt: 2,
            values: vec![sigma_s; 3],
            secondary: None,
        },
        ReactionChannel {
            mt: 102,
            values: vec![sigma_c; 3],
            secondary: None,
        },
    ];
    if let Some(sf) = sigma_f {
        reactions.push(ReactionChannel {
            mt: 18,
            values: vec![sf; 3],
            secondary: None,
        });
    }
    TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e5, TOY_FAST_ENERGY_EV, 2.0e7],
        reactions,
        vec![],
    )
    .map_err(DeckError::Data)
}

/// Builds a runnable Tier 1 spherical benchmark model using caller-supplied
/// nuclear-data tables and materials (e.g., loaded from an external `JEFF-3.3`
/// HDF5 bundle), paired with the authentic ICSBEP sphere geometry.
///
/// For bare spheres (`icbep-jezebel`, `icbep-godiva`), expects `1` material.
/// For reflected spheres (`icbep-flattop`), expects `2` materials
/// (`[core, reflector]`) and populates `regions` via
/// [`RegionMap::concentric_spheres`].
///
/// ```
/// use atome_continuous_mc::decks::build_tier1_sphere_model_with_tables;
/// use atome_continuous_mc::data::toy;
/// use atome_continuous_mc::transport::eigenvalue::FissionModel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let table = toy::fissile_table()?;
/// let mat = toy::fissile_material();
/// let fission = FissionModel::new(3.17, toy::TOY_SOURCE_ENERGY)?;
/// let model = build_tier1_sphere_model_with_tables(
///     "icbep-jezebel",
///     vec![table],
///     vec![mat],
///     fission,
///     256,
///     42,
/// )?;
/// assert!(!model.is_toy_xs);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is unknown, does not have a
/// spherical geometry (`icbep-zppr`), `histories_per_batch` is zero, or the
/// material count does not match the benchmark's region count.
pub fn build_tier1_sphere_model_with_tables(
    deck_id: &str,
    tables: Vec<TemperatureTable>,
    materials: Vec<Material>,
    fission: FissionModel,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier1SphereModel, DeckError> {
    if histories_per_batch == 0 {
        return Err(DeckError::InvalidConfig(
            "histories_per_batch must be positive".into(),
        ));
    }
    let spec = tier1_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 1 ICSBEP: {deck_id}")))?;
    let (geometry, regions, expected_materials) = match spec.geometry {
        Tier1GeometrySpec::BareSphere { radius_cm } => {
            let geo = Geometry::sphere(radius_cm)
                .map_err(|err| DeckError::InvalidConfig(format!("geometry: {err}")))?;
            (geo, None, 1_usize)
        }
        Tier1GeometrySpec::ReflectedSphere {
            core_radius_cm,
            outer_radius_cm,
        } => {
            let (geo, reg) =
                RegionMap::concentric_spheres(&[core_radius_cm, outer_radius_cm])
                    .map_err(|err| {
                        DeckError::InvalidConfig(format!("reflected geometry: {err}"))
                    })?;
            (geo, Some(reg), 2_usize)
        }
        Tier1GeometrySpec::CylinderAssembly { .. } => {
            return Err(DeckError::InvalidConfig(format!(
                "{deck_id} ({}) uses cylindrical assembly geometry, \
                 not a Tier 1 sphere model",
                spec.icsbep_id
            )));
        }
    };
    if materials.len() != expected_materials {
        return Err(DeckError::InvalidConfig(format!(
            "{deck_id} requires {expected_materials} material(s), got {}",
            materials.len()
        )));
    }
    let transport = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: fission.secondary_energy(),
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed,
        },
    };
    Ok(Tier1SphereModel {
        spec,
        transport,
        regions,
        fission,
        is_toy_xs: false,
    })
}

/// Builds a runnable offline `[toy-xs offline baseline]` model for a Tier 1
/// spherical ICSBEP benchmark (`icbep-jezebel`, `icbep-godiva`, or
/// `icbep-flattop`).
///
/// The geometry uses the exact ICSBEP benchmark radii, while cross sections
/// are fictitious fast-metal toy constants (`is_toy_xs = true`) strictly for
/// offline smoke verification until external `JEFF-3.3` HDF5 bundles are
/// supplied via [`build_tier1_sphere_model_with_tables`].
///
/// ```
/// use atome_continuous_mc::decks::{DeckError, build_tier1_sphere_model};
/// use atome_mc_kernel::geometry::Point;
///
/// # fn main() -> Result<(), DeckError> {
/// let model = build_tier1_sphere_model("icbep-jezebel", 500, 42)?;
/// assert!(model.is_toy_xs);
/// assert_eq!(model.spec.icsbep_id, "PU-MET-FAST-001");
/// assert_eq!(
///     model.transport.geometry.locate(&Point::new(6.0, 0.0, 0.0)),
///     Some(0)
/// );
/// assert_eq!(
///     model.transport.geometry.locate(&Point::new(7.0, 0.0, 0.0)),
///     None
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is not a Tier 1 sphere deck or
/// `histories_per_batch` is zero.
pub fn build_tier1_sphere_model(
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier1SphereModel, DeckError> {
    let spec = tier1_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 1 ICSBEP: {deck_id}")))?;
    let (tables, materials) = match deck_id {
        "icbep-jezebel" => {
            // Fictitious Pu-239-scale fast-metal toy table (atom density ~0.037).
            let table = toy_fast_table(7.30, 5.20, Some(1.85), 0.25)?;
            let mat = Material {
                id: 0,
                nuclides: vec![(0, 0.037_05)],
            };
            (vec![table], vec![mat])
        }
        "icbep-godiva" => {
            // Fictitious HEU U-235-scale fast-metal toy table (atom density ~0.048).
            let table = toy_fast_table(6.80, 5.30, Some(1.25), 0.25)?;
            let mat = Material {
                id: 0,
                nuclides: vec![(0, 0.048_00)],
            };
            (vec![table], vec![mat])
        }
        "icbep-flattop" => {
            // Fictitious Pu-239 core + natural-U-scale fast reflector toy tables.
            let core_table = toy_fast_table(7.30, 5.20, Some(1.85), 0.25)?;
            let refl_table = toy_fast_table(7.10, 6.75, None, 0.35)?;
            let core_mat = Material {
                id: 0,
                nuclides: vec![(0, 0.037_05)],
            };
            let refl_mat = Material {
                id: 1,
                nuclides: vec![(1, 0.048_00)],
            };
            (vec![core_table, refl_table], vec![core_mat, refl_mat])
        }
        _ => {
            return Err(DeckError::InvalidConfig(format!(
                "{deck_id} ({}) uses cylindrical assembly geometry, \
                 not a Tier 1 sphere model",
                spec.icsbep_id
            )));
        }
    };
    let fission = FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?;
    let mut model = build_tier1_sphere_model_with_tables(
        deck_id,
        tables,
        materials,
        fission,
        histories_per_batch,
        seed,
    )?;
    model.is_toy_xs = true;
    Ok(model)
}

/// Builds a runnable Tier 2 Superphénix model using caller-supplied nuclear
/// data tables and materials (e.g., from an external `JEFF-3.3` HDF5 bundle).
///
/// Expects `4` macro-zone materials `[inner_core, outer_core, blanket,
/// reflector]` for homogeneous states, or `6` materials `[inner_core,
/// outer_core, blanket, reflector, clad, coolant]` for heterogeneous
/// pin-lattice states (`spx-cmp-het`, `spx-cmp-het-ari`).
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is not a Tier 2 Superphénix state,
/// `histories_per_batch == 0`, or the material count does not match.
pub fn build_tier2_spx_model_with_tables(
    deck_id: &str,
    tables: Vec<TemperatureTable>,
    materials: Vec<Material>,
    fission: FissionModel,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier2SpxModel, DeckError> {
    if histories_per_batch == 0 {
        return Err(DeckError::InvalidConfig(
            "histories_per_batch must be positive".into(),
        ));
    }
    let spec = tier2_spx_spec(deck_id).ok_or_else(|| {
        DeckError::UnknownDeck(format!("Tier 2 Superphenix: {deck_id}"))
    })?;
    let is_het = spec.model_kind == SpxModelKind::Heterogeneous3D;
    let expected_mats = if is_het { 6_usize } else { 4_usize };
    if materials.len() != expected_mats {
        return Err(DeckError::InvalidConfig(format!(
            "{deck_id} requires {expected_mats} material(s), got {}",
            materials.len()
        )));
    }
    let g = spec.geometry;
    let radii = [
        g.inner_core_radius_cm,
        g.outer_core_radius_cm,
        g.blanket_radius_cm,
        g.reflector_radius_cm,
    ];
    let (geometry, macro_regions) = RegionMap::concentric_spheres(&radii)
        .map_err(|err| DeckError::InvalidConfig(format!("SPX macro geometry: {err}")))?;
    let woodcock_pin_zone = if is_het {
        let lattice = HexLattice::new(g.pin_pitch_cm, g.pin_rings)
            .map_err(|err| DeckError::InvalidConfig(format!("SPX pin lattice: {err}")))?;
        Some(SpxWoodcockPinZone {
            lattice,
            fuel_pin_radius_cm: g.fuel_pin_radius_cm,
            clad_outer_radius_cm: g.clad_outer_radius_cm,
            fuel_material_id: 0,
            clad_material_id: 4,
            coolant_material_id: 5,
        })
    } else {
        None
    };
    let transport = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: fission.secondary_energy(),
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed,
        },
    };
    Ok(Tier2SpxModel {
        spec,
        transport,
        macro_regions,
        woodcock_pin_zone,
        fission,
        is_toy_xs: false,
    })
}

/// Builds an offline synthetic `[toy-xs offline baseline]` model for any of
/// the 9 Tier 2 Superphénix states (`7` homogeneous + `2` heterogeneous).
///
/// Reflects state-specific physical perturbations qualitatively (sodium void
/// reduction, ARI B4C capture increase, Doppler capture broadening at
/// 600/1500/2500 K, and heterogeneous pin-lattice material separation) while
/// keeping real `JEFF-3.3` tables plug-in ready via
/// [`build_tier2_spx_model_with_tables`].
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is unknown or
/// `histories_per_batch == 0`.
pub fn build_tier2_spx_model(
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier2SpxModel, DeckError> {
    let spec = tier2_spx_spec(deck_id).ok_or_else(|| {
        DeckError::UnknownDeck(format!("Tier 2 Superphenix: {deck_id}"))
    })?;
    let doppler_c_scale = (spec.fuel_temperature_k / 1_500.0).sqrt();
    let rod_capture_add = if spec.rod_state == SpxRodState::AllRodsIn {
        0.45
    } else {
        0.0
    };
    let na_scatter_scale = if spec.sodium_voided { 0.72 } else { 1.0 };

    // Synthetic fast-MOX inner/outer core, UO2 blanket, and steel/Na reflector.
    let ic_c = 0.85 * doppler_c_scale + rod_capture_add;
    let ic_s = 6.20 * na_scatter_scale;
    let ic_f = 1.45;
    let ic_table = toy_fast_table(ic_s + ic_f + ic_c, ic_s, Some(ic_f), ic_c)?;

    let oc_c = 0.80 * doppler_c_scale + 0.5 * rod_capture_add;
    let oc_s = 6.10 * na_scatter_scale;
    let oc_f = 1.85;
    let oc_table = toy_fast_table(oc_s + oc_f + oc_c, oc_s, Some(oc_f), oc_c)?;

    let bl_table = toy_fast_table(6.60, 5.95, Some(0.10), 0.55)?;
    let rf_table =
        toy_fast_table(5.40 * na_scatter_scale, 5.15 * na_scatter_scale, None, 0.25)?;

    let mut tables = vec![ic_table, oc_table, bl_table, rf_table];
    let mut materials = vec![
        Material {
            id: 0,
            nuclides: vec![(0, 0.022)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 0.022)],
        },
        Material {
            id: 2,
            nuclides: vec![(2, 0.024)],
        },
        Material {
            id: 3,
            nuclides: vec![(3, 0.025)],
        },
    ];
    if spec.model_kind == SpxModelKind::Heterogeneous3D {
        let clad_table = toy_fast_table(3.60, 3.45, None, 0.15)?;
        let na_density = if spec.sodium_voided { 0.000_5 } else { 0.022 };
        let cool_table = toy_fast_table(3.20, 3.18, None, 0.02)?;
        tables.push(clad_table);
        tables.push(cool_table);
        materials.push(Material {
            id: 4,
            nuclides: vec![(4, 0.080)],
        });
        materials.push(Material {
            id: 5,
            nuclides: vec![(5, na_density)],
        });
    }
    let fission = FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?;
    let mut model = build_tier2_spx_model_with_tables(
        deck_id,
        tables,
        materials,
        fission,
        histories_per_batch,
        seed,
    )?;
    model.is_toy_xs = true;
    Ok(model)
}

/// Builds a runnable Tier 3 D-T fusion breeding blanket model using
/// caller-supplied nuclear-data tables and 4 materials
/// `[void_cavity, w_armor, blanket, eurofer_shield]`.
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is unknown, `histories_per_batch == 0`,
/// or the material count is not `4`.
pub fn build_tier3_fusion_model_with_tables(
    deck_id: &str,
    tables: Vec<TemperatureTable>,
    materials: Vec<Material>,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier3FusionModel, DeckError> {
    if histories_per_batch == 0 {
        return Err(DeckError::InvalidConfig(
            "histories_per_batch must be positive".into(),
        ));
    }
    let spec = tier3_fusion_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 3 fusion: {deck_id}")))?;
    if materials.len() != 4 {
        return Err(DeckError::InvalidConfig(format!(
            "{deck_id} requires 4 material(s) [void, w, blanket, shield], got {}",
            materials.len()
        )));
    }
    let (geometry, regions) = RegionMap::concentric_spheres(&spec.radii_cm)
        .map_err(|err| DeckError::InvalidConfig(format!("fusion geometry: {err}")))?;
    let transport = TransportContext {
        geometry,
        materials,
        tables,
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: spec.source_energy_ev,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed,
        },
    };
    Ok(Tier3FusionModel {
        spec,
        transport,
        regions,
        blanket_cell: 2,
        is_toy_xs: false,
    })
}

/// Builds an offline synthetic `[toy-xs offline baseline]` Tier 3 D-T fusion
/// blanket model carrying `MT=105` (`Li-6(n,t)`), `MT=91` (`Li-7(n,n'alpha)t`),
/// and `MT=301` (KERMA heating) channels.
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is unknown or `histories_per_batch == 0`.
#[allow(
    clippy::too_many_lines,
    reason = "declarative 4-region fusion cross-section table setup"
)]
pub fn build_tier3_fusion_model(
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier3FusionModel, DeckError> {
    let _spec = tier3_fusion_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 3 fusion: {deck_id}")))?;
    let e_grid = vec![1.0e-3, 1.0e5, 2.0e7];
    let void_tbl = TemperatureTable::new(
        DOPPLER_MIN_K,
        e_grid.clone(),
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![0.0; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![0.0; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![0.0; 3],
                secondary: None,
            },
        ],
        vec![],
    )
    .map_err(DeckError::Data)?;
    let w_tbl = TemperatureTable::new(
        600.0,
        e_grid.clone(),
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![5.40; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![4.80; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![0.60; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 301,
                values: vec![0.05e6, 0.20e6, 1.20e6],
                secondary: None,
            },
        ],
        vec![],
    )
    .map_err(DeckError::Data)?;
    let (li6_t, li7_t, kerma) = if deck_id == "fusion-dt-lipb" {
        ([1.80, 0.90, 0.45], [0.0, 0.05, 0.35], [0.2e6, 1.0e6, 4.5e6])
    } else {
        ([2.20, 1.15, 0.55], [0.0, 0.04, 0.28], [0.3e6, 1.3e6, 5.1e6])
    };
    let blk_tbl = TemperatureTable::new(
        600.0,
        e_grid.clone(),
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![3.60, 2.85, 2.20],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![1.60, 1.75, 1.25],
                secondary: None,
            },
            ReactionChannel {
                mt: crate::transport::fusion::MT_LI6_TRITIUM,
                values: li6_t.to_vec(),
                secondary: None,
            },
            ReactionChannel {
                mt: crate::transport::fusion::MT_LI7_TRITIUM,
                values: li7_t.to_vec(),
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![0.20, 0.15, 0.15],
                secondary: None,
            },
            ReactionChannel {
                mt: crate::transport::fusion::MT_NUCLEAR_HEATING,
                values: kerma.to_vec(),
                secondary: None,
            },
        ],
        vec![],
    )
    .map_err(DeckError::Data)?;
    let shield_tbl = TemperatureTable::new(
        600.0,
        e_grid,
        vec![
            ReactionChannel {
                mt: 1,
                values: vec![4.50; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 2,
                values: vec![3.90; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 102,
                values: vec![0.60; 3],
                secondary: None,
            },
            ReactionChannel {
                mt: 301,
                values: vec![0.02e6, 0.10e6, 0.65e6],
                secondary: None,
            },
        ],
        vec![],
    )
    .map_err(DeckError::Data)?;
    let materials = vec![
        Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 0.063)],
        },
        Material {
            id: 2,
            nuclides: vec![(2, 0.035)],
        },
        Material {
            id: 3,
            nuclides: vec![(3, 0.084)],
        },
    ];
    let mut model = build_tier3_fusion_model_with_tables(
        deck_id,
        vec![void_tbl, w_tbl, blk_tbl, shield_tbl],
        materials,
        histories_per_batch,
        seed,
    )?;
    model.is_toy_xs = true;
    Ok(model)
}

/// Helper selecting the nearest Doppler temperature table for `target_k` from a
/// verified `Schema 3.0.0-ce` bundle, failing closed if a required nuclide is
/// missing.
fn select_bundle_table(
    bundle: &crate::data::bundle::Bundle,
    deck_id: &str,
    name: &str,
    target_k: f64,
) -> Result<TemperatureTable, DeckError> {
    let nuc = bundle
        .nuclides
        .iter()
        .find(|n| n.name == name)
        .ok_or_else(|| DeckError::MissingNuclide {
            deck: deck_id.to_owned(),
            nuclide: name.to_owned(),
        })?;
    let table = nuc
        .temperatures
        .iter()
        .min_by(|a, b| {
            (a.kelvin - target_k)
                .abs()
                .total_cmp(&(b.kelvin - target_k).abs())
        })
        .ok_or_else(|| DeckError::MissingNuclide {
            deck: deck_id.to_owned(),
            nuclide: name.to_owned(),
        })?;
    Ok(table.clone())
}

/// Builds a Tier 1 spherical benchmark (`icbep-jezebel`, `icbep-godiva`, or
/// `icbep-flattop`) directly from a verified `Schema 3.0.0-ce` bundle using
/// authentic ICSBEP atom densities (`atoms / (barn * cm)`).
///
/// # Errors
///
/// Returns [`DeckError`] when required nuclides are absent or the deck is
/// not a Tier 1 sphere model.
pub fn build_tier1_from_bundle(
    bundle: &crate::data::bundle::Bundle,
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier1SphereModel, DeckError> {
    let spec = tier1_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 1 ICSBEP: {deck_id}")))?;
    let mut tables = Vec::new();
    let mut materials = Vec::new();
    let mut push_pair =
        |name: &str, density: f64, temp_k: f64| -> Result<(u32, f64), DeckError> {
            let idx = u32::try_from(tables.len()).map_err(|_| {
                DeckError::InvalidConfig("table index overflow".to_owned())
            })?;
            tables.push(select_bundle_table(bundle, deck_id, name, temp_k)?);
            Ok((idx, density))
        };
    let fission = match deck_id {
        "icbep-jezebel" => {
            let core = vec![
                push_pair("Pu-239", 0.037_047, spec.temperature_k)?,
                push_pair("Pu-240", 0.001_751, spec.temperature_k)?,
                push_pair("Pu-241", 0.000_117, spec.temperature_k)?,
            ];
            materials.push(Material {
                id: 0,
                nuclides: core,
            });
            FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?
        }
        "icbep-godiva" => {
            let core = vec![
                push_pair("U-235", 0.044_994, spec.temperature_k)?,
                push_pair("U-238", 0.002_498, spec.temperature_k)?,
            ];
            materials.push(Material {
                id: 0,
                nuclides: core,
            });
            FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?
        }
        "icbep-flattop" => {
            let core = vec![
                push_pair("Pu-239", 0.037_047, spec.temperature_k)?,
                push_pair("Pu-240", 0.001_751, spec.temperature_k)?,
            ];
            let refl = vec![
                push_pair("U-238", 0.047_733, spec.temperature_k)?,
                push_pair("U-235", 0.000_345, spec.temperature_k)?,
            ];
            materials.push(Material {
                id: 0,
                nuclides: core,
            });
            materials.push(Material {
                id: 1,
                nuclides: refl,
            });
            FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?
        }
        _ => {
            return Err(DeckError::InvalidConfig(format!(
                "{deck_id} is not a Tier 1 sphere deck"
            )));
        }
    };
    build_tier1_sphere_model_with_tables(
        deck_id,
        tables,
        materials,
        fission,
        histories_per_batch,
        seed,
    )
}

/// Builds a Tier 2 Superphénix state (`7 hom + 2 het`) directly from a verified
/// `Schema 3.0.0-ce` bundle using state-specific Doppler temperatures, sodium
/// voiding, and control-rod absorber compositions.
///
/// # Errors
///
/// Returns [`DeckError`] when required nuclides are absent or arguments are
/// invalid.
pub fn build_tier2_spx_from_bundle(
    bundle: &crate::data::bundle::Bundle,
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier2SpxModel, DeckError> {
    let spec = tier2_spx_spec(deck_id).ok_or_else(|| {
        DeckError::UnknownDeck(format!("Tier 2 Superphenix: {deck_id}"))
    })?;
    let mut tables = Vec::new();
    let mut add =
        |name: &str, density: f64, temp_k: f64| -> Result<(u32, f64), DeckError> {
            let idx = u32::try_from(tables.len()).map_err(|_| {
                DeckError::InvalidConfig("table index overflow".to_owned())
            })?;
            tables.push(select_bundle_table(bundle, deck_id, name, temp_k)?);
            Ok((idx, density))
        };
    let tf = spec.fuel_temperature_k;
    let tc = spec.coolant_temperature_k;
    let na_fac = if spec.sodium_voided { 0.01 } else { 1.0 };
    let mut ic = vec![
        add("Pu-239", 0.001_02, tf)?,
        add("Pu-240", 0.000_36, tf)?,
        add("U-238", 0.006_20, tf)?,
        add("O-16", 0.015_16, tf)?,
        add("Na-23", 0.007_70 * na_fac, tc)?,
        add("Fe-56", 0.014_50, tc)?,
    ];
    let mut oc = vec![
        add("Pu-239", 0.001_32, tf)?,
        add("Pu-240", 0.000_46, tf)?,
        add("U-238", 0.005_80, tf)?,
        add("O-16", 0.015_16, tf)?,
        add("Na-23", 0.007_70 * na_fac, tc)?,
        add("Fe-56", 0.014_50, tc)?,
    ];
    if spec.rod_state == SpxRodState::AllRodsIn {
        ic.push(add("B-10", 0.000_18, tc)?);
        oc.push(add("B-10", 0.000_09, tc)?);
    }
    let bl = vec![
        add("U-238", 0.009_20, tc)?,
        add("O-16", 0.018_40, tc)?,
        add("Na-23", 0.006_50, tc)?,
        add("Fe-56", 0.016_00, tc)?,
    ];
    let rf = vec![add("Fe-56", 0.044_00, tc)?, add("Na-23", 0.008_80, tc)?];
    let mut materials = vec![
        Material {
            id: 0,
            nuclides: ic,
        },
        Material {
            id: 1,
            nuclides: oc,
        },
        Material {
            id: 2,
            nuclides: bl,
        },
        Material {
            id: 3,
            nuclides: rf,
        },
    ];
    if spec.model_kind == SpxModelKind::Heterogeneous3D {
        let clad = vec![add("Fe-56", 0.060_00, tc)?];
        let cool = vec![add("Na-23", 0.021_80 * na_fac, tc)?];
        materials.push(Material {
            id: 4,
            nuclides: clad,
        });
        materials.push(Material {
            id: 5,
            nuclides: cool,
        });
    }
    let fission = FissionModel::new(spec.toy_fission_nu, TOY_FAST_ENERGY_EV)?;
    build_tier2_spx_model_with_tables(
        deck_id,
        tables,
        materials,
        fission,
        histories_per_batch,
        seed,
    )
}

/// Builds a Tier 3 D-T fusion breeding blanket directly from a verified
/// `Schema 3.0.0-ce` bundle.
///
/// # Errors
///
/// Returns [`DeckError`] when required nuclides are absent or arguments are
/// invalid.
pub fn build_tier3_fusion_from_bundle(
    bundle: &crate::data::bundle::Bundle,
    deck_id: &str,
    histories_per_batch: u64,
    seed: u64,
) -> Result<Tier3FusionModel, DeckError> {
    let _spec = tier3_fusion_spec(deck_id)
        .ok_or_else(|| DeckError::UnknownDeck(format!("Tier 3 fusion: {deck_id}")))?;
    let void_tbl = TemperatureTable::new(
        DOPPLER_MIN_K,
        vec![1.0e-5, 1.0, 2.0e7],
        vec![ReactionChannel {
            mt: 1,
            values: vec![0.0; 3],
            secondary: None,
        }],
        vec![],
    )?;
    let mut tables = vec![void_tbl];
    let mut add = |name: &str, density: f64| -> Result<(u32, f64), DeckError> {
        let idx = u32::try_from(tables.len())
            .map_err(|_| DeckError::InvalidConfig("table index overflow".to_owned()))?;
        tables.push(select_bundle_table(bundle, deck_id, name, 600.0)?);
        Ok((idx, density))
    };
    let w_arm = vec![add("W-184", 0.063_2)?];
    let blanket = if deck_id == "fusion-dt-lipb" {
        vec![
            add("Pb-208", 0.027_4)?,
            add("Li-6", 0.004_95)?,
            add("Li-7", 0.000_55)?,
        ]
    } else {
        vec![
            add("Li-6", 0.012_0)?,
            add("Li-7", 0.004_0)?,
            add("O-16", 0.016_0)?,
            add("Be-9", 0.040_0)?,
        ]
    };
    let shield = vec![add("Fe-56", 0.075_0)?, add("Cr-52", 0.008_5)?];
    let materials = vec![
        Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        },
        Material {
            id: 1,
            nuclides: w_arm,
        },
        Material {
            id: 2,
            nuclides: blanket,
        },
        Material {
            id: 3,
            nuclides: shield,
        },
    ];
    build_tier3_fusion_model_with_tables(
        deck_id,
        tables,
        materials,
        histories_per_batch,
        seed,
    )
}

fn ce_material_from_nuclides(
    bundle: &crate::data::bundle::Bundle,
    comps: &[(&str, f64)],
    default_nu: f64,
) -> crate::transport::history::CeMaterialData {
    use crate::transport::history::CeMaterialData;

    let mut den_sum = 0.0_f64;
    let mut awr_sum = 0.0_f64;
    let mut fissile_nubar: Option<(f64, &crate::data::schema::NuclideCe)> = None;
    for &(name, n_den) in comps {
        if let Some(nuc) = bundle.nuclides.iter().find(|n| n.name == name) {
            den_sum += n_den;
            awr_sum += n_den * nuc.awr;
            if nuc.nubar_total.is_some() || nuc.nubar_prompt.is_some() {
                match fissile_nubar {
                    Some((best_d, _)) if best_d >= n_den => {}
                    _ => fissile_nubar = Some((n_den, nuc)),
                }
            }
        }
    }
    let effective_awr = if den_sum > 0.0 && awr_sum.is_finite() {
        (awr_sum / den_sum).max(1.0)
    } else {
        238.0
    };
    let nubar_curve = fissile_nubar.and_then(|(_, nuc)| {
        nuc.nubar_total
            .as_ref()
            .or(nuc.nubar_prompt.as_ref())
            .cloned()
    });
    let (watt_a_mev, watt_b_inv_mev) = match fissile_nubar.map(|(_, n)| n.name.as_str()) {
        Some("Pu-239" | "Pu-241") => (
            crate::transport::collision::WATT_PU239_A_MEV,
            crate::transport::collision::WATT_PU239_B_INV_MEV,
        ),
        _ => (
            crate::transport::collision::WATT_U235_A_MEV,
            crate::transport::collision::WATT_U235_B_INV_MEV,
        ),
    };
    CeMaterialData {
        effective_awr,
        watt_a_mev,
        watt_b_inv_mev,
        default_nu,
        nubar_curve,
    }
}

/// Derives per-material [`crate::transport::history::CeMaterialData`]
/// (`effective_awr`, Watt prompt parameters, and tabulated `nu_bar(E)` curve)
/// from a verified `Schema 3.0.0-ce` bundle aligned with the material ordering
/// produced by [`build_tier1_from_bundle`], [`build_tier2_spx_from_bundle`],
/// and [`build_tier3_fusion_from_bundle`].
///
/// # Errors
///
/// Returns [`DeckError`] when `deck_id` is unrecognized.
pub fn ce_materials_for_deck(
    bundle: &crate::data::bundle::Bundle,
    deck_id: &str,
) -> Result<Vec<crate::transport::history::CeMaterialData>, DeckError> {
    if let Some(spec) = tier1_spec(deck_id) {
        let nu = spec.toy_fission_nu;
        return match deck_id {
            "icbep-jezebel" => Ok(vec![ce_material_from_nuclides(
                bundle,
                &[
                    ("Pu-239", 0.037_047),
                    ("Pu-240", 0.001_751),
                    ("Pu-241", 0.000_117),
                ],
                nu,
            )]),
            "icbep-godiva" => Ok(vec![ce_material_from_nuclides(
                bundle,
                &[("U-235", 0.044_994), ("U-238", 0.002_498)],
                nu,
            )]),
            "icbep-flattop" => Ok(vec![
                ce_material_from_nuclides(
                    bundle,
                    &[("Pu-239", 0.037_047), ("Pu-240", 0.001_751)],
                    nu,
                ),
                ce_material_from_nuclides(
                    bundle,
                    &[("U-238", 0.047_733), ("U-235", 0.000_345)],
                    nu,
                ),
            ]),
            _ => Err(DeckError::InvalidConfig(format!(
                "{deck_id} is not a Tier 1 sphere deck"
            ))),
        };
    }
    if let Some(spec) = tier2_spx_spec(deck_id) {
        let nu = spec.toy_fission_nu;
        let na_fac = if spec.sodium_voided { 0.01 } else { 1.0 };
        let mut ic = vec![
            ("Pu-239", 0.001_02),
            ("Pu-240", 0.000_36),
            ("U-238", 0.006_20),
            ("O-16", 0.015_16),
            ("Na-23", 0.007_70 * na_fac),
            ("Fe-56", 0.014_50),
        ];
        let mut oc = vec![
            ("Pu-239", 0.001_32),
            ("Pu-240", 0.000_46),
            ("U-238", 0.005_80),
            ("O-16", 0.015_16),
            ("Na-23", 0.007_70 * na_fac),
            ("Fe-56", 0.014_50),
        ];
        if spec.rod_state == SpxRodState::AllRodsIn {
            ic.push(("B-10", 0.000_18));
            oc.push(("B-10", 0.000_09));
        }
        let mut out = vec![
            ce_material_from_nuclides(bundle, &ic, nu),
            ce_material_from_nuclides(bundle, &oc, nu),
            ce_material_from_nuclides(
                bundle,
                &[
                    ("U-238", 0.009_20),
                    ("O-16", 0.018_40),
                    ("Na-23", 0.006_50),
                    ("Fe-56", 0.016_00),
                ],
                nu,
            ),
            ce_material_from_nuclides(
                bundle,
                &[("Fe-56", 0.044_00), ("Na-23", 0.008_80)],
                0.0,
            ),
        ];
        if spec.model_kind == SpxModelKind::Heterogeneous3D {
            out.push(ce_material_from_nuclides(
                bundle,
                &[("Fe-56", 0.060_00)],
                0.0,
            ));
            out.push(ce_material_from_nuclides(
                bundle,
                &[("Na-23", 0.021_80 * na_fac)],
                0.0,
            ));
        }
        return Ok(out);
    }
    if tier3_fusion_spec(deck_id).is_some() {
        let blanket: &[(&str, f64)] = if deck_id == "fusion-dt-lipb" {
            &[("Pb-208", 0.027_4), ("Li-6", 0.004_95), ("Li-7", 0.000_55)]
        } else {
            &[
                ("Li-6", 0.012_0),
                ("Li-7", 0.004_0),
                ("O-16", 0.016_0),
                ("Be-9", 0.040_0),
            ]
        };
        return Ok(vec![
            ce_material_from_nuclides(bundle, &[], 0.0),
            ce_material_from_nuclides(bundle, &[("W-184", 0.063_2)], 0.0),
            ce_material_from_nuclides(bundle, blanket, 0.0),
            ce_material_from_nuclides(
                bundle,
                &[("Fe-56", 0.075_0), ("Cr-52", 0.008_5)],
                0.0,
            ),
        ]);
    }
    Err(DeckError::UnknownDeck(format!(
        "CE material data: {deck_id}"
    )))
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tier1_decks_have_typed_specs() -> Result<(), String> {
        let tier1_decks: Vec<&Deck> = DECKS.iter().filter(|d| d.tier == 1).collect();
        assert_eq!(tier1_decks.len(), 4);
        assert_eq!(tier1_specs().len(), 4);
        for d in tier1_decks {
            let spec = tier1_spec(d.id)
                .ok_or_else(|| format!("missing Tier 1 spec for {}", d.id))?;
            assert_eq!(spec.tier, 1);
            assert!(spec.k_eff_exp > 0.9 && spec.k_eff_exp < 1.1);
            assert!(spec.sigma_exp > 0.0 && spec.sigma_exp < 0.01);
            assert_ne!(spec.required_nuclides.len(), 0);
        }
        Ok(())
    }

    #[test]
    fn jezebel_godiva_and_flattop_models_build_cleanly() -> Result<(), DeckError> {
        let jezebel = build_tier1_sphere_model("icbep-jezebel", 500, 1)?;
        assert!(jezebel.is_toy_xs);
        assert!(jezebel.regions.is_none());
        assert_eq!(
            jezebel
                .transport
                .geometry
                .locate(&Point::new(6.38, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            jezebel
                .transport
                .geometry
                .locate(&Point::new(6.39, 0.0, 0.0)),
            None
        );

        let godiva = build_tier1_sphere_model("icbep-godiva", 500, 2)?;
        assert!(godiva.is_toy_xs);
        assert_eq!(
            godiva
                .transport
                .geometry
                .locate(&Point::new(8.74, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            godiva
                .transport
                .geometry
                .locate(&Point::new(8.75, 0.0, 0.0)),
            None
        );

        let flattop = build_tier1_sphere_model("icbep-flattop", 500, 3)?;
        assert!(flattop.is_toy_xs);
        let regions = flattop.regions.as_ref().ok_or_else(|| {
            DeckError::InvalidConfig("flattop must carry a 2-region map".to_owned())
        })?;
        assert_eq!(regions.len(), 2);
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(2.0, 0.0, 0.0)),
            Some(0)
        );
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(15.0, 0.0, 0.0)),
            Some(1)
        );
        assert_eq!(
            regions.locate(&flattop.transport.geometry, &Point::new(25.0, 0.0, 0.0)),
            None
        );

        // Non-spherical ZPPR and zero histories fail closed.
        assert!(build_tier1_sphere_model("icbep-zppr", 500, 1).is_err());
        assert!(build_tier1_sphere_model("icbep-jezebel", 0, 1).is_err());
        assert!(build_tier1_sphere_model("unknown", 500, 1).is_err());
        Ok(())
    }

    #[test]
    fn custom_table_builder_marks_non_toy_and_validates_materials()
    -> Result<(), DeckError> {
        let table = toy_fast_table(7.0, 5.0, Some(1.8), 0.2)?;
        let mat = Material {
            id: 0,
            nuclides: vec![(0, 0.037)],
        };
        let fission = FissionModel::new(3.17, 2.0e6)?;
        let model = build_tier1_sphere_model_with_tables(
            "icbep-jezebel",
            vec![table.clone()],
            vec![mat.clone()],
            fission,
            256,
            99,
        )?;
        assert!(!model.is_toy_xs);
        // Material count mismatch for bare sphere fails closed.
        assert!(
            build_tier1_sphere_model_with_tables(
                "icbep-jezebel",
                vec![table],
                vec![mat.clone(), mat],
                fission,
                256,
                99,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn all_nine_tier2_spx_states_build_and_locate_cleanly() -> Result<(), DeckError> {
        let tier2_decks: Vec<&Deck> = DECKS.iter().filter(|d| d.tier == 2).collect();
        assert_eq!(tier2_decks.len(), 9);
        assert_eq!(tier2_spx_specs().len(), 9);
        let mut het_count = 0_usize;
        let mut hom_count = 0_usize;
        for d in tier2_decks {
            let model = build_tier2_spx_model(d.id, 128, 7)?;
            assert!(model.is_toy_xs);
            assert_eq!(model.spec.tier, 2);
            assert_eq!(model.macro_regions.len(), 4);
            // Inner core, outer core, blanket, reflector, and outside checks.
            assert_eq!(
                model
                    .macro_regions
                    .locate(&model.transport.geometry, &Point::new(50.0, 0.0, 0.0)),
                Some(0)
            );
            assert_eq!(
                model
                    .macro_regions
                    .locate(&model.transport.geometry, &Point::new(150.0, 0.0, 0.0)),
                Some(1)
            );
            assert_eq!(
                model
                    .macro_regions
                    .locate(&model.transport.geometry, &Point::new(200.0, 0.0, 0.0)),
                Some(2)
            );
            assert_eq!(
                model
                    .macro_regions
                    .locate(&model.transport.geometry, &Point::new(250.0, 0.0, 0.0)),
                Some(3)
            );
            assert_eq!(
                model
                    .macro_regions
                    .locate(&model.transport.geometry, &Point::new(290.0, 0.0, 0.0)),
                None
            );
            if let Some(pin_zone) = &model.woodcock_pin_zone {
                het_count += 1;
                // Center of pin (0, 0): fuel; clad annulus: clad; corner: coolant.
                assert_eq!(
                    pin_zone.locate_pin_material(&Point::new(0.0, 0.0, 0.0)),
                    Some(pin_zone.fuel_material_id)
                );
                assert_eq!(
                    pin_zone.locate_pin_material(&Point::new(0.39, 0.0, 0.0)),
                    Some(pin_zone.clad_material_id)
                );
                assert_eq!(
                    pin_zone.locate_pin_material(&Point::new(0.47, 0.0, 0.0)),
                    Some(pin_zone.coolant_material_id)
                );
            } else {
                hom_count += 1;
            }
        }
        assert_eq!(hom_count, 7);
        assert_eq!(het_count, 2);
        assert!(build_tier2_spx_model("spx-cmp", 0, 1).is_err());
        assert!(build_tier2_spx_model("icbep-jezebel", 10, 1).is_err());
        Ok(())
    }

    #[test]
    fn tier3_fusion_blankets_build_and_locate_cleanly() -> Result<(), DeckError> {
        let tier3_decks: Vec<&Deck> = DECKS.iter().filter(|d| d.tier == 3).collect();
        assert_eq!(tier3_decks.len(), 2);
        assert_eq!(tier3_fusion_specs().len(), 2);
        for d in tier3_decks {
            let model = build_tier3_fusion_model(d.id, 128, 19)?;
            assert!(model.is_toy_xs);
            assert_eq!(model.spec.tier, 3);
            assert_eq!(model.blanket_cell, 2);
            assert_eq!(model.regions.len(), 4);
            assert_eq!(
                model
                    .regions
                    .locate(&model.transport.geometry, &Point::new(100.0, 0.0, 0.0)),
                Some(0)
            );
            assert_eq!(
                model
                    .regions
                    .locate(&model.transport.geometry, &Point::new(201.0, 0.0, 0.0)),
                Some(1)
            );
            assert_eq!(
                model
                    .regions
                    .locate(&model.transport.geometry, &Point::new(230.0, 0.0, 0.0)),
                Some(2)
            );
            let shield_r = model.spec.radii_cm[2] + 10.0;
            assert_eq!(
                model
                    .regions
                    .locate(&model.transport.geometry, &Point::new(shield_r, 0.0, 0.0)),
                Some(3)
            );
            let out_r = model.spec.radii_cm[3] + 10.0;
            assert_eq!(
                model
                    .regions
                    .locate(&model.transport.geometry, &Point::new(out_r, 0.0, 0.0)),
                None
            );
        }
        assert!(build_tier3_fusion_model("fusion-dt-lipb", 0, 1).is_err());
        assert!(build_tier3_fusion_model("unknown", 10, 1).is_err());
        Ok(())
    }
}
