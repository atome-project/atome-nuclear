# atome-th

Multi-coolant reactor thermal-hydraulics, radial fuel-pin `TDMA` conduction, wire-wrapped hexagonal subchannels, two-phase boiling closures, coupled primary/secondary plant-loop dynamics, 3D core mechanics, and Anderson-accelerated multiphysics coupling for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Role & Boundaries

`atome-th` builds the full thermal-hydraulic and structural-feedback solver stack directly on top of Creusot-verified `atome-nuclear-kernel` closures and `atome-kernel` numerical primitives:

- **Zero IO, zero `unsafe`:** enforces `#![forbid(unsafe_code)]`; all physical correlations delegate to `atome-nuclear-kernel` (`closures`, `coolant_eos`, `channel`, `subchannel`, `stall`) and `atome-kernel` (`tdma`, `anderson`, `continuum`) as the single source of truth.
- **Multi-coolant abstraction:** the unified `CoolantEos` trait (`temp_from_hp`, `enthalpy_from_tp`, `density`, `thermal_conductivity`, `viscosity`, `saturation_temp`) spans liquid sodium, light water, helium, molten fluoride salts, and liquid lead.
- **Flat `SoA`/CSR memory layout:** subchannel and pin-bundle solves operate strictly on immutable signed `i32` CSR adjacency tables and contiguous `Vec<f64>` `SoA` slices with zero per-step `HashMap` lookups.

## Modules & Capabilities

| Module | Key Types & Functions | Purpose |
| :--- | :--- | :--- |
| `eos` | `SodiumFinkLeibowitz`, `NA_T_MELT_K`, `NA_T_CP_MAX_K`, `NA_T_CRIT_K` | Liquid sodium EOS (`Fink & Leibowitz, ANL/RE-95/2`) over `[371.0, 1644.0] K` with bracketed Newton–Raphson `T(h)` and `T_sat(p)` inversion |
| `coolants` | `WaterEos`, `HeliumEos`, `SaltEos`, `SaltComposition` (`Flibe`, `NafZrf4`), `LeadEos` | `CoolantEos` implementations for `IAPWS-IF97` light water, Petersen (1970) real-gas helium, molten fluoride salts, and OECD/NEA (2015) liquid lead with shared bracketed Newton–Raphson + bisection `T(h, p)` inversion |
| `materials` | `MoxFuelSpec`, `Clad316TiSpec`, `GapModel`, `RossStouteParams`, `BundleGeometry`, `NusseltModel` | MOX `k(T)` (Carbajo 2001 + 64-panel Chebyshev), `UO2`/`PuO2` `c_p`, 316Ti cladding, Ross–Stoute gap conductance (`h_f + h_s + h_r`), Cheng–Todreas friction, and liquid-metal Nusselt laws |
| `pin` | `PinGeometry`, `RadialMesh`, `PinSolverConfig`, `solve_pin_steady`, `solve_pin_step` | 1D radial annular/solid fuel-pin finite-volume conduction via Creusot-verified `TDMA` + Picard round-off stopping floor; steady and Crank–Nicolson transient modes with linearized wall-heat sensitivity `-d(q'_wall)/d(T_cool)` |
| `channel` | `ChannelHydraulics`, `FlowSplitMode`, `solve_channel_enthalpy`, `channel_pressure_and_boiling`, `solve_core_flow_split` | Conservative 1D axial enthalpy FVM (upward and flow-reversal upwind), damped Newton–`TDMA` with Robin wall coupling, hoisted pressure-drop cache, and equal-`Delta P` common-plenum flow splits |
| `subchannel_graph` | `SubchannelGraph`, `SUB_KIND_INTERIOR`, `SUB_KIND_EDGE`, `SUB_KIND_CORNER` | Flat `SoA` + symmetric signed `i32` CSR wire-wrapped hexagonal bundle topology (`546` subchannels / `271` pins for MOX; `186` subchannels / `91` pins for radial blanket) validated against geometric conservation and kernel CSR symmetry contracts |
| `subchannel` | `SubchannelConfig`, `SubchannelThModel`, `solve_subchannel_assembly_steady`, `solve_subchannel_assembly_step` | Cheng–Todreas wire-wrap turbulent/swirl mixing, axial subchannel sweeps, and explicit per-pin `TDMA` conduction on flat `[sa][sc][iz]` / `[sa][pin][iz][shell]` buffers |
| `two_phase` | `SahaZuberInput`, `TwoPhaseFrictionInput`, `ChenBoilingInput`, `W3ChfInput`, `equilibrium_quality`, `drift_flux_void_fraction`, `two_phase_friction_multiplier`, `chen_boiling_htc`, `thom_boiling_htc`, `w3_chf_w_m2`, `compute_dnbr` | Fail-closed two-phase boiling closures: Saha–Zuber subcooled quality, Zuber–Findlay void fraction, Homogeneous / Lockhart–Martinelli / Friedel friction multipliers, Chen & Thom boiling HTC, and Westinghouse W-3 CHF / DNBR |
| `plant_loop` | `PlantLoopConfig`, `PlantLoopState`, `PlantLoopSolver`, `PlantLoopStepResult`, `pump_coastdown_head_pa` | 7-node (4 primary + 3 secondary) backward-Euler coupled plant-loop energy and momentum solver with hyperbolic pump flywheel coastdown and ULOF buoyancy natural circulation (`< 1e-12` step and cumulative energy conservation) |
| `feedback` | `ThermalExpansionParams`, `AxialExpansionMode`, `StructuralLagState`, `ExpansionStrains` | Active-fuel axial (`FreePellet` / `CladLocked`), radial diagrid/ACLP flowering, lagged CRDL/vessel thermal expansion, and mass-conserving diluted densities |
| `core_mechanics` | `CoreMechanicsConfig`, `CoreMechanicsState`, `AssemblyBowInput`, `CoreMechanicsFeedback`, `evaluate_core_mechanics` | 3D core flowering, cantilevered Euler–Bernoulli thermal-gradient assembly bowing, ACLP/TLP load-pad Signorini normal contact + Coulomb friction return-mapping + thermal contact conductance (`atome_kernel::continuum`), and CRDL reactivity feedback |
| `coupling` | `MultiChannelThModel`, `ThSpatialMapper`, `AndersonPicardCoupler`, `AndersonPicardConfig` | Parallel Rayon multi-channel TH solver with skew-symmetric inter-wrapper heat exchange (`IWF`) and Householder-QR Anderson-accelerated `(T_eff, T_cool)` fixed-point coupling |
| `error` | `ThError`, `ThResult` | Typed thermal-hydraulics and safety-alarm (`BoilingAlarm`, `MeltAlarm`) errors |

## Examples

### Multi-Coolant EOS

```rust
use atome_data::{Kelvin, Pascal};
use atome_th::{CoolantEos, HeliumEos, LeadEos, SaltEos, WaterEos};

assert!(WaterEos.density(Kelvin::new(573.15), Pascal::new(15.5e6))? > 700.0);
assert!(HeliumEos.density(Kelvin::new(1000.0), Pascal::new(7.0e6))? > 3.0);
assert!(SaltEos::flibe().density(Kelvin::new(950.0), Pascal::new(1.0e5))? > 1900.0);
assert!(LeadEos.density(Kelvin::new(700.0), Pascal::new(1.0e5))? > 10_000.0);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Coupled Plant-Loop ULOF Step

```rust
use atome_th::{PlantLoopConfig, PlantLoopSolver, PlantLoopState};

let cfg = PlantLoopConfig::sfr_reference();
let solver = PlantLoopSolver::try_new(cfg.clone())?;
let st = PlantLoopState::try_new(
    &cfg,
    [780.0, 815.0, 740.0, 675.0],
    [710.0, 740.0, 640.0],
    4_800.0,
)?;
let out = solver.step(&st, 1.0e9, 600.0, false, 0.1)?;
assert!(out.step_energy_rel_error < 1.0e-12);
assert!(out.cumulative_energy_rel_error < 1.0e-12);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### 3D Core Mechanics & Load-Pad Contact

```rust
use atome_th::{
    AssemblyBowInput, CoreMechanicsConfig, CoreMechanicsState, evaluate_core_mechanics,
};

let cfg = CoreMechanicsConfig::sfr_reference();
let state = CoreMechanicsState {
    t_inlet_k: 688.15,
    t_outlet_k: 848.15,
    assemblies: vec![AssemblyBowInput {
        assembly_id: 0,
        radial_pos_m: [1.0, 0.0],
        delta_t_grad_k_per_m: [-400.0, 0.0],
        aclp_initial_gap_m: 1.0e-3,
        tlp_initial_gap_m: 2.0e-3,
        pad_trial_traction_pa: [5.0e5, 0.0],
    }],
};
let fb = evaluate_core_mechanics(&cfg, &state)?;
assert!(fb.diagrid_radial_strain > 0.0);
assert!(fb.total_reactivity_pcm < 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Verification Commands

Run from the repository root:

```bash
cargo test -p atome-th --locked
cargo clippy -p atome-th --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-th --no-deps
```

## Documentation & Links

- Architecture guide: [`doc/ARCHITECTURE-GUIDE.md`](../../doc/ARCHITECTURE-GUIDE.md)
- API reference: <https://docs.rs/atome-th>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT ([`LICENSE`](../../LICENSE))
- Documentation: CC-BY 4.0 ([`doc/LICENSE`](../../doc/LICENSE))
