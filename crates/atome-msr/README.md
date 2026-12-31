# atome-msr

Tier 2 Molten Salt Reactor (`MSR`) family crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-msr` provides Cartesian (`Xyz3dMesh`) and cylindrical (`RzMesh`) MSR core specifications, molten fluoride salt (`FLiBe` and `NaF-ZrF4`) `SaltEos` freezing / boiling / vessel safety-margin evaluators, circulating-fuel delayed-neutron precursor drift (`effective_beta_eff`), and steady-state eigenvalue pipelines. Re-exported by `atome-sdk` as `atome_sdk::msr` under `features = ["msr"]` (or `features = ["all-families"]`).

---

## Architecture & Capabilities

| Module | Key Types & Capabilities |
| :--- | :--- |
| `model` | `MsrCoreSpec`, `MsrGeometryKind` (`CartesianXyz` / `CylindricalRz`), `PrecursorDriftParams`, and `MSR_NOMINAL_PRESSURE_PA`. |
| `th` | `SaltComposition` (`Flibe` / `NafZrf4`), `MsrSafetyLimits`, `MsrSafetyMargins`, `evaluate_msr_safety_margins`, `EffectiveBetaResult`, and `effective_beta_eff` — evaluates molten-salt properties via `atome_th::SaltEos`, freeze/boil/vessel margins, and delayed-neutron retention under fuel-salt circulation. |
| `pipeline` | `MsrPipeline`, `MsrEigenConfig`, and `MsrEigenOutput` — executes forward/adjoint `SP3`/`P1` steady-state eigensolves on `RzMesh` or `Xyz3dMesh`. |
| `error` | Typed `MsrError` (`thiserror::Error`). |

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `atome-cuda/cuda` for optional GPU-backed workflows. |

---

## Example

```rust
use atome_msr::{
    MSR_NOMINAL_PRESSURE_PA, MsrSafetyLimits, PrecursorDriftParams, SaltComposition,
    effective_beta_eff, evaluate_msr_safety_margins,
};

let margins = evaluate_msr_safety_margins(
    SaltComposition::Flibe,
    MSR_NOMINAL_PRESSURE_PA,
    873.15,
    973.15,
    930.0,
    MsrSafetyLimits::default_flibe_msr(),
)?;
assert!(margins.all_within_limits);

let drift = PrecursorDriftParams::u235_six_group(10.0, 12.0)?;
let beta = effective_beta_eff(&drift)?;
assert!(beta.lost_beta_pcm > 0.0);
# Ok::<(), atome_msr::MsrError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-msr --locked
cargo clippy -p atome-msr --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-msr --no-deps
```

## Documentation & Links

- API reference: <https://docs.rs/atome-msr>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
