# atome-sfr

Tier 2 Sodium-cooled Fast Reactor (`SFR`) family crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-sfr` encapsulates SFR-specific geometry builders, sodium thermal-hydraulic closures, safety-margin evaluators, and reactivity-worth pipelines so Tier 1 solver crates remain completely reactor-family-agnostic. Re-exported by `atome-sdk` as `atome_sdk::sfr` under `features = ["sfr"]` (enabled by default).

---

## Architecture & Capabilities

| Module | Key Types & Capabilities |
| :--- | :--- |
| `model` | `SfrCoreSpec`, `AxialStackSpec`, `AxialSegmentSpec`, `ControlBankSpec`, `SfrThClosureSpec`, and `load_sfr_core_map` — models hexagonal (`HexZMesh` / `PinCutoutHexZMesh`) fast-reactor cores including heterogeneous axial-blanket and sodium-plenum stacks. |
| `th` | `SfrSafetyLimits`, `SfrSafetyMargins`, `evaluate_sfr_safety_margins`, plus re-exports of liquid-sodium closures (`SodiumFinkLeibowitz`, `MoxFuelSpec`, `Clad316TiSpec`, `BundleGeometry`, `SubchannelGraph`, `MultiChannelThModel`). |
| `pipeline` | `SfrPipeline`, `SfrEigenConfig`, `SfrEigenOutput`, `RodWorthResult`, and `SCurvePoint` — runs steady-state forward/adjoint `SP3`/`P1` eigensolves, control-bank worth evaluations, and differential/integral S-curve sweeps. |
| `error` | Typed `SfrError` (`thiserror::Error`) wrapping data, mesh, I/O, neutronics, depletion, and TH errors. |

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `atome-cuda/cuda` for GPU-accelerated SFR execution paths. |

---

## Example

```rust
use atome_sfr::{SfrSafetyLimits, evaluate_sfr_safety_margins};

let limits = SfrSafetyLimits::default_oxide_sfr();
assert!(limits.min_boiling_margin_k > 0.0);
let margins = evaluate_sfr_safety_margins(150.0, 900.0, 2_200.0, limits)?;
assert!(margins.all_within_limits);
# Ok::<(), atome_sfr::SfrError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-sfr --locked
cargo clippy -p atome-sfr --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-sfr --no-deps
```

## Documentation & Links

- API reference: <https://docs.rs/atome-sfr>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
