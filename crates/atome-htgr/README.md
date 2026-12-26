# atome-htgr

Tier 2 High-Temperature Gas-cooled Reactor (`HTGR`) family crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-htgr` provides prismatic hexagonal (`HexZMesh`) and Cartesian block (`Xyz3dMesh`) core specifications, TRISO coated-particle fuel descriptors, real-gas helium `HeliumEos` and `1600 °C` (`1873.15 K`) TRISO safety-margin evaluators, and steady-state eigenvalue plus Doppler / temperature reactivity coefficient pipelines. Re-exported by `atome-sdk` as `atome_sdk::htgr` under `features = ["htgr"]` (or `features = ["all-families"]`).

---

## Architecture & Capabilities

| Module | Key Types & Capabilities |
| :--- | :--- |
| `model` | `HtgrCoreSpec`, `HtgrGeometryKind` (`PrismaticHexZ` / `BlockXyz`), `TrisoFuelSpec`, `HTGR_NOMINAL_PRESSURE_PA`, and `TRISO_MAX_TEMP_K` (`1873.15 K`). |
| `th` | `HtgrSafetyLimits`, `HtgrSafetyMargins`, and `evaluate_htgr_safety_margins` — evaluates real-gas helium properties via `atome_th::HeliumEos` along with TRISO fuel, helium outlet, and reactor pressure vessel temperature margins. |
| `pipeline` | `HtgrPipeline`, `HtgrEigenConfig`, `HtgrEigenOutput`, and `DopplerCoeffResult` — runs steady-state forward/adjoint `SP3`/`P1` eigensolves and computes Doppler / isothermal temperature reactivity coefficients (`pcm/K`). |
| `error` | Typed `HtgrError` (`thiserror::Error`). |

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `atome-cuda/cuda` for optional GPU-backed workflows. |

---

## Example

```rust
use atome_htgr::{
    HTGR_NOMINAL_PRESSURE_PA, HtgrSafetyLimits, evaluate_htgr_safety_margins,
};

let limits = HtgrSafetyLimits::default_prismatic_htgr();
assert!((limits.max_triso_fuel_temp_k - 1_873.15).abs() < 1.0e-9);
let margins = evaluate_htgr_safety_margins(
    HTGR_NOMINAL_PRESSURE_PA,
    1_123.15,
    1_550.0,
    700.0,
    limits,
)?;
assert!(margins.all_within_limits);
# Ok::<(), atome_htgr::HtgrError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-htgr --locked
cargo clippy -p atome-htgr --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-htgr --no-deps
```

## Documentation & Links

- API reference: <https://docs.rs/atome-htgr>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
