# atome-pwr

Tier 2 Pressurized Water Reactor (`PWR`) family crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-pwr` provides Cartesian `Xyz3dMesh` core specifications with Generalized Equivalence Theory (`GET`) assembly discontinuity factors (`FaceAdfTable`) and thermal neutron upscatter, subcooled light-water `IAPWS-IF97` and `W-3` DNBR safety-margin evaluators, and critical soluble-boron search pipelines. Re-exported by `atome-sdk` as `atome_sdk::pwr` under `features = ["pwr"]` (or `features = ["all-families"]`).

---

## Architecture & Capabilities

| Module | Key Types & Capabilities |
| :--- | :--- |
| `model` | `PwrCoreSpec` and `PWR_NOMINAL_PRESSURE_PA` (`15.5 MPa`) — builds Cartesian `Xyz3dMesh` reactor cores with optional `FaceAdfTable`, thermal upscatter control (`with_upscatter`), and soluble-boron absorption coefficients. |
| `th` | `PwrSafetyLimits`, `PwrSafetyMargins`, `evaluate_pwr_safety_margins`, and `evaluate_pwr_w3_margins` — evaluates subcooled water properties via `atome_th::WaterEos`, saturation/subcooling margins, `W-3` critical heat flux (`w3_chf_w_m2`), DNBR, cladding, and `UO2` fuel temperature margins. |
| `pipeline` | `PwrPipeline`, `PwrEigenConfig`, `PwrEigenOutput`, and `PwrCriticalBoronOutput` — drives forward/adjoint `SP3`/`P1` eigensolves (with `ADF` and thermal upscatter) and bracketed critical soluble-boron concentration search (`ppm` + differential boron worth `pcm/ppm`). |
| `error` | Typed `PwrError` (`thiserror::Error`). |

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `atome-cuda/cuda` for optional GPU-backed workflows. |

---

## Example

```rust
use atome_pwr::{PWR_NOMINAL_PRESSURE_PA, PwrSafetyLimits, evaluate_pwr_w3_margins};
use atome_pwr::prelude::W3ChfInput;

let limits = PwrSafetyLimits::default_uo2_pwr();
let w3 = W3ChfInput {
    p_pa: PWR_NOMINAL_PRESSURE_PA,
    mass_flux_kg_m2s: 3_500.0,
    x_eq: -0.05,
    d_e_m: 0.012,
    h_in_subcooling_j_kg: 2.0e5,
    axial_flux_factor: 1.0,
};
let margins = evaluate_pwr_w3_margins(&w3, 590.0, 9.0e5, 610.0, 1_900.0, limits)?;
assert!(margins.all_within_limits && margins.dnbr >= limits.min_dnbr);
# Ok::<(), atome_pwr::PwrError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-pwr --locked
cargo clippy -p atome-pwr --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-pwr --no-deps
```

## Documentation & Links

- API reference: <https://docs.rs/atome-pwr>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
