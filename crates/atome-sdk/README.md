# atome-sdk

Tier 3 reactor-family-agnostic public SDK facade for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

External reactor studies and downstream applications depend on `atome-sdk` as their single entry point. It re-exports all Tier 1 solver crates (`atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`) and upstream `atome-core` crates (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`), adds high-level session, `BEPU`, and `GPT`/`GLLS` sensitivity drivers, and gates Tier 2 reactor families and CUDA behind explicit Cargo features.

---

## Architecture & Modules

| Module / Re-export | Role |
| :--- | :--- |
| `pipeline` | `BundleHandle`, `SolverSession`, `EigenRunConfig`, `EigenRunOutput` — family-agnostic steady-state forward and exact discrete-adjoint `SP3`/`P1` execution on any `GeometryEngine` mesh. |
| `bepu` | `BepuDriver` and `WilksSummary` — non-parametric 95/95 one-sided and two-sided Wilks tolerance intervals (`atome-uq`) over Monte Carlo replica ensembles. |
| `sensitivity` | `GptSensitivityDriver`, `run_glls`, `GllsAssimilationConfig`, `GllsAssimilationResult`, `compare_analytical_vs_bepu`, `AnalyticalVsBepuComparison` — exact discrete-adjoint `k_eff` & response-ratio `GPT` sensitivities, sandwich uncertainty propagation (`S C_x S^T`), `GLLS` nuclear-data assimilation, and analytical-vs-BEPU verification. |
| `sfr`, `pwr`, `htgr`, `msr` | Optional Tier 2 reactor-family re-exports gated behind matching feature flags. |
| `atome_cuda` | Optional Tier 1 CUDA backend re-exported only when `--features cuda` is enabled. |
| `prelude` | Ergonomic re-export of core family-agnostic types (`SolverSession`, `BepuDriver`, `GptSensitivityDriver`, `run_glls`, `NuclearDataBundle`, `MacroXsField`, `TransportMode`). |

---

## Feature Flags (`cargo-hack --feature-powerset` Verified)

| Feature | Default | Description |
| :--- | :---: | :--- |
| `sfr` | **Yes** | Enables `atome_sdk::sfr` (`atome-sfr`). |
| `pwr` | No | Enables `atome_sdk::pwr` (`atome-pwr`). |
| `htgr` | No | Enables `atome_sdk::htgr` (`atome-htgr`). |
| `msr` | No | Enables `atome_sdk::msr` (`atome-msr`). |
| `all-families` | No | Convenience meta-feature enabling `sfr`, `pwr`, `htgr`, and `msr`. |
| `cuda` | No | Enables `atome-cuda/cuda`, propagates `cuda` to any enabled family crates, and unlocks `GptSensitivityDriver::with_cuda`. |

`atome-sdk` builds and passes its test suite cleanly with `--no-default-features` (`make test-no-sfr`) and across all `85/85` workspace feature-powerset combinations (`make feature-powerset`).

---

## Example

```rust
use atome_sdk::{GllsAssimilationConfig, GptSensitivityDriver, run_glls};

let driver = GptSensitivityDriver::new();
let sens = vec![0.80, -0.35, 0.15, 0.90];
let c_x = vec![1.6e-3, 0.0, 0.0, 2.5e-3];
let c_r = driver.propagate_uncertainty(2, 2, &sens, &c_x)?;
assert!(c_r[0] > 0.0 && c_r[3] > 0.0);

let c_e = vec![1.6e-5, 0.0, 0.0, 1.6e-5];
let glls = run_glls(
    2, 2, &sens, &c_x, &c_e, &[0.02, -0.01], GllsAssimilationConfig::default(),
)?;
assert!(glls.mean_variance_ratio < 0.2);
# Ok::<(), atome_sdk::SdkError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-sdk --locked
cargo test -p atome-sdk --no-default-features --locked
cargo test -p atome-sdk --features all-families --locked
cargo clippy -p atome-sdk --all-targets -- -D warnings
```

## Documentation & Links

- API reference: <https://docs.rs/atome-sdk>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
