# atome-cli

Tier 3 reactor-agnostic inspection CLI and library for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-cli` is the sole crate in the workspace permitted to write directly to `stdout`/`stderr` (all lower crates enforce `clippy::print_stdout` / `clippy::print_stderr`). It exposes lightweight bundle, core-map, engine-info, and optional GPU diagnostics without embedding plant-specific models.

---

## Commands

| Subcommand | Description |
| :--- | :--- |
| `atome-cli info` | Prints workspace version, active compile-time feature flags (`cuda`), and linked engine crates. |
| `atome-cli inspect-bundle <dir>` | Loads a nuclear-data HDF5/JSON bundle directory via `atome-sdk::BundleHandle` and prints manifest metadata (schema version, energy/delayed groups, Legendre order, upscatter flag, nuclide count, temperature grid). |
| `atome-cli inspect-core-map <json>` | Validates a `CoreMap` JSON specification via `atome-io::load_core_map` and prints geometry metadata and per-zone assembly counts. |
| `atome-cli check-gpu` | Probes CUDA device 0 (`CudaRuntime::try_init(0)`) and prints device name, compute capability, VRAM, and ECC status. Requires `--features cuda`. |

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `atome-cuda/cuda`, `atome-sdk/cuda`, and the `check-gpu` subcommand. |

---

## Example (Library API)

```rust
use atome_cli::{CliError, Command, format_info_report, parse_args};

fn inspect_cli() -> Result<(), CliError> {
    let cmd = parse_args(&["info".to_owned()])?;
    assert_eq!(cmd, Command::Info);
    let report = format_info_report();
    assert!(report.contains("atome-nuclear"));
    Ok(())
}
```

---

## Verification Commands

```bash
cargo test -p atome-cli --locked
cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked
cargo clippy -p atome-cli --all-targets -- -D warnings
```

## Documentation & Links

- API reference: <https://docs.rs/atome-cli>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
