# atome-data

Pure, zero-IO flat `FP64` Structure-of-Arrays (`SoA`) / `CSR` / `BSR` domain types and `NuclearDataBundle` schema validation for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Role & Boundaries

`atome-data` defines the immutable numerical data structures exchanged across neutronics, depletion, thermal-hydraulics, GPU backends, and IO:

- **Zero IO, zero `unsafe`:** enforces `#![forbid(unsafe_code)]` with no filesystem, HDF5, or network dependencies (all IO is isolated in [`atome-io`](../atome-io/README.md)).
- **Flat GPU-ready layouts:** contiguous `Vec<f64>` / `Vec<u32>` / `Vec<i32>` buffers designed for `O(1)` device transfer without pointer chasing.
- **Formal verification:** `f64_order_key` and `find_bracket_f64` are verified by **`2` Kani symbolic harnesses** (`check_f64_order_key_total_order`, `check_find_bracket_f64_bounds`), and sparse/indexing invariants delegate to Creusot-verified `atome-kernel` and `atome-nuclear-kernel` validators.

## Modules & Capabilities

| Module | Key Types & Functions | Purpose |
| :--- | :--- | :--- |
| Root (`lib.rs`) | `f64_order_key`, `encode_strictly_ascending_f64_keys`, `find_bracket_f64` | IEEE-754 total-order `f64 -> u64` bijection (`-0.0 == +0.0`) and strictly ascending binary-search bracketing for `sqrt(T)` and `ln(sigma_0)` axes |
| | `CsrMatrixF64`, `Bsr2x2MatrixF64`, `CuSparseCsrI32`, `CuSparseBsr2x2I32` | Validated CSR and symmetric 2x2 BSR sparse matrices, exact algebraic transpose, and checked signed `i32` `cuSPARSE` exports |
| | `NuclearDataBundle`, `Manifest`, `NuclideData`, `NuclideCovariance` | Immutable validated nuclear data schema (`1.0.0`, `1.5.0`, `2.0.0`, `2.1.0`, `3.0.0`): infinite-dilution XS, Bondarenko `f`-factors, Legendre scattering CSR, fission spectra, decay/transmutation branching, optional SPH & pin form factors, covariances, and `Arc`-shared lightweight perturbed replicas (`with_nuclides_and_regions`) |
| | `GpuBufferLayout`, `ThField`, `ThermalHydraulicsModel`, `EigenTol` | Warp-coalesced `[group][cell][comp][replica]` batch buffer layout (`1..=64` replicas), flat TH state fields, TH solver trait, and production/verification convergence tolerances |
| `macro_xs` | `MacroXsField`, `MacroXsState`, `MacroXsArrays` | State-indexed macroscopic cross sections via `cell_to_state: Vec<u32>` indirection, reducing 33-group 3D core heap usage by `23x–1,280x` with zero numerical approximation |
| `core_map` | `CoreMap`, `AssemblyEntry`, `AssemblyZone`, `ControlRodBank`, `CoreInventory`, `reconstruct_core_pin_powers` | Validated hexagonal `(q, r)` core lattice maps, `120°` `C3` rotational sector folding (`to_sector_120`), and conservative pin-power reconstruction |
| `core_regions` | `AxialZoneKind`, `AxialRodWeights`, `SfrRegionIndices`, `build_core_regions_3d`, `build_core_rod_weights_3d`, `build_sfr_cutout_cluster` | Maps `CoreMap` inventories onto 3D `atome-mesh` extruded hex and pin-cutout meshes, including partial-node control-rod tip overlap weights |
| `error` | `DataError`, `DataResult` | Typed domain validation errors |

## Examples

```rust
use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState, f64_order_key};

assert!(f64_order_key(-1.0) < f64_order_key(0.0));
assert_eq!(f64_order_key(-0.0), f64_order_key(0.0));

let s0 = CsrMatrixF64 {
    n_rows: 2,
    n_cols: 2,
    indptr: vec![0, 1, 3],
    indices: vec![0, 0, 1],
    values: vec![0.15, 0.03, 0.25],
};
s0.validate("s0")?;
assert_eq!(s0.transpose()?.entry(0, 1), 0.03);

let field = MacroXsField::from_single_state(4, 2, 1, MacroXsState::zeros(2, 1))?;
field.validate_shapes()?;
assert_eq!(field.n_states(), 1);
# Ok::<(), atome_data::DataError>(())
```

## Verification Commands

Run from the repository root:

```bash
cargo test -p atome-data --locked
cargo clippy -p atome-data --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-data --no-deps
cargo +stable kani -p atome-data -j --output-format terse
```

## Documentation & Links

- Architecture guide: [`doc/ARCHITECTURE-GUIDE.md`](../../doc/ARCHITECTURE-GUIDE.md)
- API reference: <https://docs.rs/atome-data>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT ([`LICENSE`](../../LICENSE))
- Documentation: CC-BY 4.0 ([`doc/LICENSE`](../../doc/LICENSE))
