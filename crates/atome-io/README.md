# atome-io

Sole filesystem, HDF5, JSON, and cryptographic integrity boundary for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Role & Boundaries

`atome-io` isolates all operating-system IO and C FFI behind a single crate at the edge of the dependency DAG:

- **One-way dependency boundary:** no physics, mesh, neutronics, depletion, or thermal-hydraulics crate may depend on `atome-io`; only top-level drivers (`atome-sdk`, `atome-cli`) call it.
- **Sole C FFI boundary:** `src/hdf5.rs` wraps `c/hdf5_shim.c` (`libhdf5`) behind a single-owner `!Send`/`!Sync` RAII handle (`Hdf5File`) serialized by a global mutex (`HDF5_LOCK`).
- **Fail-closed security & integrity checks:**
  - `manifest.json` reads are hard-capped at `MAX_MANIFEST_BYTES` (`4 MiB`); `CoreMap` JSON reads at `MAX_CORE_MAP_BYTES` (`16 MiB`); scattering Legendre order at `MAX_LEGENDRE_ORDER` (`16`); HDF5 dataset allocations at `MAX_DATASET_ELEMS` (`512 MiB` for `f64`).
  - `NuclearDataBundle` loading streams SHA-256 over the open file descriptor, opens `bundle.h5` via `libhdf5`, and cross-checks `fstat` `(dev, ino, size)` across the OS descriptor and `libhdf5` `H5FD_SEC2` handle to prevent `TOCTOU` file swaps.
  - `c/hdf5_shim.c` validates exact HDF5 datatype class, byte width, integer sign, rank, dimensions, and element counts inside single-open `H5Dopen2` calls before copying into Rust buffers.

## Modules & Capabilities

| Module | Scope |
| :--- | :--- |
| Root (`lib.rs`) | `NuclearDataBundle` directory loader (`manifest.json` + `bundle.h5`, schema `1.0.0`/`1.5.0`/`2.0.0`/`2.1.0`/`3.0.0`, automatic `sigma_0`-axis reversal so `ln(sigma_0)` is strictly ascending), canonical `CoreMap` JSON codec, validation scorecard serialization, `OpenMC` statepoint `/k_combined` and tally readers |
| `hdf5` + `c/hdf5_shim.c` | Private RAII `Hdf5File` wrapper with `HDF5_LOCK` serialization, pre-allocation shape/bounds enforcement (`validate_hdf5_buffer_len` / `checked_hdf5_shape_len`), and exact-drop `H5Fclose` |
| `oracle` | SHA-256-sealed CPU-vs-GPU parity fixture writer and reader (`write_cpu_oracle_dir` / `read_cpu_oracle_dir`) covering four golden suites (`spmv_1g_33g_tri1`, `full_core_steady_pins`, `cram16_batched_64zones`, `m8a_subchannel_slot`), using streaming hash-and-write with path-traversal rejection |
| `error` | Typed `IoError` and `IoResult` |

## Build Requirements & Feature Flags

- Links system `libhdf5` via `pkg-config` (or `HDF5_DIR` fallback in `build.rs`). Setting `DOCS_RS` skips C compilation for documentation builds.
- Feature `test-helpers`: compiles the test-only C helper (`atome_h5_create_mock_openmc_sp`) for generating synthetic `OpenMC` HDF5 statepoints in unit/integration tests.

## Examples

```rust
assert_eq!(atome_io::MAX_MANIFEST_BYTES, 4 * 1024 * 1024);
assert_eq!(atome_io::MAX_LEGENDRE_ORDER, 16);
assert!(atome_io::parse_manifest_bytes(b"").is_err());

let digest = atome_io::oracle::sha256_hex_bytes(b"atome-io");
assert_eq!(digest.len(), 64);
```

## Verification Commands

Run from the repository root:

```bash
cargo test -p atome-io --locked
cargo clippy -p atome-io --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-io --no-deps
make asan-io   # AddressSanitizer verification on the Rust/C HDF5 boundary
```

## Documentation & Links

- TCB & IO boundaries: [`doc/TCB-BOUNDARIES.md`](../../doc/TCB-BOUNDARIES.md)
- API reference: <https://docs.rs/atome-io>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT ([`LICENSE`](../../LICENSE))
- Documentation: CC-BY 4.0 ([`doc/LICENSE`](../../doc/LICENSE))
