# atome-nuclear

**`atome-nuclear`** is the nuclear reactor physics engine of the **[Atome Project](https://github.com/atome-project)**.

It builds directly on the physics-agnostic verified foundation in [`atome-core`](https://github.com/atome-project/atome-core) (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`) and follows a **3-tier Rust and CUDA architecture**:

1. **Tier 1 — Nuclear engine crates:** `atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, and feature-gated `atome-cuda` (`cudarc` optional behind `--features cuda`).
2. **Tier 2 — Reactor-family crates:** `atome-sfr` (liquid-sodium fast reactors), `atome-pwr`, `atome-htgr`, and `atome-msr`.
3. **Tier 3 — Public facade & CLI:** `atome-sdk` (feature-gated `features = ["sfr", "pwr", "htgr", "msr", "all-families", "cuda"]`; works cleanly with `--no-default-features`) and `atome-cli`.

---

## Verified Baseline

- **Layer 1 Rocq proofs:** `14` modules (`AtomeNuclear`, **`73/73`** audited headline theorems, **`106` total `Qed.`** incl. helpers, `0 Admitted`) in `rocq/theories/` (`make rocq && make check-assumptions`) + SHA-256 `scripts/export_mox_k/`.
- **Creusot deductive proofs:** `140` proved files in `atome-nuclear-kernel` (`make creusot`) + `24` in isolated `layer2_rust/host_audit/` (`make layer2`).
- **Kani symbolic `f64` harnesses:** `55` total (`37` `atome-nuclear-kernel` + `2` `atome-data` + `13` `atome-continuous-mc` + `3` in `layer2_rust/host_audit/`).
- **Layer 3 live CUDA `ExprDag` equivalence:** `opgraph/` (`4` unit + `16` integration + `3` doc tests, `16` ops incl. `Op::Ldexp`, packed `16 B` `Node`/`Key` side-table arena + persistent `CtaPool`, `40 + 24` CTA perms, `14/14` negative checks: `3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence) compiled directly against all `6/6` `crates/atome-cuda/kernels/*.cu` files (`cmfd_resident`, `cram16_batched`, `subchannel_th`, `atg_int8_kernels`, `sp3_bsr_kernels`, `moc_2d_kernels`).
- **CUDA launch safety & Faial DRF:** `112/112` `CheckedLaunch` sites across `6` header-free C++20 `.cu` kernel files (`80` `KernelSig` descriptors matching all `80` `__global__` kernels + `80` balanced `/*@ ... @*/` Faial DRF annotation blocks).
- **Feature matrix & lints:** `85/85` `cargo-hack --feature-powerset` checks, `#![forbid(unsafe_code)]` on `atome-nuclear-kernel` and `layer2_rust/`, zero warnings under `CARGO_ENCODED_RUSTFLAGS="-Dwarnings"` and `clippy --workspace --all-targets -- -D warnings`, exact 90-column Rust / 79-column CUDA & C++20 / 80-column Rocq style checkers.

## Toolchain, MSRV, HDF5 & Error Strategy

- **MSRV (`rust-version = "1.89"`):** all 14 workspace crates (including `atome-cuda`, `atome-pwr`, `atome-htgr`, `atome-msr`, and `atome-continuous-mc`) compile on **stable Rust `>= 1.89`** (edition `2024`, `resolver = "3"`, zero unstable `#![feature(...)]`). Aligned with `atome-core` `1.89`, `creusot-std-proc 0.16.0` (`let`-chains), locked `uuid 1.29.3`, and `cargo package --workspace`. The pinned `rust-toolchain.toml` (`nightly-2026-10-26`) is strictly for local `Creusot 0.16` verification; CI jobs pin `RUSTUP_TOOLCHAIN` explicitly.
- **CPU-only default `atome-cuda`:** `cudarc` is strictly optional behind `--features cuda`, so default workspace builds stay pure Rust and automatically execute all **20** C++20 `-ffp-contract=off` kernel emulation tests in CI.
- **System HDF5 (`atome-io`):** links `libhdf5` via `pkg-config` (`brew install hdf5 pkg-config` on macOS, `apt install libhdf5-dev pkg-config` on Debian/Ubuntu; `docs.rs` skips C compilation under `DOCS_RS`).
- **Verification `cfg` flags:** `#[cfg(creusot)]` and `#[cfg(kani)]` are inactive during ordinary downstream builds; unit tests in `atome-nuclear-kernel` use `#[cfg(all(test, not(creusot)))]`.
- **Two-tier error strategy:** Creusot-verified `atome-nuclear-kernel` re-exports `atome_kernel::SolverErr`; all other crates use `thiserror::Error`.
- **Isolated `unsafe` FFI:** restricted strictly to `atome-io/src/hdf5.rs` (`libhdf5`) and `atome-cuda` (`cudarc`/CUDA), each with a single crate-level `#![allow(unsafe_code, reason = ...)]` and `SAFETY:` banners on every block.
- **Per-crate READMEs:** each crate ships its own `crates/*/README.md` for crates.io (`readme = "README.md"`).

---

## Quick Start

Both repositories live as siblings (`../atome-core` and `../atome-nuclear`):

```bash
make help              # List available targets
make build             # Build the workspace (--locked)
make test              # Run all workspace tests + doc-tests (incl. 20 atome-cuda emulation tests)
make test-no-sfr       # Verify atome-sdk compiles & passes with --no-default-features
make nextest           # Run tests via cargo-nextest + doctests
make clippy            # Workspace clippy with -D warnings
make doc-check         # Build workspace rustdoc with -D warnings
make fmt-check         # Rustfmt + 90-col Rust + 79-col CUDA/C++20 + 80-col Rocq style checkers
make cuda-check        # Feature-gated CUDA check, clippy, and gate tests
make cuda-sanitize     # NVIDIA compute-sanitizer (memcheck/racecheck/initcheck; GPU hosts)
make deny              # License, advisory, ban, and source policy (all 14 crates)
make machete           # Unused dependency check (all 14 crates)
make feature-powerset  # Test all 85 feature combinations (cargo-hack --feature-powerset)
make asan-io           # AddressSanitizer on atome-io (Rust + C shim on Linux CI)
make msrv-check        # Verify rust-version = 1.89 (cargo-msrv)
make semver-check      # API compatibility check (informational until post-0.1.0)
make cov               # Generate lcov.info coverage report (cargo-llvm-cov)
make careful           # Extra nightly stdlib/UB assertions (cargo-careful)
make fuzz-smoke        # 60s smoke fuzz of JSON/ATGTT/HDF5 parsers (cargo-fuzz)
make package-check     # Verify crates.io package tarballs (cargo package --workspace)
make check-all         # Run fmt-check, clippy, doc-check, test, test-no-sfr, cuda-check, deny, machete, package-check
make creusot             # Replay all 140 Creusot proof files in atome-nuclear-kernel
make kani                # Run all 39 Kani harnesses (37 nuclear-kernel + 2 data)
make rocq                # Build all 14 Rocq Layer 1 modules (AtomeNuclear, Dune out-of-tree)
make check-assumptions   # Audit all 73 headline Layer 1 theorems
make check-bridge-map    # Verify 73/73 doc/BRIDGE-MAP.md bijection
make check-trusted       # Verify 0 #[trusted] attributes across crates/ and layer2_rust/
make export-mox-k-check  # Verify MoxKCoeffs.v SHA-256 against Carbajo (2001) generator
make layer2              # Test, clippy, Creusot, and Kani check layer2_rust/ (host_audit)
make opgraph             # C++20 <-> Rust ExprDag tests on live crates/atome-cuda/kernels/
make faial-drf           # Faial DRF verification across all 6 .cu kernel files
make docs-specs          # Compile ATOME-SPEC-01/02 PDFs to export/
```

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `crates/` | `atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-cuda`, `atome-sfr`, `atome-pwr`, `atome-htgr`, `atome-msr`, `atome-continuous-mc`, `atome-sdk`, and `atome-cli` (each with its own `README.md`) |
| `verif/` | Replayed Creusot / Why3 `.coma` verification modules (`140` proofs) |
| `why3find.proofs/` | Replayed Why3 proof session records (`140` `.json` files) |
| `deny.toml` | `cargo-deny` v2 policy (licenses, advisories, bans, sources) |
| `rocq/` | Layer 1 `AtomeNuclear` Rocq `9.3.1` + Flocq + Interval proofs (`14` files, `73/73` headline / `106` `Qed.`) |
| `layer2_rust/` | Isolated `host_audit` Layer 2 verification workspace (`24` Creusot proofs, `3` Kani) |
| `opgraph/` | Layer 3 C++20/Rust symbolic `ExprDag` harness compiling all `6/6` live `crates/atome-cuda/kernels/*.cu` (`4` unit + `16` integration + `3` doc tests; [`opgraph/README.md`](opgraph/README.md)) |
| `doc/specs/` | Formal specifications (`ATOME-SPEC-01` physics & `ATOME-SPEC-02` numerics) |
| `doc/` | [Overview](doc/OVERVIEW.md), [problem spec](doc/PROBLEM.md), [proof layers](doc/PROOF-LAYERS.md), [bridge map](doc/BRIDGE-MAP.md), [TCB boundaries](doc/TCB-BOUNDARIES.md), [gates](doc/TESTING-AND-PROMOTION.md), [architecture guide](doc/ARCHITECTURE-GUIDE.md), [`M20-MULTI-REACTOR-SPEC.md`](doc/M20-MULTI-REACTOR-SPEC.md), [`TODO.md`](doc/TODO.md), [roadmap](doc/ROADMAP.md), [thresholds](doc/ROADMAP-VALIDATION-THRESHOLDS.md), and [doc license](doc/LICENSE) |
| `SECURITY.md` | [Private vulnerability disclosure policy](SECURITY.md) and isolated FFI safety posture |
| `scripts/` | Style checkers (Rust/CUDA/C++20/Rocq), Rocq axiom/assumption/switch checks, bridge-map & Faial DRF checks, `export_mox_k`, CI, and GPU benchmark runners |
| `fuzz/` | Targeted `cargo-fuzz` harnesses (manifest JSON, core-map JSON, `.atgtt`, HDF5 statepoint) |
| `.github/workflows/` | GitHub Actions CI (`ci.yml`) and weekly verification (`weekly.yml`) |
| `Makefile` | Root build, test, lint, proof, and spec-build commands |
| `CHANGELOG.md` | Version history and release map (`0.1.0` = `M10` to `1.0.0` = `M35`) |

---

## Companion Repositories

- [`.github`](https://github.com/atome-project/.github) · [`atome-core`](https://github.com/atome-project/atome-core) · [`atome-ndgen`](https://github.com/atome-project/atome-ndgen) · [`atome-results`](https://github.com/atome-project/atome-results) · [`atome-articles`](https://github.com/atome-project/atome-articles) · [`atome-proof-layering`](https://github.com/atome-project/atome-proof-layering) · [`atome-mc`](https://github.com/atome-project/atome-mc)

## Licenses

- **Source code:** MIT License ([`LICENSE`](LICENSE)).
- **Documentation and non-code assets:** CC-BY 4.0 ([`doc/LICENSE`](doc/LICENSE)).
