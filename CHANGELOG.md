# Changelog — `atome-nuclear`

All notable changes to **`atome-nuclear`** are documented in this file.

The initial public crates.io release **`0.1.0`** packages the extracted nuclear engine workspace (`M10` + `M15`) atop published `atome-core` `0.1.0`.

## Version Map (`0.1.0` → `1.0.0`)

| Version | Milestone | Status | Goal in `atome-nuclear` |
| :--- | :--- | :--- | :--- |
| **`0.1.0`** | **M10 + M15** | Ready for release | Initial public crates.io release: extracted nuclear crates (`atome-nuclear-kernel`, solvers, `atome-cuda`, `atome-sfr`, `atome-sdk`, `atome-cli`), Creusot `0.16` (`115` proof files; `344` combined), `28` Kani harnesses (`39` combined), `111/111` `CheckedLaunch`, MSRV `1.89` |
| **`0.2.0`** | **M11** | Substantially complete | Layered verification shipped in-repo (`13` crates, `12` Rocq / `63/63` headline / `95 Qed.`, `137 + 24` Creusot, `34 + 2 + 3 = 39` Kani, `6/6` live `opgraph` with `16` equiv tests & `14/14` negative checks, `112/112` `CheckedLaunch`, `80` `KernelSig`, `85/85` `feature-powerset`); `creusot-replay` & `faial-drf` CI jobs wired (await GHCR publish); Sunday live-GPU Gate 3 & post-`0.1.0` sibling patch drop pending |
| **`0.4.0`** | **M20** | Complete in `dev/0.2.0` | Multi-reactor support: thermal upscatter, `ADF`, boron search, `CoolantEos` (`C50`–`C52`), `atome-pwr`/`atome-htgr`/`atome-msr` behind `atome-sdk` |
| **`0.6.0`** | **M25** | Implemented in `dev/0.2.0` | Built-in `2D MOC` + `2D/1D` lattice solver + `moc_2d_kernels.cu` and multi-cycle burnup (`C53`–`C56`) |
| **`0.8.0`** | **M30** | Implemented in `dev/0.2.0` | Whole-plant coupled loop thermal-hydraulics, two-phase boiling physics, and 3D core mechanics |
| **`1.0.0`** | **M35** | Implemented in `dev/0.2.0` | Exact discrete-adjoint `GPT` sensitivities and `GLLS` data assimilation via `atome-sdk::sensitivity` |

---

## [0.1.0] — Initial Public Release (`M10` + `M15` + Creusot `0.16`)

### Added & Changed
- Created standalone **`atome-nuclear`** workspace consuming **`atome-core`** `0.1.0` (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`).
- Extracted **`crates/atome-nuclear-kernel`** (`17` modules, **`115` Creusot proof files**, `26` Kani harnesses), `atome-data` (`2` Kani harnesses), `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, and isolated `atome-cuda` (`111/111` `CheckedLaunch`, `79` `KernelSig`).
- Added **`crates/atome-data/src/core_regions.rs`** hosting SFR core-region, axial rod-weight, and cutout-cluster builders decoupled from `atome-mesh`.
- Added crates.io publication metadata (`rust-version = "1.89"`, `resolver = "3"`, `documentation`, defensive `[package] exclude`, per-crate `crates/*/README.md`), unified `atome-cuda` into the root workspace (eliminating its duplicated `[lints]` and standalone `Cargo.lock` while keeping `cudarc` optional behind `--features cuda`), fixed 4 `Cow` `.to_vec()` calls in `atome-cuda/tests/kernel_emulation.rs` (running all 19 C++20 emulation tests in CI), resolved 4 rustdoc warnings in `atome-neutronics`, tightened the `atome-neutronics` public API surface (opaque `ScalarPrecond`/`Block2x2Precond`, internal `envelope`/`ndchol`/`wielandt_iter`/`atg::*`/`transient::*` modules), added 20 compiled crate-root doc-tests (4 each in `atome-data`/`atome-neutronics`, 3 each in `atome-io`/`atome-sdk`), added `tests/integration.rs` suites for `atome-data` and `atome-io`, consolidated crate-level `#![allow(unsafe_code)]` in `atome-cuda/src/lib.rs`, added `#[must_use]` on `Hdf5File`, standardized `#[cfg(all(test, not(creusot)))]` in `atome-nuclear-kernel`, removed 15 test-only redundant clones, switched `make package-check` to `cargo package --workspace --no-verify --allow-dirty`, added `make help` / `make doc-check` / `make check-all`, and hardened CI (`actions/checkout@v6` for SHA-256 repos, explicit `RUSTUP_TOOLCHAIN` per job, `shellcheck`, `CARGO_ENCODED_RUSTFLAGS="-Dwarnings"`, `ubuntu-latest` + `macos-latest` with HDF5 & C++20 emulation, mandatory `kani-verify` with `Kani 0.68.0`, and `ci-gate`).
- Moved `doc/specs/` (`ATOME-SPEC-01/02`), `doc/ROADMAP-VALIDATION-THRESHOLDS.md`, and CUDA tooling scripts into `atome-nuclear`.
