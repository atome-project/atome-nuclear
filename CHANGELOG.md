# Changelog — `atome-nuclear`

All notable changes to **`atome-nuclear`** are documented in this file.

The initial public crates.io release **`0.1.0`** packages the extracted nuclear engine workspace (`M10` + `M15`) atop published `atome-core` `0.1.0`.

## Version Map (`0.1.0` → `1.0.0`)

| Version | Milestone | Status | Goal in `atome-nuclear` |
| :--- | :--- | :--- | :--- |
| **`0.1.0`** | **M10 + M15** | Ready for release | Initial public crates.io release: extracted nuclear crates (`atome-nuclear-kernel`, solvers, `atome-cuda`, `atome-sfr`, `atome-sdk`, `atome-cli`), Creusot `0.16` (`115` proof files; `344` combined), `28` Kani harnesses (`39` combined), `111/111` `CheckedLaunch`, MSRV `1.89` |
| **`0.2.0`** | **M11 + M20/M25/M30/M35** | Ready for release | `14` crates (incl. `atome-continuous-mc` with Schema `3.0.0-ce` `S(alpha,beta)`), `14` Rocq / `73/73` headline / `106 Qed.`, `140 + 24` Creusot, `37 + 2 + 11 + 3 = 53` Kani, `6/6` live `opgraph` (`16` equiv tests & `14/14` negative checks), `112/112` `CheckedLaunch`, `80` `KernelSig`, `20` C++20 emu tests, `85/85` `feature-powerset`; thermal lattice Tone/Carlvik, 8-ring `Gd`, `BranchTable` tensor-product PCHIP, SPH equivalence; `atome-mc-kernel` stays pinned at `0.1.0` |
| **`0.4.0`** | **M20** | Complete in `dev/0.2.0` | Multi-reactor support: thermal upscatter, `ADF`, boron search, `CoolantEos` (`C50`–`C52`), `atome-pwr`/`atome-htgr`/`atome-msr` behind `atome-sdk` |
| **`0.6.0`** | **M25** | Implemented in `dev/0.2.0` | Built-in `2D MOC` + `2D/1D` lattice solver + `moc_2d_kernels.cu` and multi-cycle burnup (`C53`–`C56`) |
| **`0.8.0`** | **M30** | Implemented in `dev/0.2.0` | Whole-plant coupled loop thermal-hydraulics, two-phase boiling physics, and 3D core mechanics |
| **`1.0.0`** | **M35** | Implemented in `dev/0.2.0` | Exact discrete-adjoint `GPT` sensitivities and `GLLS` data assimilation via `atome-sdk::sensitivity` |

---

## [0.2.0] - 2026-12-31

### Added & Changed
- **Multi-reactor & continuous-MC expansion (`15` workspace crates; `13` publishable):** Added `atome-pwr`, `atome-htgr`, `atome-msr`, `atome-continuous-mc` (`publish = false`, Schema `3.0.0-ce` `S(alpha,beta)`), and `atome-reactor-rt` (`publish = false`), while **`atome-mc-kernel` stays pinned at `0.1.0`** to protect its frozen proofs.
- **Physics & numerical solvers:** Built-in `2D MOC` + `2D/1D` lattice solver + `moc_2d_kernels.cu`, thermal lattice Tone/Carlvik self-shielding, 8-ring `Gd`, `BranchTable` tensor-product PCHIP, SPH equivalence, multi-cycle burnup, whole-plant coupled loop thermal-hydraulics, two-phase boiling, 3D core mechanics, and discrete-adjoint `GPT`/`GLLS` sensitivities (`atome-sdk::sensitivity`).
- **Verification closure:** `14` Rocq modules / `73/73` headline theorems / `106 Qed.`, `140 + 24` Creusot `.coma`, `37 + 2 + 11 + 3 = 53` Kani harnesses, `6/6` live `opgraph`, `112/112` `CheckedLaunch`, `80` `KernelSig`, `20` C++20 emu tests, and `85/85` `feature-powerset`.
- **CPU Pass 3 (Apple M2 PMU) & L4 `sm_89` Pass 2 GPU cert:** `continuous_mc_godiva` `t=8` `10.14M p/s` (`2.03×`), `t=1` `1.31×`, `pcg_fine` `1.15×`; L4 `sm_89` Pass 2 achieved `0`-spill / `0`-hazard across all kernels including `atg_int8_kernels.cu` Ozaki INT8 GEMM and `cmfd_resident.cu`.
- **Hygiene & specifications:** Unified error/logging/doctest hygiene across all crates, and upgraded `ATOME-SPEC-01` (`main_physics.typ`) and `ATOME-SPEC-02` (`main_numerics.typ`) to `v3.0` (incl. continuous-MC fusion and cosmology/astrophysics chapters).

---

## [0.1.0] — Initial Public Release (`M10` + `M15` + Creusot `0.16`)

### Added & Changed
- Created standalone **`atome-nuclear`** workspace consuming **`atome-core`** `0.1.0` (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`).
- Extracted **`crates/atome-nuclear-kernel`** (`17` modules, **`115` Creusot proof files**, `26` Kani harnesses), `atome-data` (`2` Kani harnesses), `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, and isolated `atome-cuda` (`111/111` `CheckedLaunch`, `79` `KernelSig`).
- Added **`crates/atome-data/src/core_regions.rs`** hosting SFR core-region, axial rod-weight, and cutout-cluster builders decoupled from `atome-mesh`.
- Added crates.io publication metadata (`rust-version = "1.89"`, `resolver = "3"`, `documentation`, defensive `[package] exclude`, per-crate `crates/*/README.md`), unified `atome-cuda` into the root workspace (eliminating its duplicated `[lints]` and standalone `Cargo.lock` while keeping `cudarc` optional behind `--features cuda`), fixed 4 `Cow` `.to_vec()` calls in `atome-cuda/tests/kernel_emulation.rs` (running all 19 C++20 emulation tests in CI), resolved 4 rustdoc warnings in `atome-neutronics`, tightened the `atome-neutronics` public API surface (opaque `ScalarPrecond`/`Block2x2Precond`, internal `envelope`/`ndchol`/`wielandt_iter`/`atg::*`/`transient::*` modules), added 20 compiled crate-root doc-tests (4 each in `atome-data`/`atome-neutronics`, 3 each in `atome-io`/`atome-sdk`), added `tests/integration.rs` suites for `atome-data` and `atome-io`, consolidated crate-level `#![allow(unsafe_code)]` in `atome-cuda/src/lib.rs`, added `#[must_use]` on `Hdf5File`, standardized `#[cfg(all(test, not(creusot)))]` in `atome-nuclear-kernel`, removed 15 test-only redundant clones, switched `make package-check` to `cargo package --workspace --no-verify --allow-dirty`, added `make help` / `make doc-check` / `make check-all`, and hardened CI (`actions/checkout@v6` for SHA-256 repos, explicit `RUSTUP_TOOLCHAIN` per job, `shellcheck`, `CARGO_ENCODED_RUSTFLAGS="-Dwarnings"`, `ubuntu-latest` + `macos-latest` with HDF5 & C++20 emulation, mandatory `kani-verify` with `Kani 0.68.0`, and `ci-gate`).
- Moved `doc/specs/` (`ATOME-SPEC-01/02`), `doc/ROADMAP-VALIDATION-THRESHOLDS.md`, and CUDA tooling scripts into `atome-nuclear`.
