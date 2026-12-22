# Changelog — `atome-nuclear`

All notable changes to **`atome-nuclear`** are documented in this file.

Releases follow the shared project scale where **`0.1.0`** corresponds to **`M10`** and **`1.0.0`** corresponds to **`M35`**.

## Version Map (`0.1.0` → `1.0.0`)

| Version | Milestone | Status | Goal in `atome-nuclear` |
| :--- | :--- | :--- | :--- |
| **`0.1.0`** | **M10** | Complete *(H100 optional)* | Pre-split verified baseline (`330` Creusot, `39` Kani, `111/111` `CheckedLaunch`) |
| **`0.2.0`** | **M15** | Complete | Extracted nuclear crates (`atome-nuclear-kernel`, solvers, `atome-sfr`, `atome-sdk`, `atome-cli`, `atome-cuda`) atop physics-agnostic `atome-core` |
| **`0.3.0`** | **M11** | Next | Layered verification (`Rocq` Layer 1, `Faial` DRF, CUDA op-graph) in `atome-proof-layering` |
| **`0.4.0`** | **M20** | Planned | Multi-reactor support: thermal upscatter, `atome-pwr`/Water/Lead/Helium/Salt crates |
| **`0.6.0`** | **M25** | Planned | Native built-in `2D MOC` + `2D/1D` lattice solver on GPU and multi-cycle burnup |
| **`0.8.0`** | **M30** | Planned | Whole-plant coupled loop thermal-hydraulics, two-phase boiling dynamics, and 3D core mechanics |
| **`1.0.0`** | **M35** | Planned | Exact discrete-adjoint `GPT` sensitivities, `GLLS` data assimilation, and gradient-based core optimization |

---

## [0.2.0] — M15 Nuclear Engine Extraction (Unreleased Tag)

### Added
- Created standalone **`atome-nuclear`** workspace consuming sibling **`../atome-core`** (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`).
- Extracted **`crates/atome-nuclear-kernel`** (`17` modules, `114` Creusot proof files, `26` Kani harnesses).
- Moved `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, and excluded `atome-cuda` from `atome-core`.
- Added **`crates/atome-data/src/core_regions.rs`** hosting SFR core-region, axial rod-weight, and cutout-cluster builders decoupled from `atome-mesh`.
- Re-exported `atome_nuclear_kernel` from `atome-sfr` and `atome-sdk`.
- Moved `doc/specs/` (`ATOME-SPEC-01/02`), `doc/ROADMAP-VALIDATION-THRESHOLDS.md`, and CUDA tooling scripts into `atome-nuclear`.
