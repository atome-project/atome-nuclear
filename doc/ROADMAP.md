# Roadmap — `atome-nuclear`

This roadmap tracks nuclear solver and reactor-family development (`M10` to `M35`). Physics-agnostic infrastructure milestones live in [`atome-core/doc/ROADMAP.md`](https://github.com/atome-project/atome-core/blob/main/doc/ROADMAP.md). For exact numeric pass/fail targets, see [Validation Thresholds](ROADMAP-VALIDATION-THRESHOLDS.md).

---

## Milestones

### M15 (`v0.1.0`) — Nuclear Engine Split & `atome-sfr` *(Status: Complete)*
- Extracted `atome-nuclear` (`atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, `atome-cuda`) from `atome-core`.
- Kept `atome-sdk` family-agnostic behind feature flags (`sfr`, `cuda`).
- Moved plant-specific study models and benchmark runners into `atome-results`.

### M11 (`v0.2.0`) — Layered Formal Verification *(Status: Next — in [`atome-proof-layering`](https://github.com/atome-project/atome-proof-layering))*
- Discharge `Rocq` Layer 1 theorems (`L1_5_F32Precond.v`, `L1_6_ChebyshevClosures.v`, `L1_7_GpuReductions.v`).
- Prove data-race freedom (`Faial`) across all 5 `.cu` kernel files and validate CUDA ↔ Rust mirror op-graph equivalence.

### M20 (`v0.4.0`) — Multi-Reactor Families (`PWR`, `HTGR`, `MSR`) *(Status: Planned)*
- Add thermal neutron upscatter, soluble boron searches, and assembly discontinuity factors.
- Add dedicated family crates (`crates/atome-pwr`, `crates/atome-htgr`, `crates/atome-msr`) behind `atome-sdk` feature flags alongside `crates/atome-sfr`.
- Extend Creusot and Kani proofs (`C48+`) to cover new coolant and closure models.

### M25 (`v0.6.0`) — Built-In 2D/1D Lattice Solver & Multi-Cycle Burnup *(Status: Planned)*
- Build a native GPU-accelerated 2D Method of Characteristics (`2D MOC`) coupled with 1D axial transport (`2D/1D`) and core–reflector traverse calculations.
- Support multi-cycle refueling, assembly shuffling, cooling periods, and 150–300 tracked isotopes.

### M30 (`v0.8.0`) — Whole-Plant Thermal-Hydraulics & Core Mechanics *(Status: Planned)*
- Model full primary and secondary cooling loops, two-phase boiling physics, and 3D core mechanics feedback.

### M35 (`v1.0.0`) — Exact Adjoint Sensitivity, Data Assimilation & Optimization *(Status: Planned)*
- Compute exact discrete-adjoint `GPT` sensitivities and `GLLS` data assimilation on GPU through `atome-sdk`.
