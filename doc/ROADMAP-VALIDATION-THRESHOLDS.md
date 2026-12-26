# Validation Thresholds — `atome-nuclear`

These are the concrete numeric pass/fail gates required before closing each milestone in [ROADMAP.md](ROADMAP.md).

**Accuracy rule:** every accuracy gate is the same as, or tighter than, the best result APOLLO3 (CEA's reference deterministic code) has published for the same quantity, and each such row cites that result. Unless stated otherwise, the reference is APOLLO3 against `TRIPOLI-4` Monte Carlo on the low-void ASTRID (`CFV`) core and its assemblies (Faure, PhD thesis, Aix-Marseille, 2019). Speed gates are set against APOLLO3's published run times in the same way.

**Quick glossary of units and terms:**
- **pcm:** Per cent mille (`1e-5` reactivity), a standard unit for tiny differences in reactor power balance.
- **CPU oracle:** Exact double-precision (`FP64`) CPU reference run used to verify GPU calculations.
- **RT (Real Time):** Simulation finishes faster than the physical time being simulated (for example, 100 s of reactor transient takes less than 100 s to compute).
- **MMS:** Method of Manufactured Solutions, a mathematical test checking that numerical error shrinks at the expected theoretical rate when the mesh is refined.

---

## M10 — Finish the Current Prototype

| Check | Pass Threshold |
| :--- | :--- |
| CPU 33-group full-core nodal steady state | `<= 10 s` (Apple M2 CPU) |
| CPU 33-group full-core depletion cycle (20–40 steps) | `<= 5 min` |
| CPU 100 s coupled transient | Faster than real time (`< 100 s`) |
| GPU 33-group full-core eigen solve (`G4` / `H100`) | `<= 1 s` |
| GPU full-core coupled thermal-hydraulics solve | `<= 10 s` within `<= 6 GB` VRAM |
| GPU 21-point 33-group S-curve | `<= 5 s` (`>= 4x` speedup) |
| GPU 59-replica 33-group steady uncertainty run | `<= 60 s` |
| GPU vs. CPU FP64 parity | `<= 1e-10` |
| Formal proofs (`Creusot` `C1`–`C47`, `Kani`, `CheckedLaunch`) | `100%` proved / passing (`330` Creusot, `39` Kani, `111/111` `CheckedLaunch`) |

## M15 — Repository Split & Public `atome-sdk`

| Check | Pass Threshold |
| :--- | :--- |
| External consumer parity (`atome-results/superphenix`) | Compiles via `atome-sdk` and matches M10 results bit-identically |
| Formal proofs after split | Zero regression in Creusot and Kani pass counts |
| Unsafe code policy | Zero `unsafe` Rust outside explicit HDF5 and CUDA FFI boundaries |

## M20 — Support Any Reactor Type (`XYZ` Mesh & New Coolants)

| Check | Pass Threshold |
| :--- | :--- |
| Cartesian `XYZ` & square-subchannel MMS convergence | Passes expected order-2 / order-4 convergence rates |
| Reactor portability | Switching reactor type requires configuration only (`atome-sdk`) |
| Sodium fast reactor regression | Zero regression on all existing M10 SFR benchmarks |
| New formal proofs (`C48`–`C52`) | `100%` proved on Cartesian indexing, discontinuity factors, and EOS clamping |

## M25 — Built-In 2D/1D Lattice Solver & Multi-Cycle Burnup

| Check | Pass Threshold |
| :--- | :--- |
| Native 2D lattice reactivity vs. OpenMC reference | Fissile and fertile lattices `<= 16 pcm`; absorber and structure clusters `<= 25 pcm` (APOLLO3 2D vs. `TRIPOLI-4`: `+16` to `+19 pcm` fissile, `+22` to `+26 pcm` fertile with `P3` scattering; `-76` to `-245 pcm` absorbers; up to `+27 pcm` non-borated structures; Tables 3.2, 3.3, 3.5, 3.6) |
| Native 2D pin power distribution vs. OpenMC reference | `<= 0.5%` RMS error |
| Native 2D/1D cross sections on an axially heterogeneous column (fissile, fertile, sodium plenum, reflector) vs. OpenMC 3D reference, nominal and voided | `<= 39 pcm` reactivity in both states, sodium void worth `<= 19 pcm` and `<= 1.2%`, fission rate within `±1%` (APOLLO3 2D/1D: `-58` / `-39 pcm`, `+19 pcm` on `-1,550 pcm`, fission rate within `1%`, Table 4.10) |
| Lattice step speed: full cross-section set for one sodium-core state (7 sub-assembly types, fine groups condensed to 33, 2D MOC + 2D/1D) on one GPU | `<= 4 min` (`>= 10x` the published APOLLO3 time for the same 2D/1D set: `2,400 s` on 20 CPU threads, Guasch 2023, Table 4.11) |
| Multi-cycle GPU pin-resolved burnup (200+ isotopes) | `<= 2 min` |
| New formal proofs (`C53`–`C56`) | `100%` proved on ray tracking and isotope mass conservation |

## M30 — Whole-Plant Thermal-Hydraulics & Core Mechanics

| Check | Pass Threshold |
| :--- | :--- |
| Coupled 100–300 s whole-plant ULOF transient on GPU | Faster than real time (including boiling + natural circulation) |
| Cooling loop energy conservation | `< 1e-12` relative energy balance error |

## M35 — Exact Adjoint Sensitivity, Data Assimilation & Optimization

| Check | Pass Threshold |
| :--- | :--- |
| Adjoint sensitivities vs. finite differences | `< 1e-4` relative error across all observables |
| Analytical uncertainty vs. Monte Carlo ensemble (`BEPU`) | `< 1%` agreement across all responses |
| Automated CI verification | Full sensitivity + `BEPU` verification suite passes in CI |
