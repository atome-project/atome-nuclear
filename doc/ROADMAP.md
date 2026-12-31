# Roadmap — `atome-nuclear`

This roadmap tracks nuclear solver and reactor-family development (`M10` to `M35`). Physics-agnostic infrastructure milestones live in [`atome-core/doc/ROADMAP.md`](https://github.com/atome-project/atome-core/blob/main/doc/ROADMAP.md). For exact numeric pass/fail targets, see [Validation Thresholds](ROADMAP-VALIDATION-THRESHOLDS.md).

---

## Milestones

### M15 (`v0.1.0`) — Nuclear Engine Split & `atome-sfr` *(Status: Complete)*
- Extracted `atome-nuclear` (`atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, `atome-cuda`) from `atome-core`.
- Kept `atome-sdk` family-agnostic behind feature flags (`sfr`, `cuda`).
- Moved plant-specific study models and benchmark runners into `atome-results`.

### M11 (`v0.2.0`) — Layered Formal Verification & Gate 3/6 Closure *(Status: Substantially complete in `atome-nuclear` — awaiting live-GPU Gate 3, GHCR CI runs & post-`0.1.0` patch cleanup)*
- Shipped directly in `atome-nuclear`: `14` crates, `14` Rocq modules (`AtomeNuclear`, **`73/73`** audited headline theorems, `106 Qed.`, `0 Admitted` — incl. `L1_9_WaterSaltEos.v`, `L1_10_MocBurnup.v`, `L1_12_SelfShielding.v`, `OpgraphFlocqAst.v`), `140 + 24` Creusot proofs (`layer2_rust/host_audit/`), `37 + 2 + 11 + 3 = 53` Kani harnesses, `112/112` `CheckedLaunch` (`80` `KernelSig`), `85/85` `feature-powerset`, live `opgraph/` on **all `6/6` `.cu` files** (`cmfd_resident`, `cram16_batched`, `subchannel_th`, `atg_int8_kernels`, `sp3_bsr_kernels`, `moc_2d_kernels`; `4` unit + `16` integration + `3` doc tests, `16` ops incl. `Op::Ldexp`, `16 B` packed `Node`/`Key` arena + `CtaPool`, `40 + 24` CTA perms, `14/14` negative checks: `3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence), `scripts/check_faial_drf.sh` + `make faial-drf`, [`BRIDGE-MAP.md`](BRIDGE-MAP.md) (`73/73`), and deepened [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md).
- Remaining `0.2.0` closure items (Sunday live-GPU Gate 3 `make cuda-sanitize`, post-`0.1.0` drop of pre-publish sibling `[patch.crates-io]`, live execution of `creusot-replay` and `faial-drf` once GHCR images publish): see [`M20-MULTI-REACTOR-SPEC.md`](M20-MULTI-REACTOR-SPEC.md) and [`TODO.md`](TODO.md).

### M20 (`v0.4.0`) — Multi-Reactor Families (`PWR`, `HTGR`, `MSR`/`LFR`) *(Status: Complete in `dev/0.2.0` — see [`M20-MULTI-REACTOR-SPEC.md`](M20-MULTI-REACTOR-SPEC.md))*
- Implemented (`N-M20a`): thermal neutron upscatter (`allow_upscatter = true` GS + `GMRES(m)` escalation), critical soluble boron search (`atome_kernel::BrentSearch`), assembly discontinuity factors (`FaceAdfTable` in `FVM`/`NEM`), and `Schema 2.1.0`/`3.0.0` upscatter CSR + separate `MT=2`/`MT=4` covariance tags.
- Implemented (`N-M20b`/`N-M20c`): `CoolantEos` (`WaterEos`, `HeliumEos`, `SaltEos`, `LeadEos`), contracts **`C50`–`C52`** (`L1_9_WaterSaltEos.v`), and family crates `crates/atome-pwr`, `crates/atome-htgr`, `crates/atome-msr` behind `atome-sdk` feature flags (`sfr`, `pwr`, `htgr`, `msr`, `all-families`, `cuda`).

### M25 (`v0.6.0`) — Built-In 2D/1D Lattice Solver & Multi-Cycle Burnup *(Status: Implemented in `dev/0.2.0`; live GPU validation pending)*
- Built `2D MOC` coupled with 1D axial transport (`2D/1D`) and core–reflector traverse calculations (`atome_neutronics::moc`) plus header-free CUDA kernel `moc_2d_kernels.cu` (`atome_cuda::moc_gpu`).
- Built multi-cycle refueling, assembly shuffling, cooling periods, and `180`-nuclide reference chain (`atome_depletion::multicycle`) with contracts **`C53`–`C56`** (`L1_10_MocBurnup.v`).

### M30 (`v0.8.0`) — Whole-Plant Thermal-Hydraulics & Core Mechanics *(Status: Implemented in `dev/0.2.0`)*
- Implemented primary/secondary cooling loops (`plant_loop.rs`), two-phase boiling physics (`two_phase.rs`), and 3D core mechanics feedback (`core_mechanics.rs`).

### M35 (`v1.0.0`) — Exact Adjoint Sensitivity, Data Assimilation & Optimization *(Status: Implemented in `dev/0.2.0`)*
- Implemented exact discrete-adjoint `GPT` sensitivities and `GLLS` data assimilation (`atome_neutronics::gpt`, `atome_sdk::sensitivity`).
