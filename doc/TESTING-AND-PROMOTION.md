# Verification Gates & Audit Status (`atome-nuclear`)

This document defines the six verification gates enforced on **`atome-nuclear`** and distinguishes what is **verified locally / in CI** versus **pending live GPU hardware**.

---

## 1. Verification Tiers

| Tier | Applies To | Required Gates | Execution |
| :--- | :--- | :--- | :--- |
| **Tier A (Foundational Proofs & Docs)** | `rocq/theories/*.v`, `doc/TCB-BOUNDARIES.md`, `doc/BRIDGE-MAP.md` | Gate 1 + Gate 5 | Local `make check-all` + CI (`rocq-replay`, `opgraph-and-export`) |
| **Tier B (Rust Verification & Crates)** | `crates/*`, `layer2_rust/host_audit/` | Gates 1, 2, 4, 5, 6 | Local `make check-all` + CI (`rust-and-proofs`, `kani-verify`, `hygiene`, `asan-io`, `msrv`) |
| **Tier C (CUDA / NVRTC Kernels)** | `crates/atome-cuda/kernels/*.cu`, `opgraph/` | All 6 gates + live-GPU sanitizer & timing delta | Local `make opgraph` + CI (`opgraph-and-export`) + GPU host |

---

## 2. Six Verification Gates (Live Status)

- [x] **Gate 1 — Zero Unapproved Axioms, Locked Dependencies & Fresh Bridge Map:**
  - Verified by `make rocq && make check-rocq-switch && make check-axioms-strict && make check-assumptions && make export-mox-k-check && make check-bridge-map`.
  - Status: **`14` Rocq files, `106 Qed.` total, `0 Admitted`**, **`10/10`** pinned `opam` packages, **`73/73`** headline theorems audited (`20` closed, `47` stdlib-classical, `6` stdlib-classical + kernel primitives; `300 s` timeout guard), SHA-256 certificate fresh, and **`73/73`** bijection in [`BRIDGE-MAP.md`](BRIDGE-MAP.md).
- [x] **Gate 2 — Layer 2 Regression, Deductive Replay & Bounded Model Checking:**
  - Verified by `make creusot && make layer2 && make kani`.
  - Status: **`140`** in-kernel Creusot proofs + **`24`** `host_audit` Creusot proofs (`verif/` + `why3find.proofs/` committed), **`37 + 2 + 11 + 3 = 53`** Kani harnesses verified, and all workspace + `host_audit` unit/doc tests green.
- **Gate 3 — Live CUDA `ExprDag` Equivalence & Hardware Validation:**
  - [x] **CPU-host symbolic DAG & branch-trace equivalence (`make opgraph`):** `4` unit + `16` integration + `3` doc tests passing directly against all **6/6** live `crates/atome-cuda/kernels/{cram16_batched,cmfd_resident,subchannel_th,atg_int8_kernels,sp3_bsr_kernels,moc_2d_kernels}.cu` (`16` ops incl. `Op::Ldexp`, `16 B` packed `Node`/`Key` arena + `CtaPool`, `40 + 24` CTA arrival perms, full `cram16_branches`/`subchannel_th`/`sp3_extended`/`sp3_pcg_pipeline`/`sp3_lanes`/`moc_2d_sweep` trace parity, **`14/14`** negative checks: `3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence caught).
  - [ ] **Live-GPU execution (`compute-sanitizer` & timing delta):** Runs on GPU hosts via `make cuda-sanitize` following [`opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md).
  - [ ] **Live Faial DRF solver (`make faial-drf`):** `scripts/check_faial_drf.sh` and CI job `faial-drf` (`ghcr.io/atome-project/faial-drf:2026.12`) are wired; local pre-flight confirms header-free NVRTC cleanliness and `80` balanced `/*@...@*/` blocks across all `6/6` `.cu` files (`112/112` `CheckedLaunch`, `80` `KernelSig`) pending GHCR publish.
- [x] **Gate 4 — Formatting, Warning-Free Builds & `unsafe` Discipline:**
  - Verified by `make fmt-check && make clippy && make doc-check && make test && make test-no-sfr && make cuda-check && make deny && make machete && make package-check`.
  - Status: `rustfmt`, `clang-format` major `23`, exact 90-col Rust/TOML banners, exact 79-col CUDA/C++20 banners, exact 80-col unique canonical Rocq banners, `#![forbid(unsafe_code)]` on `atome-nuclear-kernel` and `layer2_rust/`, `unsafe` FFI isolated strictly to `atome-io` and `atome-cuda`, `85/85` `feature-powerset`, `cargo-deny` and `cargo-machete` clean across all `14` crates.
- [x] **Gate 5 — Honest TCB, Hypotheses & Caveat Alignment:**
  - Status: Every trust assumption, dynamic-range/sensitivity proxy caveat, NVRTC flag requirement, and concrete-branch limitation is aligned across [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md).
- [ ] **Gate 6 — Automated Creusot Replay in CI (Wired; Awaiting GHCR Publish):**
  - `ci.yml` wires `rust-and-proofs` (Linux + macOS), `rocq-replay`, `creusot-replay` (`ghcr.io/atome-project/creusot-why3:0.16`), `faial-drf` (`ghcr.io/atome-project/faial-drf:2026.12`), `opgraph-and-export`, `hygiene`, `feature-powerset`, `asan-io`, `msrv` (`1.89.0`), and `kani-verify` (`39 + 3` harnesses) into `ci-gate`. Live `creusot-replay` and `faial-drf` CI execution await publishing `atome-ci-images` to GHCR (visibility set to Public); `cargo creusot --replay` continues to pass locally via `make creusot` / `make layer2`.
