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
  - Status: **`9` Rocq files, `72 Qed.` total, `0 Admitted`**, **`10/10`** pinned `opam` packages, **`48/48`** headline theorems audited (`18` closed, `24` stdlib-classical, `6` stdlib-classical + kernel primitives; `300 s` timeout guard), SHA-256 certificate fresh, and **`48/48`** bijection in [`BRIDGE-MAP.md`](BRIDGE-MAP.md).
- [x] **Gate 2 — Layer 2 Regression, Deductive Replay & Bounded Model Checking:**
  - Verified by `make creusot && make layer2 && make kani`.
  - Status: **`115`** in-kernel Creusot proofs + **`24`** `host_audit` Creusot proofs (`verif/` + `why3find.proofs/` committed), **`26 + 2 + 3 = 31`** Kani harnesses verified, and all workspace + `host_audit` unit/doc tests green.
- **Gate 3 — Live CUDA `ExprDag` Equivalence & Hardware Validation:**
  - [x] **CPU-host symbolic DAG & branch-trace equivalence (`make opgraph`):** `3` unit + `7` integration tests passing directly against live `crates/atome-cuda/kernels/{cram16_batched,cmfd_resident,subchannel_th}.cu` (`40/40` CTA arrival perms, full `cram16_branches` & `subchannel_th` trace parity, `8/8` negative mutations caught).
  - [ ] **Live-GPU execution (`compute-sanitizer` & timing delta):** Runs on GPU hosts via `make cuda-sanitize` following [`opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md).
- [x] **Gate 4 — Formatting, Warning-Free Builds & `unsafe` Discipline:**
  - Verified by `make fmt-check && make clippy && make doc-check && make test && make test-no-sfr && make cuda-check && make deny && make machete && make package-check`.
  - Status: `rustfmt`, `clang-format` major `23`, exact 90-col Rust/TOML banners, exact 79-col CUDA/C++20 banners, exact 80-col unique canonical Rocq banners, `#![forbid(unsafe_code)]` on `atome-nuclear-kernel` and `layer2_rust/`, `unsafe` FFI isolated strictly to `atome-io` and `atome-cuda`, `cargo-deny` and `cargo-machete` clean.
- [x] **Gate 5 — Honest TCB, Hypotheses & Caveat Alignment:**
  - Status: Every trust assumption, dynamic-range/sensitivity proxy caveat, NVRTC flag requirement, and concrete-branch limitation is aligned across [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md) and [`BRIDGE-MAP.md`](BRIDGE-MAP.md).
- [ ] **Gate 6 — Automated Creusot Replay in CI (Planned):**
  - `ci.yml` runs `rust-and-proofs` (Linux + macOS), `rocq-replay`, `opgraph-and-export`, `hygiene`, `feature-powerset`, `asan-io`, `msrv` (`1.89.0`), and `kani-verify` (`28 + 3` harnesses) into `ci-gate`. `cargo creusot --replay` runs locally via `make creusot` / `make layer2` until the shared Creusot/Why3 GHCR container image is published.
