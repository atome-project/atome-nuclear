# Threat Model & Trusted Computing Base (`atome-nuclear`)

This document defines the assurance boundaries, residual trust assumptions, explicit non-goals, hypothesis-preservation contracts, and concrete failure-mode mitigations for everything verified inside **`atome-nuclear`**.

---

## 1. Trusted Computing Base Matrix

| Component | Verification Mechanism | Assured Property | Residual TCB (Unproved) |
| :--- | :--- | :--- | :--- |
| **Layer 1 (`rocq/theories/`, `AtomeNuclear`)** | `Rocq 9.3.1` + `Flocq 4.2.2` + `Interval 4.11.5` (`9` files, **`72 Qed.`**, **`48/48`** headline theorems audited: `18` closed, `24` stdlib-classical, `6` stdlib-classical + kernel primitives) | Carbajo (2001) fresh-MOX `k(T) <= 1e-8 K` incl. `u` rounding error, constructive binary `Z` `ZAI` bijection & LFP disjointness (`C1`), Bateman non-negativity clamping & `binary64` exactness (`C9`), CRAM substep schedule (`C10`), odCMFD damping ladder (`C28`), stall/Picard rules (`C32`), PCQM/BDF-2 consistency & quadratic exactness (`C14`), axial 5-zone layer split (`C25`) | Rocq kernel, `rocq-stdlib` classical-reals axioms (`ClassicalDedekindReals`, `Classical_Prop`, `FunctionalExtensionality`), kernel primitives (`PrimFloat`/`PrimInt63`/`PrimArray`) on `coq-interval` theorems in `L1_1`, and spec fidelity vs. Rust/CUDA |
| **Coefficient & Bridge Seam** | `scripts/export_mox_k/` (`--check`) + `doc/BRIDGE-MAP.md` (`scripts/check_bridge_map.sh`) | SHA-256 byte integrity of `MoxKCoeffs.v` (untrusted certificate generator independently verified by `L1_1`) & exact `48/48` theorem-to-artifact bijection (`16` local files, `6` harnesses) | Semi-automated `Real`-to-`f64` seam (not automated refinement from Rocq to Rust/CUDA) |
| **Layer 2 (`atome-nuclear-kernel`, `atome-data`)** | `Creusot 0.16` (**`115`** proofs) + **`28`** `Kani` harnesses + `#![forbid(unsafe_code)]` on `atome-nuclear-kernel` | Nuclear closures, `ZAI`, Bateman, CRAM/PCQM/nodal/TH invariants, data bracket lookups | `rustc`/LLVM, `creusot-std`, Why3, Alt-Ergo/Z3/CVC5, CBMC bounds |
| **Layer 2 (`layer2_rust/host_audit/`)** | `Creusot 0.16` (**`24`** proofs, `verif/` + `why3find.proofs/`) + **`3`** `Kani` harnesses + **`5/5`** tests + `unsafe_code = "forbid"` + `#![deny(clippy::indexing_slicing)]` | Mode-safe `WithinGroupStorage`, budget-preserving `CmfdController` (`drive_to_termination`), overflow-checked `BatchedLaneLayout`, lifetime-bound `SharedXsLease` | `rustc`/LLVM, `creusot-std`, Why3, Alt-Ergo/Z3/CVC5, CBMC bounds |
| **Layer 3 (`opgraph/`)** | C++20 `-ffp-contract=off -Wall -Wextra -Werror` symbolic `ExprDag` (`15` ops) + branch-trace parity on **live** `crates/atome-cuda/kernels/*.cu` | Structural DAG equality + concrete branch-trace parity on `cmfd_resident.cu`, `cram16_batched.cu`, & `subchannel_th.cu` (`40` CTA perms, `8/8` negative mutations caught) | NVRTC, PTXAS, CUDA driver, GPU silicon, inline PTX (`mma.sync`), concrete-input branch paths only |
| **Isolated `unsafe` FFI** | Restricted strictly to `atome-io` (`libhdf5`) & `atome-cuda` (`cudarc`); `SAFETY:` banners + Linux ASAN CI (`asan-io`) | Memory-safe FFI wrappers with leak detection on Linux | `libhdf5`, CUDA runtime/driver |

---

## 2. Explicit Non-Goals

1. **No static GPU data-race-freedom proof:** Static DRF verification of CUDA shared-memory kernels is not mechanized here; Layer 3 checks host-emulated expression graphs and CTA arrival permutation invariance only.
2. **No monolithic PDE/ODE convergence proof:** Mesh refinement convergence, global nonlinear coupling stability, and full-core transport accuracy are outside proof scope.
3. **No verified GPU compiler or hardware proof:** NVRTC, PTXAS, CUDA drivers, and GPU silicon remain inside the TCB.
4. **No regulatory certification claim:** Formal verification strengthens mathematical and software assurance but does not replace regulatory qualification standards (e.g., ASME NQA-1 / ISO 19443).

---

## 3. Mandatory Mathematical & Runtime Caveats

Any report, specification, or paper excerpt citing `atome-nuclear` proofs must preserve these qualifiers:

- **Chebyshev `k(T)` scope (`L1_1_ChebyshevClosures.v`):** `chebyshev_mox_k_end_to_end_within_1e8K` and `chebyshev_mox_k_end_to_end_with_u_err_within_1e8K` hold unconditionally via `error_N_FLT` (zero `op_ok` hypotheses) on **nominal fresh MOX (`x=0.02, p=0.05, bu=0`)** using a **first-order `delta_T` sensitivity proxy**.
- **Machine-width `ZAI` overflow boundary (`L1_2_ZaiCodec.v`):** Proved over mathematical binary `Z`; `u32` non-overflow (`1_183_009 <= u32::MAX`) and runtime checked wrappers are discharged separately in Layer 2 (`crates/atome-nuclear-kernel/src/zai.rs`, `C1`).
- **Bateman rounding vs. clamping (`L1_3_Bateman.v`):** Proves clamping itself introduces zero `binary64` rounding error and preserves exact conservation `sum(clamp) - sum(loss) = sum(x)` over exact `R`; accumulated floating-point summation rounding in `sum(x)` is separate.
- **CRAM/PCQM/Stall/Damping/Axial scope (`L1_4`–`L1_8`):** Layer 1 proofs hold over exact `R` / `nat` (`damping_omega_b64_exact` additionally proves Flocq `binary64` exactness). Overflow-checked `usize`/`f64` guards, NaN rejection, and underflow checks are discharged in Layer 2 (`atome-nuclear-kernel` + Kani) and property tests (`nuclear_kernel_properties.rs`).
- **NVRTC strict flags (`opgraph/NVRTC_FLAGS.md`):** `cmfd_resident.cu` compiles with `--fmad=false`; `cram16_batched.cu` and `subchannel_th.cu` use `--fmad=true` as baseline pending live-GPU timing/parity sign-off for `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`.
- **Concrete-input branching (`opgraph/`):** Both `opgraph::Real64` and Rust `Real64` evaluate comparisons on concrete `.val` fields, so equivalence certifies exercised branch paths rather than universal quantification over all inputs.
- **Companion physics-agnostic proofs:** Ozaki, TT-SVD/dyadic quantization, Barlow `PAV`, Wilks screening, `binary32` preconditioning, reduction invariance, prefix/perm, and `simd_lane/` reside in sibling `atome-core`.

---

## 4. Per-Module Hypothesis-Preservation Matrix

| Layer 1 Module | Key Formal Preconditions | Where Discharged at Runtime / Layer 2 | Residual Unverified Gap |
| :--- | :--- | :--- | :--- |
| `MoxKCoeffs.v` | Exact `64 × 10` dyadic table from `scripts/export_mox_k/` | SHA-256 check (`make export-mox-k-check`) + `L1_1` | None (untrusted generator; independently verified) |
| `L1_1_ChebyshevClosures.v` | Fresh MOX `(x=0.02, p=0.05, bu=0)`, `T in [298.15, 3100] K`, `|u_f - u_map| <= 16*u64` | `atome-nuclear-kernel::closures` + `atome-th::pin` + `opgraph` (`subchannel_th.cu`) | First-order `delta_T` proxy; irradiated MOX is tested symbolically in `opgraph`, not bounded in `L1_1` |
| `L1_2_ZaiCodec.v` | Valid physical `(Z <= 118, A <= 300, M <= 9)` over `Z` | `zai_encode_checked` / `zai_decode_checked` + Kani + SplitMix64 property tests | None for checked APIs |
| `L1_3_Bateman.v` | Finite nuclide densities over `R` / `binary64` | `clamp_nuclide_densities_f64` + property tests | Floating-point summation rounding in `sum(x)` |
| `L1_4_CramCtrl.v` | `order in {14, 16}`, `m_sub >= 1`, `dt > 0` | `cram_half_order`, `cram_total_solves`, `cram_substep_f64` | Overflow/underflow guarded in Rust `f64` wrapper |
| `L1_5_Damping.v` | `level in 0..=3` | `damping_level_next` + `damping_omega` + property tests | None (exhaustive over `0..=3`) |
| `L1_6_Stall.v` | `best <= cycle`, finite non-negative `max_diff`/`floor`, `tol > 0` | `progress_best_cycle`, `no_progress`, `picard_stop_below` + Kani `check_picard_stop` | None for guarded inputs |
| `L1_7_PcqmCtrl.v` | `dt_shape, dt_min > 0`, `dt_min <= dt_max`, `0 < r <= 2` | `pcqm_accept_next_dt_f64`, `pcqm_reject_halve_f64`, `bdf2_coeffs_f64` + property tests | Machine `f64` rounding near `r = 2.0 + 1e-12` tolerance |
| `L1_8_Axial.v` | `5 <= n <= 1_000_000` over `nat` | `axial_zone_layers` + property tests | None (constructive over `nat`, range-checked in Rust) |

---

## 5. Layer 1 → Layer 2 → Layer 3 Semantic Seam Contracts

| Seam Boundary | What Crosses the Seam | Mechanized Enforcement | What Remains Outside |
| :--- | :--- | :--- | :--- |
| **Generator → Rocq (`MoxKCoeffs.v`)** | `640` IEEE-754 dyadic `(m, e)` pairs | `make export-mox-k-check` (SHA-256) + `L1_1` interval proofs | None (untrusted generator) |
| **Rocq `R`/`Z`/`nat` ↔ Creusot `Real`/`Int`** | Controller invariants, bounds, algebraic identities | `doc/BRIDGE-MAP.md` + `scripts/check_bridge_map.sh` (`48/48` bijection) | Automated extraction / refinement proof from Rocq to Rust |
| **Creusot `Real` ↔ IEEE-754 `f64`** | Runtime checked wrappers, NaN/Inf/underflow guards | `Kani 0.68.0` (`28 + 3` harnesses) + `nuclear_kernel_properties.rs` (`2,000` trials/property) | Universal IEEE-754 equivalence for unmodeled transcendentals |
| **Rust Mirrors ↔ Live `.cu` (`opgraph/`)** | `15`-opcode expression DAGs & concrete branch traces | `make opgraph` (`-ffp-contract=off -Werror`, `40` CTA perms, `8/8` mutations) | Unexercised branch paths; full multi-thread CTA races |
| **Host `opgraph` ↔ GPU Hardware** | Compiled PTX kernels & launch configurations | `KernelSig` / `CheckedLaunch` (`111/111`), GPU `make cuda-sanitize` | NVRTC, PTXAS, CUDA runtime/driver, GPU silicon |

---

## 6. Threat Model: Concrete Failure Modes & Mitigations

| Failure Mode | Impact | Detecting Gate / Control | Residual Risk |
| :--- | :--- | :--- | :--- |
| **Silent `Admitted` / custom `Axiom` in Rocq** | Invalidates Layer 1 soundness | `make check-axioms-strict` + `make check-assumptions` (`rocq-replay` CI) | None (fail-closed) |
| **Stale `MoxKCoeffs.v` transcription drift** | Proof bounds wrong coefficients | `make export-mox-k-check` (`opgraph-and-export` CI) | None (SHA-256 fail-closed) |
| **CUDA `.cu` vs. Rust mirror drift** | Verified model diverges from GPU kernel | `make opgraph` compiles **live** `crates/atome-cuda/kernels/*.cu` (`8/8` mutations) | Concrete-input branch coverage only |
| **CTA arrival-order nondeterminism** | Non-reproducible floating-point reductions | `opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3` (`40` perms) | Unchecked kernels outside `opgraph` |
| **NVRTC FMA contraction drift** | Device rounding differs from host `f64` model | [`opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md) (`--fmad=false`) | Pending GPU sign-off on `cram16`/`subchannel_th` |
| **`libhdf5` FFI UB or memory leak** | Crash or memory corruption on untrusted HDF5 | `SAFETY:` banners + Linux ASAN CI (`asan-io`) + `fuzz/` | Upstream `libhdf5` C library bugs |
| **Unchecked CUDA launch / OOB indexing** | Illegal GPU memory access | `111/111` `CheckedLaunch` + `79` `KernelSig` + `cuda-sanitize` on GPU hosts | Hardware/driver defects |
