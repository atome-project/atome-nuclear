# Bounded Verification Scope — `atome-nuclear`

**`atome-nuclear`** applies a three-layer formal verification stack (Layer 1 Rocq/Flocq/Interval + Layer 2 Creusot/Kani + Layer 3 live CUDA `ExprDag` equivalence) to its nuclear-specific closures, depletion codecs, host controllers, and production GPU kernels. Physics-agnostic numerical proofs (`Ozaki`, `TT-SVD`, `PAV`, `Wilks`, `binary32` preconditioning, reductions, prefix/perm, and `simd_lane/`) live in sibling [`atome-core`](https://github.com/atome-project/atome-core).

---

## 1. Why Three Layers?

1. **Real, integer & IEEE-754 analysis (Layer 1 — Rocq + Flocq + Interval):** Proves analytical closure accuracy, `binary64` rounding bounds, integer codec bijectivity, and non-negativity conservation over exact mathematical types.
2. **Systems-level safety & control (Layer 2 — Creusot + Kani):** Proves zero panics, overflow-checked indexing, finite-state termination, mode-safe storage, and borrow lifetimes directly on Rust source with `#![forbid(unsafe_code)]`.
3. **Host-to-device structural correspondence (Layer 3 — `opgraph`):** Compiles live production `.cu` kernels from `crates/atome-cuda/kernels/` against a non-reassociating symbolic C++20 `ExprDag` scalar and verifies exact DAG and branch-trace parity against Rust mirrors across arbitrary CTA arrival permutations.

---

## 2. Layer 1 Nuclear Algorithms (`rocq/theories/`, `AtomeNuclear`)

| Algorithm | Problem Statement | Core Property Proved | Module |
| :--- | :--- | :--- | :--- |
| **Carbajo (2001) fresh-MOX `k(T)` table** | Export 64 uniform temperature panels (`[298.15, 3100.0] K`) of degree-9 Chebyshev polynomials (`640` exact IEEE-754 `(m, e)` pairs) for `closures.rs`, `pin.rs`, and `subchannel_th.cu`. | Exact panel count (`64`) and degree (`10` coefficients/panel), SHA-256 locked by the untrusted certificate generator `scripts/export_mox_k/`. | `MoxKCoeffs.v` |
| **Piecewise Chebyshev `k(T)` evaluation & sensitivity** | Evaluate degree-9 Chebyshev panels via Clenshaw recurrence in `binary64`, bound analytic approximation error across all 64 panels, and map conductivity error to temperature error `delta_T`. | Exact Clenshaw↔Chebyshev↔Horner equivalence, unconditional `error_N_FLT` (`<= 5500*u64`, `<= 1e-12`), `coq-interval` 64-panel enclosure, degree-9 Lipschitz bound, and end-to-end `delta_T <= 1e-8 K` including input-coordinate rounding `\|u_f - u_map\| <= 16*u64`. | `L1_1_ChebyshevClosures.v` |
| **Canonical `ZAI` nuclide codec (`C1`)** | Pack `(Z, A, M)` IUPAC triples into `ZAI = 10000*Z + 10*A + M` (`Z <= 118`, `A <= 300`, `M <= 9`) and reserve `[9_900_000, 9_909_999]` for lumped fission products (`LFP`). | Constructive binary `Z` proofs of upper bound (`<= 1_183_009`), `valid_physical_zai` preservation, left/right roundtrip bijectivity, injectivity, and strict disjointness from `LFP` keys. | `L1_2_ZaiCodec.v` |
| **Bateman density clamping (`C9`)** | Clamp residual negative post-CRAM nuclide densities to zero while tracking removed negative mass. | Entrywise non-negativity, non-negative loss, exact scalar and vector conservation (`sum(clamp) - sum(loss) = sum(x)`), idempotence, monotonicity bound, and exact Flocq `binary64` (`FLT_exp (-1074) 53`) preservation. | `L1_3_Bateman.v` |

---

## 3. Layer 2 Rust Components

| Component | Problem Statement | Core Property Proved | Location |
| :--- | :--- | :--- | :--- |
| **Nuclear kernel & data contracts** | Transport, nodal, Marshak, Wielandt, kinetics, damping, axial, Bateman, CRAM-16, PCQM, coupling, stall, TH closures/channels/subchannels, and data bracket lookups. | `115` Creusot proof files (`verif/` + `why3find.proofs/`), `26 + 2 = 28` Kani harnesses, `#![forbid(unsafe_code)]` on `atome-nuclear-kernel`. | `crates/atome-nuclear-kernel/`, `crates/atome-data/` |
| **Iterative host controller & storage typestates** | Manage a CMFD fixed-point loop switching between full and compact storage, enforcing step/renewal budgets, flat `(lane, group)` offsets, and shared XS buffer leases. | Mode-safe `WithinGroupStorage`, budget-preserving `CmfdController` with verified `drive_to_termination`, overflow-checked `BatchedLaneLayout`, lifetime-bound `SharedXsLease` (`24` Creusot proofs, `3` Kani harnesses, `5/5` tests). | `layer2_rust/host_audit/` |

---

## 4. Layer 3 Live CUDA Kernels (`opgraph/`)

| Kernel | Problem Statement | Core Property Checked | Live Source |
| :--- | :--- | :--- | :--- |
| **CRAM-16 batched complex solver** | Batched 16-pole CRAM complex linear system via IPF Gaussian elimination with partial pivoting, zero-skip guards, Smith complex division, and negative clamping. | Canonical `ExprDag` equality + concrete branch-trace parity vs. Rust mirror, incl. `cram16_branches` fixture covering `<T/<F/=T/=F/>T/>F/GT/GF`. | `crates/atome-cuda/kernels/cram16_batched.cu` |
| **CMFD resident scaling, fission & `dot3`** | Cell-wise scaling/fission updates and two-pass 3-vector dot product (`coarse_dot3_last_block`) with deterministic ascending pass-2 summation. | Exact DAG equality across `24/24` outputs, invariance across `40` permuted CTA arrival schedules (`24` `S_4` + `16` `grid=6`), and `7/7` negative mutations caught. | `crates/atome-cuda/kernels/cmfd_resident.cu` |

---

## 5. Out of Scope

- Full-core 3D transport mesh convergence, global nonlinear multiphysics coupling stability, static GPU DRF verification, NVRTC/PTXAS/CUDA driver/hardware proofs, and nuclear regulatory certification.
