# Bounded Verification Scope — `atome-nuclear`

**`atome-nuclear`** applies a three-layer formal verification stack (Layer 1 Rocq/Flocq/Interval + Layer 2 Creusot/Kani + Layer 3 live CUDA `ExprDag` equivalence) to its nuclear-specific closures, depletion codecs, multi-coolant equations of state, MOC ray tracking, host controllers, and production GPU kernels. Physics-agnostic numerical proofs (`Ozaki`, `TT-SVD`, `PAV`, `Wilks`, `binary32` preconditioning, reductions, prefix/perm, and `simd_lane/`) live in sibling [`atome-core`](https://github.com/atome-project/atome-core).

---

## 1. Why Three Layers?

1. **Real, integer & IEEE-754 analysis (Layer 1 — Rocq + Flocq + Interval):** Proves analytical closure accuracy, `binary64` rounding bounds, integer codec bijectivity, EOS positivity/monotonicity, MOC ray/attenuation bounds, and conservation laws over exact mathematical types.
2. **Systems-level safety & control (Layer 2 — Creusot + Kani):** Proves zero panics, overflow-checked indexing, finite-state termination, mode-safe storage, and borrow lifetimes directly on Rust source with `#![forbid(unsafe_code)]`.
3. **Host-to-device structural correspondence (Layer 3 — `opgraph`):** Compiles **all `6/6` live** production `.cu` kernels from `crates/atome-cuda/kernels/` against a non-reassociating symbolic C++20 `ExprDag` scalar and verifies exact DAG and branch-trace parity against Rust mirrors across arbitrary CTA arrival permutations.

---

## 2. Layer 1 Nuclear Algorithms (`rocq/theories/`, `AtomeNuclear`, `14` Modules / `73` Headline / `106 Qed.`)

| Algorithm | Problem Statement | Core Property Proved | Module |
| :--- | :--- | :--- | :--- |
| **Carbajo (2001) fresh-MOX `k(T)` table** | Export 64 uniform temperature panels (`[298.15, 3100.0] K`) of degree-9 Chebyshev polynomials (`640` exact IEEE-754 `(m, e)` pairs) for `closures.rs`, `pin.rs`, and `subchannel_th.cu`. | Exact panel count (`64`) and degree (`10` coefficients/panel), SHA-256 locked by the untrusted certificate generator `scripts/export_mox_k/`. | `MoxKCoeffs.v` |
| **Piecewise Chebyshev `k(T)` evaluation & sensitivity** | Evaluate degree-9 Chebyshev panels via Clenshaw recurrence in `binary64`, bound analytic approximation error across all 64 panels, and map conductivity error to temperature error `delta_T`. | Exact Clenshaw↔Chebyshev↔Horner equivalence, unconditional `error_N_FLT` (`<= 5500*u64`, `<= 1e-12`), `coq-interval` 64-panel enclosure, degree-9 Lipschitz bound, and end-to-end `delta_T <= 1e-8 K` including input-coordinate rounding `\|u_f - u_map\| <= 16*u64`. | `L1_1a_ChebyshevBase.v`, `L1_1b_ChebyshevBounds.v` |
| **Canonical `ZAI` nuclide codec (`C1`)** | Pack `(Z, A, M)` IUPAC triples into `ZAI = 10000*Z + 10*A + M` (`Z <= 118`, `A <= 300`, `M <= 9`) and reserve `[9_900_000, 9_909_999]` for lumped fission products (`LFP`). | Constructive binary `Z` proofs of upper bound (`<= 1_183_009`), `valid_physical_zai` preservation, left/right roundtrip bijectivity, injectivity, and strict disjointness from `LFP` keys. | `L1_2_ZaiCodec.v` |
| **Bateman density clamping (`C9`)** | Clamp residual negative post-CRAM nuclide densities to zero while tracking removed negative mass. | Entrywise non-negativity, non-negative loss, exact scalar and vector conservation (`sum(clamp) - sum(loss) = sum(x)`), idempotence, monotonicity bound, and exact Flocq `binary64` (`FLT_exp (-1074) 53`) preservation. | `L1_3_Bateman.v` |
| **CRAM substep scheduling (`C10`)** | Decompose a depletion macro-step `dt` into `m_sub` substeps with `K in {14, 16}` partial-fraction pole pairs. | Exact pole-pair count, strictly positive solve count and substep `h = dt / m_sub`, and exact macro-step reconstruction `m_sub * h = dt`. | `L1_4_CramCtrl.v` |
| **odCMFD damping ladder (`C28`)** | Adapt prolongation relaxation `omega = 2^-level` (`level in 0..=3`) on residual spikes and restore on calm cycles. | Admissibility (`0..=3`), 3-calm restoration to `level = 0`, exact match with `max(w/2, 1/8)` / `min(2w, 1)`, and Flocq `binary64` exactness. | `L1_5_Damping.v` |
| **Stall & Picard stopping rules (`C32`)** | Track best-progress cycle latency and guard thermal-hydraulic Picard stopping against round-off floors. | Monotone best-cycle tracking, overflow-free no-progress latency equivalence, stopping soundness below tolerance, and non-negative round-off floor. | `L1_6_Stall.v` |
| **PCQM adaptive stepping & BDF-2 (`C14`)** | Adapt quasi-static shape time steps within `[dt_min, dt_max]` and construct variable-step BDF-2 coefficients. | Positive error denominator, clamped step bounds, halving decrease & Archimedean termination, BDF-2 sign/sum-zero consistency on `0 < r <= 2`, and exact differentiation of quadratics. | `L1_7_PcqmCtrl.v` |
| **5-zone SFR axial layer split (`C25`)** | Partition `n` axial layers symmetrically across 5 core/blanket/plenum zones matching `20/30/100/30/20` cm shares. | Constructive `nat` proofs of exact sum, all-zone positivity & symmetry, 1-layer proportional bounds, and exact `2:3:10:3:2` split when `n = 20*k`. | `L1_8_Axial.v` |
| **Multi-coolant EOS, `ADF` & boron search (`C50`–`C52`)** | Enforce physical bounds on `WaterEos`, `HeliumEos`, `SaltEos` (`FLiBe`/`NaF-ZrF4`), `LeadEos`, `GET` assembly discontinuity factors, and critical boron bisection. | Strict density/viscosity positivity and monotone enthalpy/density, `ADF` ratio bounds & unit identity, and boron sign-change bracket preservation & Archimedean termination. | `L1_9_WaterSaltEos.v` |
| **2D MOC ray tracking & multi-cycle burnup (`C53`–`C56`)** | Guarantee cyclic ray spacing, cancellation-free attenuation, angular-flux non-negativity, assembly shuffle bijectivity, and pure-decay nucleon conservation. | Adjusted spacing `0 < d_eff <= d_req`, attenuation `1 - exp(-tau) in [0, 1)`, non-negative flux update, slot-preserving shuffle bijection, and exact decay nucleon conservation. | `L1_10_MocBurnup.v` |

---

## 3. Layer 2 Rust Components

| Component | Problem Statement | Core Property Proved | Location |
| :--- | :--- | :--- | :--- |
| **Nuclear kernel & data contracts** | Transport, nodal, Marshak, Wielandt, kinetics, damping, axial, Bateman, CRAM-16, PCQM, coupling, stall, TH closures/channels/subchannels, multi-coolant EOS (`C50`), `ADF`/boron (`C51`–`C52`), MOC rays (`C53`–`C54`), multi-cycle burnup (`C55`–`C56`), self-shielding/SPH (`C59`–`C61`), and data bracket lookups. | `140` Creusot proof files (`verif/` + `why3find.proofs/`, `0` `#[trusted]`), `37 + 2 = 39` Kani harnesses (+ `11` in `atome-continuous-mc`), `#![forbid(unsafe_code)]` on `atome-nuclear-kernel`. | `crates/atome-nuclear-kernel/`, `crates/atome-data/`, `crates/atome-continuous-mc/` |
| **Iterative host controller & storage typestates** | Manage a CMFD fixed-point loop switching between full and compact storage, enforcing step/renewal budgets, flat `(lane, group)` offsets, and shared XS buffer leases. | Mode-safe `WithinGroupStorage`, budget-preserving `CmfdController` with verified `drive_to_termination`, overflow-checked `BatchedLaneLayout`, lifetime-bound `SharedXsLease` (`24` Creusot proofs, `3` Kani harnesses, `5/5` tests). | `layer2_rust/host_audit/` |

---

## 4. Layer 3 Live CUDA Kernels (`opgraph/`, `6/6` Live `.cu` Modules)

| Kernel Module | Problem Statement | Core Property Checked | Live Source |
| :--- | :--- | :--- | :--- |
| **CRAM-16 batched complex solver** | Batched 16-pole CRAM complex linear system via IPF Gaussian elimination with partial pivoting, zero-skip guards, Smith complex division, and negative clamping. | Canonical `ExprDag` equality + concrete branch-trace parity vs. Rust mirror, incl. `cram16_branches` fixture covering `<T/<F/=T/=F/>T/>F/GT/GF`. | `crates/atome-cuda/kernels/cram16_batched.cu` |
| **CMFD resident scaling, fission & `dot3`** | Cell-wise scaling/fission updates and two-pass 3-vector dot product (`coarse_dot3_last_block`) with deterministic ascending pass-2 summation. | Exact DAG equality across `24/24` outputs and invariance across `40` permuted CTA arrival schedules (`24` `S_4` + `16` `grid=6`). | `crates/atome-cuda/kernels/cmfd_resident.cu` |
| **Subchannel TH & pin closures** | Device MOX `k(T)` (fresh, irradiated, `> 3100 K` clamp), clad `k(T)`, and Ross-Stoute gap conductance using `exp`/`pow`/`atan`. | Exact `5/5` closure DAGs + branch-trace parity vs. Rust mirror. | `crates/atome-cuda/kernels/subchannel_th.cu` |
| **ATG INT8 Ozaki & FP64 GEMM** | Batched FP64 reference GEMM plus batched and shared-memory tiled signed `INT8 -> i64 -> FP64` Ozaki GEMM with `ldexp` rescaling. | Exact `4/4` ref + `4/4 + 4/4` Ozaki DAGs (`Op::Ldexp`) + `max_acc_out` parity; descending diagonal order verified against mutation. | `crates/atome-cuda/kernels/atg_int8_kernels.cu` |
| **SP3 BSR, compact, PCG & lane-batched kernels** | Core `AXPY`/BSR `2x2` SpMV, compact `SP3` SpMV, diagonal inverse, scatter RHS, pin reconstruction, fused 8-kernel PCG pipeline, ticketed reductions, and 2D lane-batched sweeps. | `23/23` core/extended + `114/114` PCG + `24/24` `S_4` ticketed perms + `144/144` 2D lane DAGs & disabled-lane skip parity. | `crates/atome-cuda/kernels/sp3_bsr_kernels.cu` |
| **2D MOC ray-batch sweep** | Per-ray CSR segment attenuation sweep (`1 - exp(-tau)`) with void-segment (`tau == 0`) guard. | `5/5` output DAGs + `>T`/`>F` attenuation/void branch-trace parity; `14/14` suite-wide negative checks (`3/3` toy + `10/10` live `.cu` + trace divergence) caught. | `crates/atome-cuda/kernels/moc_2d_kernels.cu` |

---

## 5. Out of Scope

- Full-core 3D transport mesh convergence, global nonlinear multiphysics coupling stability, inline PTX (`mma.sync`) / hardware-level GPU memory-model proofs (static DRF verification via `make faial-drf` is wired across all `6/6` `.cu` files pending GHCR container publish), NVRTC/PTXAS/CUDA driver/hardware proofs, and nuclear regulatory certification.
