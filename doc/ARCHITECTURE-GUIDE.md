# Architecture Guide — Proof Layering (`atome-nuclear`)

This guide gives a visual walkthrough of how **`atome-nuclear`** connects its three verification layers (`rocq/`, `crates/atome-nuclear-kernel/` + `layer2_rust/host_audit/`, and live `opgraph/`), how audit scripts and CI enforce invariants, and where the residual Trusted Computing Base (TCB) sits.

For problem statements, see [`PROBLEM.md`](PROBLEM.md). For theorem lists and caveats, see [`PROOF-LAYERS.md`](PROOF-LAYERS.md), [`BRIDGE-MAP.md`](BRIDGE-MAP.md), [`TCB-BOUNDARIES.md`](TCB-BOUNDARIES.md), and [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md).

---

## 1. Repository Verification Stack

<div align="center">

```mermaid
flowchart TD
    CORE["Upstream: atome-core (AtomeCore Rocq, Creusot, Kani)"]
    L1["Layer 1: rocq/theories/ (Rocq 9.3.1, Flocq 4.2.2, Interval 4.11.5)"]
    L1M["14 modules, 106 Qed., 0 Admitted, 73/73 headline theorems audited"]
    L2A["Layer 2a: crates/atome-nuclear-kernel/ (#![forbid(unsafe_code)])"]
    L2AM["140 Creusot proofs + 37 Kani (+ 2 data + 11 continuous-mc)"]
    L2B["Layer 2b: layer2_rust/host_audit/ (unsafe_code = forbid)"]
    L2BM["24 Creusot proofs, 3 Kani harnesses, 5/5 tests"]
    L3["Layer 3: opgraph/ (C++20 -ffp-contract=off -Werror)"]
    L3M["All 6/6 live crates/atome-cuda/kernels/*.cu, 16 ops, 40+24 perms, 14/14 mutations"]
    FA["Static DRF: scripts/check_faial_drf.sh (6/6 .cu files, 80 annotation blocks)"]
    BR["Seam check: scripts/check_bridge_map.sh (73/73 bijection)"]
    TCB["Residual TCB: Rocq kernel, stdlib axioms, rustc/LLVM, Why3/SMT, CBMC, NVRTC"]

    CORE --> L2A
    L1 --> L1M
    L1M --> BR
    BR --> L2A
    BR --> L2B
    BR --> L3
    L2A --> L2AM
    L2B --> L2BM
    L3 --> L3M
    L3 --> FA
    L2AM --> TCB
    L2BM --> TCB
    L3M --> TCB
    FA --> TCB
```

</div>

---

## 2. Layer 1 — Rocq Proof Pipeline & `export_mox_k`

<div align="center">

```mermaid
flowchart TD
    IN["Analytic Carbajo (2001) fresh-MOX correlation"]
    EXP["scripts/export_mox_k (untrusted certificate generator, --check)"]
    COEFFS["rocq/theories/MoxKCoeffs.v (640 exact dyadic pairs, SHA-256)"]
    TH["rocq/theories/L1_1a..L1_12.v (14 modules, canonical 80-col banners)"]
    SW["scripts/check_rocq_switch.sh (10/10 opam lock)"]
    BUILD["make rocq (dune build under rocq/_build/)"]
    STY["scripts/check_rocq_style.sh (SPDX, 80-col, unique sections)"]
    AX["scripts/check_rocq_axioms.sh --strict (106 Qed., 0 Admitted)"]
    AS["scripts/check_rocq_assumptions.sh (73/73, 300s timeout)"]

    IN --> EXP
    EXP --> COEFFS
    COEFFS --> TH
    SW --> BUILD
    TH --> STY
    TH --> BUILD
    BUILD --> AX
    BUILD --> AS
```

</div>

---

## 3. Layer 2 — `CmfdController` State Machine (`layer2_rust/host_audit/`)

`CmfdController::step` proves budget preservation and strict progress, and `drive_to_termination` proves termination via a decreasing `#[variant]`:

<div align="center">

```mermaid
stateDiagram-v2
    [*] --> Ready: init(max_steps, max_renewals)
    Ready --> Running: step(event)
    Running --> Running: residual > tol and steps < max_steps
    Running --> Converged: residual <= tol
    Running --> FallbackRequired: stalled or max_steps hit
    FallbackRequired --> FallbackExecuted: run_wielandt_with_storage(WithinGroupStorage)
    Converged --> [*]
    FallbackExecuted --> [*]
```

</div>

---

## 4. Layer 3 — Live CUDA `ExprDag` & Branch-Trace Equivalence (`opgraph/`)

Unlike a copied-kernel sandbox, `opgraph/` compiles **all `6/6` live** production files directly from `crates/atome-cuda/kernels/` — eliminating kernel drift:

<div align="center">

```mermaid
sequenceDiagram
    participant T as tests/opgraph_equiv.rs
    participant C as cpp/opgraph_harness.cpp (-Werror)
    participant CU as ../crates/atome-cuda/kernels/*.cu
    participant R as Rust mirrors

    T->>C: Compile and run harness (16 B Node/Key arena + CtaPool)
    C->>CU: #include all 6 live .cu files with opgraph::Real64 (16 ops)
    CU->>C: launch_pool_permuted (24 S_4 + 16 grid=6 + 24 S_4 sp3)
    C-->>T: Canonical S-expr + branch trace
    T->>R: Run Rust mirror on identical inputs
    R-->>T: Canonical S-expr + branch trace
    T->>T: Assert exact DAG and branch-trace equality (16 equiv tests)
    T->>C: Run 3 toy + 10 live .cu + trace-divergence mutations
    C-->>T: All 14/14 negative checks caught
```

</div>

---

## 5. CI Jobs & Required Branch-Protection Gate

<div align="center">

```mermaid
flowchart TD
    PUSH["PR / Push"]
    J1["rust-and-proofs (ubuntu + macos): scripts/ci.sh + package-check (14 crates)"]
    J2["rocq-replay (ubuntu): switch lock, dune build, 73/73 assumptions"]
    J3["creusot-replay (GHCR): 140 kernel + 24 host_audit Creusot proofs"]
    J4["faial-drf (GHCR): static DRF across all 6/6 .cu files"]
    J5["opgraph-and-export (ubuntu): export-mox-k-check, 6/6 live opgraph"]
    J6["hygiene (ubuntu): shellcheck, cargo-deny, cargo-machete"]
    J7["feature-powerset (85/85), asan-io, msrv (1.89.0)"]
    J8["kani-verify (Kani 0.68.0): 37 kernel + 2 data + 11 continuous-mc + 3 host_audit"]
    GATE["ci-gate (single required status check)"]

    PUSH --> J1
    PUSH --> J2
    PUSH --> J3
    PUSH --> J4
    PUSH --> J5
    PUSH --> J6
    PUSH --> J7
    PUSH --> J8
    J1 --> GATE
    J2 --> GATE
    J3 --> GATE
    J4 --> GATE
    J5 --> GATE
    J6 --> GATE
    J7 --> GATE
    J8 --> GATE
```

</div>
