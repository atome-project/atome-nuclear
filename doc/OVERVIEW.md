# Overview — `atome-nuclear`

**`atome-nuclear`** is the 3-tier nuclear reactor physics engine of [`atome-project`](https://github.com/atome-project), built atop the physics-agnostic foundation in [`atome-core`](https://github.com/atome-project/atome-core).

---

## Directory Structure

```text
.
├── .github/workflows/                    # CI (ci.yml) and weekly verification (weekly.yml)
├── CHANGELOG.md                          # Release history and version map (0.1.0 to 1.0.0)
├── Cargo.toml / Cargo.lock               # Workspace manifest (14 crates, resolver = "3", MSRV 1.89)
├── LICENSE                               # MIT License (source code)
├── Makefile                              # build, test, clippy, doc-check, fmt-check, rocq, creusot, kani, layer2, opgraph, faial-drf, check-all
├── README.md                             # Landing page and quick start
├── SECURITY.md                           # Private disclosure and FFI safety posture
├── deny.toml                             # cargo-deny v2 license, advisory, ban, and source policy
├── crates/
│   ├── atome-nuclear-kernel/             # Tier 1: verified nuclear closures, Marshak, CRAM, PCQM, nodal, EOS, MOC, multicycle, self-shielding (140 Creusot, 37 Kani)
│   ├── atome-data/                       # Tier 1: NuclearDataBundle schema (2.0/2.1/3.0), core maps, core_regions (2 Kani)
│   ├── atome-io/                         # Tier 1: HDF5/JSON readers & writers (isolated libhdf5 FFI, ASAN-tested)
│   ├── atome-neutronics/                 # Tier 1: SP3/P1 FVM, Trigonal-Z NEM, DGFEM-P1 SN, 2D/1D MOC, odCMFD, ADF/boron, adjoints, GPT/GLLS
│   ├── atome-depletion/                  # Tier 1: CRAM-14/16 Bateman depletion, cached sparse LU, 180-nuclide multi-cycle burnup
│   ├── atome-th/                         # Tier 1: pin TDMA, CoolantEos (Na/H2O/He/Salt/Pb), subchannels, two-phase boiling, plant loop, 3D core mechanics
│   ├── atome-cuda/                       # Tier 1: header-free C++20 CUDA backend (cudarc optional; 6 .cu files, 20 emu tests, 112 CheckedLaunch, 80 KernelSig)
│   ├── atome-sfr/                        # Tier 2: SFR family specs, multi-segment stacks, sodium safety margins, rod worth / S-curve
│   ├── atome-pwr/                        # Tier 2: PWR family XYZ specs, GET ADF/upscatter, IAPWS-IF97 / W-3 DNBR margins, critical boron search
│   ├── atome-htgr/                       # Tier 2: HTGR prismatic/block specs, TRISO fuel, HeliumEos margins, Doppler reactivity coefficient
│   ├── atome-msr/                        # Tier 2: MSR XYZ/RZ specs, FLiBe/NaF-ZrF4 SaltEos margins, circulating-fuel precursor drift
│   ├── atome-continuous-mc/              # Tier 2: continuous-energy Monte Carlo solver with Schema 3.0.0-ce S(a,b) support (11 Kani)
│   ├── atome-sdk/                        # Tier 3: public facade (feature-gated `sfr`, `pwr`, `htgr`, `msr`, `all-families`, `cuda`), BEPU & GPT/GLLS sensitivity
│   └── atome-cli/                        # Tier 3: reactor-agnostic inspection CLI (`info`, `inspect-bundle`, `inspect-core-map`, `check-gpu`)
├── doc/
│   ├── ARCHITECTURE-GUIDE.md             # Vertical Mermaid diagrams of Layers 1–3 and CI gates
│   ├── BRIDGE-MAP.md                     # CI-checked 73/73 theorem-to-artifact bijection
│   ├── LICENSE                           # CC-BY 4.0 License (documentation)
│   ├── M20-MULTI-REACTOR-SPEC.md         # 0.2.0 proof closure + M20 PWR/HTGR/MSR specification
│   ├── OVERVIEW.md                       # This document
│   ├── PROBLEM.md                        # Bounded verification scope (Layers 1–3)
│   ├── PROOF-LAYERS.md                   # Layer 1–3 obligations & module summary
│   ├── ROADMAP-VALIDATION-THRESHOLDS.md  # Concrete numeric pass/fail gates
│   ├── ROADMAP.md                        # Milestone history and upcoming validation gates
│   ├── TCB-BOUNDARIES.md                 # Trust matrix, non-goals, caveats, threat model
│   ├── TESTING-AND-PROMOTION.md          # Six verification gates
│   ├── TODO.md                           # Actionable dev/0.2.0 -> M35 checklist
│   └── specs/                            # ATOME-SPEC-01 (physics) & ATOME-SPEC-02 (numerics) Typst sources
├── layer2_rust/                          # Isolated host_audit Creusot/Kani workspace (24 proofs, 3 Kani, 5 tests)
├── opgraph/                              # Layer 3 symbolic ExprDag harness on all 6/6 live crates/atome-cuda/kernels/*.cu
├── rocq/                                 # Out-of-tree Dune Rocq 9.3.1 AtomeNuclear (14 files, 73 headline / 106 Qed.)
├── scripts/                              # Style, axiom, assumption, switch, bridge, Faial DRF, export_mox_k, CI & GPU runners
├── verif/                                # Replayed Creusot 0.16.0/Why3 .coma files (140 files)
└── why3find.proofs/                      # Replayed Creusot 0.16.0/Why3 proof artifacts (140 *.json files)
```

---

## How It Connects

```text
atome-core (kernel, mesh, uq, viz) ──┐
                                     ├──▶ atome-nuclear (nuclear-kernel, solvers, sfr/pwr/htgr/msr, sdk, cli) ──▶ atome-results (Plant studies)
atome-ndgen (HDF5 bundle) ───────────┘              │
                                                    └──▶ atome-proof-layering (standalone layered-proof demonstrator)

(atome-mc is an independent CE Monte Carlo engine sharing zero solver coupling with atome-nuclear.)
```
