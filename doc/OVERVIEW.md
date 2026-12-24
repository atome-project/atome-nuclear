# Overview — `atome-nuclear`

**`atome-nuclear`** is the 3-tier nuclear reactor physics engine of [`atome-project`](https://github.com/atome-project), built atop the physics-agnostic foundation in [`atome-core`](https://github.com/atome-project/atome-core).

---

## Directory Structure

```text
.
├── .github/workflows/                    # CI (ci.yml) and weekly verification (weekly.yml)
├── CHANGELOG.md                          # Release history and version map (0.1.0 to 1.0.0)
├── Cargo.toml / Cargo.lock               # Workspace manifest (10 crates, resolver = "3", MSRV 1.89)
├── LICENSE                               # MIT License (source code)
├── Makefile                              # build, test, test-no-sfr, clippy, doc-check, check-all, cuda-check, creusot, kani
├── README.md                             # Landing page and quick start
├── deny.toml                             # cargo-deny v2 license, advisory, ban, and source policy
├── crates/
│   ├── atome-nuclear-kernel/             # Tier 1: verified nuclear closures, Marshak, CRAM, PCQM, nodal (115 Creusot, 26 Kani)
│   ├── atome-data/                       # Tier 1: NuclearDataBundle schema, core maps, core_regions (2 Kani)
│   ├── atome-io/                         # Tier 1: HDF5/JSON readers & writers
│   ├── atome-neutronics/                 # Tier 1: SP3/P1 FVM, Trigonal-Z NEM, DGFEM-P1 SN, odCMFD, adjoints
│   ├── atome-depletion/                  # Tier 1: CRAM-14/16 Bateman depletion & cached sparse LU
│   ├── atome-th/                         # Tier 1: pin TDMA, channel & subchannel solvers, Picard/AA
│   ├── atome-cuda/                       # Tier 1: header-free C++20 CUDA backend (cudarc optional; 19 emu tests, 111 CheckedLaunch, 79 sigs)
│   ├── atome-sfr/                        # Tier 2: SFR family specs, multi-segment stacks, rod worth, safety margins
│   ├── atome-sdk/                        # Tier 3: public facade (feature-gated `sfr`, `cuda`)
│   └── atome-cli/                        # Tier 3: reactor-agnostic inspection CLI
├── doc/
│   ├── LICENSE                           # CC-BY 4.0 License (documentation)
│   ├── OVERVIEW.md                       # This document
│   ├── ROADMAP-VALIDATION-THRESHOLDS.md  # Concrete numeric pass/fail gates
│   ├── ROADMAP.md                        # Upcoming milestones (M11, M20–M35)
│   └── specs/                            # ATOME-SPEC-01 (physics) & ATOME-SPEC-02 (numerics) Typst sources
├── scripts/                              # Rust/CUDA style checkers, CI, and GPU benchmark runners
├── verif/                                # Replayed Creusot 0.16.0/Why3 .coma files (115 files)
└── why3find.proofs/                      # Replayed Creusot 0.16.0/Why3 proof artifacts (115 *.json files)
```

---

## How It Connects

```text
atome-core (kernel, mesh, uq, viz) ──┐
                                     ├──▶ atome-nuclear (nuclear-kernel, solvers, atome-sfr, atome-sdk) ──▶ atome-results (Plant studies)
atome-ndgen (HDF5 bundle) ───────────┘              │
                                                    └──▶ atome-proof-layering (M11 Rocq + Faial + op-graph)
```
