#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Numerical Methods, Solver Architecture & Ecosystem API Specification],
  subtitle: [Polyhedral FVM / Nodal #SP3 / 3D $S_N P_3$, Event-Based Continuous-Energy MC, Cosmology & GRRT Solvers, 5-Layer Formal Verification & 6-Repo Contract],
  doc-id: "ATOME-SPEC-02",
  short-title: "Numerical Methods & Software API",
  version: "v3.0",
  metadata-line: [ATOME-SPEC-02 (v3.0) · Atome v0.2.0 · 6-Repo Suite (`atome-core`, `atome-mc`, `atome-ndgen`, `atome-nuclear`, `atome-astro`, `atome-results`)],
  authors: ("Ugo Gosso",),
  abstract: [
    This specification translates every continuous model in Document 1 (`ATOME-SPEC-01` v3.0) into exact discrete algorithms, parallel memory layouts, cross-hardware optimization principles, and formal software boundaries across the six `v0.2.0` *Atome* repositories. It covers polyhedral FVM and Trigonal-$Z$ NEM #SP3/#P1 discretizations alongside Level 3 3D `DGFEM-P1` $S_N$ $P_0$--$P_3$ transport, device-resident CUDA execution on 1:32/1:64 FP64-throttled GPUs, PCQM kinetics, CRAM-16 depletion, Anderson--Picard coupling, $N = 93$ two-sided `95/95` Wilks BEPU ensembles, and Arithmetic Tensor Geometry (`ATG`). New in `v3.0`: Section 5d specifies the physics-agnostic and continuous-energy Monte Carlo algorithms (`atome-mc` / `atome-continuous-mc`, 23-entry GPU event loop, canonical CTA-invariant reduction), cosmology and relativistic astrophysics solvers (`atome-astro`: outgoing Kerr--Schild RK4, contraction-first polarized transport, Karras 2012 Morton-LBVH, Wendland $C^2$ SPH, brick-skipped 3D dust `volrt`, singularity-free NICER quadrature), and the CPU Pass 3 PMU / GPU Pass 2 optimization mechanics. Chapter 6 updates the software architecture to the 6-repo split (`atome-ndgen 0.2.0` standalone native OxCaml compiler, unified `thiserror` / `tracing` error-logging discipline, MSRV `1.89`, single-source consolidation, and verified doctests), and Chapter 7 presents the 5-layer formal verification census (`38` Rocq modules / `277` audited theorems / `551` `Qed.`, `679` Creusot sessions, `121` Kani harnesses, `23` `.cu` files, `234/234` zero-spill L4 cubins, `15/15` CPU PMU thresholds PASS, with no Rocq proofs in `atome-ndgen`).
  ],
  nomenclature: nomenclature-tables(),
)

#include "sections_numerics/01_discretization.typ"
#include "sections_numerics/02_eigenvalue.typ"
#include "sections_numerics/03_transients.typ"
#include "sections_numerics/04_depletion_solver.typ"
#include "sections_numerics/05_th_coupling.typ"
#include "sections_numerics/05b_uq_bepu.typ"
#include "sections_numerics/05c_atg_tensor_geometry.typ"
#include "sections_numerics/05d_mc_and_astro_numerics.typ"
#include "sections_numerics/06_api_software.typ"
#include "sections_numerics/07_verification.typ"

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
