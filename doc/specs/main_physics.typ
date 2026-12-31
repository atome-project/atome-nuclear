#import "common/template.typ": *
#import "common/notation.typ": *

#show: spec-doc.with(
  title: [Continuous Physical & Mathematical Model Specification],
  subtitle: [Deterministic Reactor Physics (#SP3 / #P1 & 3D $S_N$ $P_L$), Continuous-Energy Monte Carlo & Fusion, Standalone Native Nuclear Data & Cosmology / Relativistic Astrophysics],
  doc-id: "ATOME-SPEC-01",
  short-title: "Continuous Physical Model",
  version: "v3.0",
  metadata-line: [ATOME-SPEC-01 (v3.0) · Atome v0.2.0 · 6-Repo Suite (`atome-core`, `atome-mc`, `atome-ndgen`, `atome-nuclear`, `atome-astro`, `atome-results`)],
  authors: ("Ugo Gosso",),
  abstract: [
    This specification defines the complete continuous physical and mathematical formulation for the `v0.2.0` *Atome* simulation ecosystem across its six repositories. Chapters 1--7 establish the deterministic nuclear reactor core model—anchored on the French *Superphénix 1* ($3000 thin "MW"_"th"$ pool-type Sodium-cooled Fast Reactor) alongside modular abstractions covering PWR, HTGR, and MSR families—spanning time-dependent multi-group #SP3 / #P1 and 3D discrete ordinates ($S_N$ $P_L$) transport, Marshak boundary conditions, coupled 22-nuclide `1968G` $arrow.r$ `33G` `JEFF-3.3` condensation via the standalone native OxCaml compiler `atome-ndgen 0.2.0` (with `NJOY2016` cross-validation), Schema `2.0.0` covariances, general Bateman depletion, multi-channel and subchannel liquid-sodium thermal-hydraulics, multiphysics reactivity feedbacks, and the completed 9-state `3.02B`-history `OpenMC 0.15.3` validation campaign. Chapter 8 specifies the continuous-energy linear Boltzmann transport model, unbiased Woodcock delta-tracking, ENDF-6 reaction kinematics, and `14.1 MeV` D--T fusion tritium breeding and KERMA heating (`atome-mc` and `atome-continuous-mc`). Chapter 9 adds the cosmology and relativistic astrophysics formulation (`atome-astro`): Schwarzschild and outgoing Kerr--Schild null-geodesic radiative transfer, 4-Stokes polarized synchrotron emission (EHT Gold), cosmological thin and cluster strong gravitational lensing, 3D cosmic-web IGM filaments, the deterministic Hubble/JWST extragalactic deep-field sky, multi-population galaxy dynamics with Wendland $C^2$ SPH and 3D dust radiative transfer, and Track E compact objects, stellar photospheres, supernovae, and tidal disruption events.
  ],
  nomenclature: nomenclature-tables(),
)

#include "sections_physics/01_architecture.typ"
#include "sections_physics/02_neutronics.typ"
#include "sections_physics/03_nuclear_data.typ"
#include "sections_physics/04_depletion.typ"
#include "sections_physics/05_thermal_hydraulics.typ"
#include "sections_physics/06_feedbacks.typ"
#include "sections_physics/07_validation.typ"
#include "sections_physics/08_continuous_mc_fusion.typ"
#include "sections_physics/09_cosmology_astrophysics.typ"

#pagebreak(weak: true)
#heading(level: 1, numbering: none, outlined: true)[References]
#block[
  #set text(size: 9pt)
  #set par(justify: false)
  #bibliography("references.yml", title: none, style: "plos")
]
