#import "../common/template.typ": *
#import "../common/notation.typ": *

= Continuous-Energy Monte Carlo & D--T Fusion Transport <sec:phys-cmc>

Chapters 2--7 formulate deterministic multi-group neutronics (#SP3, #P1, Trigonal-$Z$ NEM, and 3D `DGFEM-P1` $S_N$ $P_L$). This chapter specifies the continuous-energy Monte Carlo transport model implemented in `atome-nuclear/crates/atome-continuous-mc` atop the physics-agnostic, formally verified `atome-mc` substrate (`atome-mc-kernel`, `atome-mc-adapter`, `atome-mc-cuda`). The same stochastic kernel substrate powers relativistic radiative transfer in `atome-astro` (Chapter 9).

== Continuous-Energy Linear Boltzmann Equation <sec:phys-cmc-boltzmann>

For a neutron phase-space coordinate $(rvec, uvec, E)$ in a bounded domain $Omega subset RR^3$ with vacuum or reflective boundaries, the time-independent $k$-eigenvalue continuous-energy linear Boltzmann equation reads:
$
  uvec dot.op grad psi(rvec, uvec, E) + Sigma_t(rvec, E) psi(rvec, uvec, E)
  &= integral_0^infinity dd(E') integral_(4 pi) dd(uvec') thin Sigma_s(rvec; uvec', E' -> uvec, E) psi(rvec, uvec', E') \
  &quad + 1 / (4 pi keff) integral_0^infinity dd(E') thin chi(rvec; E' -> E) nu(rvec, E') Sigma_f(rvec, E') phi(rvec, E'),
$ <eq:cmc-boltzmann>
where $phi(rvec, E) = integral_(4 pi) psi(rvec, uvec, E) thin dd(uvec)$ is the continuous-energy scalar flux, $Sigma_t(rvec, E) = sum_k N_k(rvec) sigma_(t,k)(E, T(rvec))$ is the pointwise macroscopic total cross-section evaluated on a unionized energy grid, and $Sigma_s$ retains full continuous secondary energy--angle laws (`MF=4/5/6`). For fixed-source fusion shielding and blanket problems, the fission operator is replaced by an external source $Q_"ext"(rvec, uvec, E)$ (e.g., isotropic $14.1 thin "MeV"$ D--T neutrons).

== Unbiased Woodcock Delta-Tracking <sec:phys-cmc-woodcock>

To avoid expensive ray--surface intersection tests in optically complex multi-region geometries—both heterogeneous reactor lattices and turbulent accretion disks (Chapter 9)—`atome-mc-kernel::woodcock` implements Woodcock delta-tracking @woodcock1965 @leppanen2015_serpent. Given any valid spatial majorant satisfying
$ Sigma_"maj"(E) >= sup_(rvec in Omega) Sigma_t(rvec, E), $ <eq:cmc-majorant>
free-flight path lengths are sampled from the homogeneous exponential $ell = -ln(xi) \/ Sigma_"maj"(E)$ ($xi in (0, 1]$). At candidate site $rvec' = rvec + ell uvec$, a second uniform draw $eta in [0, 1)$ partitions the interaction into:
- *Real collision* if $eta < Sigma_t(rvec', E) \/ Sigma_"maj"(E)$: sample nuclide and reaction channel from local microscopic cross-sections;
- *Virtual (null) collision* otherwise: leave energy $E$ and flight direction $uvec$ unchanged and resume streaming from $rvec'$.

Because the expected collision rate per unit length equals $Sigma_"maj"(E) dot.op [Sigma_t(rvec', E) \/ Sigma_"maj"(E)] = Sigma_t(rvec', E)$ identically, delta-tracking is mathematically unbiased whenever @eq:cmc-majorant holds strictly. This positivity and dominance invariant is proved in `atome-mc` Layer 1 Rocq and enforced in runtime Rust (`DeltaTracker`, `Majorant`).

== ENDF-6 Continuous-Energy Kinematics & Power Iteration <sec:phys-cmc-kinematics>

`atome-continuous-mc` consumes either native `atome-ndgen 0.2.0` Schema `3.0.0-ce` HDF5 archives or independent ASCII Type-1 ACE tapes, supporting:
1. *Resolved & Unresolved Resonances:* Pointwise unionized `MF=3` cross-section tables (built from `MF=2` resonance reconstruction) paired with `PURR` unresolved-resonance probability tables (`LSSF=1` background-scaled treatment).
2. *Angular & Secondary Energy Laws:* `MF=4` isotropic and Legendre/tabular center-of-mass elastic scattering, `MF=5` evaporation/Watt fission emission spectra, and `MF=6` coupled energy--angle distributions (including $(n,2n)$ multiplicity).
3. *Criticality Source Bank:* Generational $k$-eigenvalue power iteration with deterministic counter-based `SplitMix64` RNG streams (`StreamAllocator`) and exact census resampling (`resample_fission_bank`), yielding estimator independence across CPU threads and GPU event queues.

== D--T Fusion Tritium Breeding & KERMA Heating <sec:phys-cmc-fusion>

For $14.1 thin "MeV"$ D--T fusion breeding blankets (`Tier 3`), the transport engine scores two continuous-energy track-length tallies:
- *Tritium Breeding Ratio (`TritiumBreedingTally`):* accumulates reactions per source D--T neutron across `MT=105` ($attach("Li", tl: 6)(n, t) alpha$) and `MT=91` / inelastic threshold ($attach("Li", tl: 7)(n, n' alpha) t$):
  $ upright("TBR") = upright("TBR")_6 + upright("TBR")_7 = 1 / N_"src" sum_(h=1)^(N_"src") integral_Gamma [ N_(6)(rvec) sigma_("MT105")(E) + N_(7)(rvec) sigma_("MT91")(E) ] thin dd(s). $ <eq:cmc-tbr>
- *Nuclear Heating (`NuclearHeatingTally`):* integrates `MT=301` local KERMA cross-sections converted from eV to Joules using the exact 2019 SI elementary charge ($1 thin "eV" = 1.602176634 times 10^(-19) thin "J"$):
  $ P_"heat" = S_"DT" dot.op (1.602176634 times 10^(-19)) thin chevron.l sum_k N_k(rvec) kappa_k(E) sigma_(k)(E) chevron.r. $ <eq:cmc-kerma>

== Tier 1--3 Continuous-Energy Reference Decks <sec:phys-cmc-decks>

@tab:cmc-decks catalogs the typed benchmark decks in `atome-continuous-mc::decks` and archived in `atome-results/studies/nuclear/mc/`.

#figure(
  table(
    columns: (0.65fr, 1.35fr, 1.5fr, 1.3fr),
    [*Tier*], [*Deck / Suite*], [*Physical Configuration*], [*Key Verification Metric*],
    [Tier 1], [`icbep-jezebel`, `godiva`, `flattop`], [ICSBEP bare/reflected fast-critical spheres (`PU-MET-FAST-001`, `HEU-MET-FAST-001`, `PU-MET-FAST-006`)], [`atome-ndgen` L2b CE+URR: `+0.5 +/- 52.6`, `+71.0 +/- 58.5 pcm`],
    [Tier 2], [`spx-*` (9 states)], [Full 919-SA Superphénix (`7 hom`: `cmp`, `c1d`, `nominal`, `void`, `ari`, `dop600`, `dop2500`; `2 het`: `cmp_het`, `cmp_het_ari`)], [`OpenMC 0.15.3` VPS (`3.02B` hist., `SE = 2.52`--`6.27 pcm`)],
    [Tier 3], [`fusion-dt-lipb`, `ceramic`], [`14.1 MeV` D--T fusion breeding blankets (`LiPb` liquid metal and ceramic breeder)], [`TBR = 1.1200` (`225.27 MW`), `TBR = 1.1480` (`243.53 MW`)],
  ),
  caption: [Continuous-energy Monte Carlo Tier 1--3 reference decks (`atome-continuous-mc::decks` and `atome-results/studies/nuclear/mc/`).],
) <tab:cmc-decks>

#validity-box([Toy-XS Fallback Boundary on GPU Deck Certification])[
  On Google Colab GPU hosts without external `Schema 3.0.0-ce` `JEFF-3.3` ACE/HDF5 files staged on disk, `mc_gpu_cert.sh` Stage 4 exercises all `14` Tier 1--3 decks using the deterministic built-in analytic cross-section fallback (`PASS_TOY_FALLBACK` in `benchmarks/results_gpu/l4/mc/cert_summary.csv`). Physics-grade criticality parity against `OpenMC 0.15.3` requires supplying full `Schema 3.0.0-ce` nuclide libraries via `--bundle`, as verified in `atome-ndgen`'s Level 2b test suite (@sec:phys-endf-scope).
]
