#import "../common/template.typ": *
#import "../common/notation.typ": *

= Cosmology & Relativistic Astrophysics <sec:phys-astro>

Beyond terrestrial fission and fusion systems, the `v0.2.0` *Atome* ecosystem reuses the exact same formally verified `atome-mc-kernel` substrate (`SplitMix64`, `StreamAllocator`, `DeltaTracker`, `Compactor`, and canonical two-pass `reduce`) for general-relativistic astrophysics and cosmology inside the pure-Rust repository `atome-astro` (`atome-astro-kernel`, `atome-astro-rt`, `atome-astro-galaxy`, `atome-astro-stars`). This chapter specifies the continuous physical models across all four domains: black-hole general-relativistic radiative transfer (GRRT), cosmological gravitational lensing and intergalactic deep-field media, multi-population galaxy dynamics with SPH and 3D dust RT, and Track E compact objects, stars, supernovae, and tidal disruption events. Throughout this chapter, geometric units $G = c = 1$ are used in relativistic metric equations; CGS/SI units are stated explicitly for synchrotron, stellar, and EOS laws.

== Relativistic Spacetimes & Null-Geodesic Radiative Transfer <sec:phys-astro-grrt>

=== Schwarzschild & Outgoing Kerr--Schild Metrics

1. *Non-rotating Schwarzschild spacetime (`atome-astro-rt::metric`):* Parameterized by event-horizon radius $r_s = 2 M$, the unstable circular photon sphere lies at $r_"ph" = 1.5 thin r_s$, the innermost stable circular orbit at $r_"ISCO" = 3.0 thin r_s$, and the asymptotic shadow radius equals exactly $3 sqrt(3) thin M$ @bardeen1973. Backward-traced spatial null geodesics satisfy:
   $ (dif^2 rvec) / (dif lambda^2) = -3 / 2 thin r_s thin (norm(rvec times hat(d))^2) / norm(rvec)^5 thin rvec, $ <eq:astro-schw-geodesic>
   admitting the exact circular photon orbit at $norm(rvec) = 1.5 thin r_s$.

2. *Rotating Kerr spacetime in outgoing Kerr--Schild coordinates (`atome-astro-rt::kerr`):* With dimensionless spin $a^* = a / M in [0, 1)$ aligned along $+y$, the inverse metric takes the exact horizon-penetrating form
   $ g^(mu nu) = eta^(mu nu) - 2 H l^mu l^nu, quad H = (M r^3) / (r^4 + a^2 y^2), quad l_mu = (-1, l_x, l_y, l_z), $ <eq:astro-kerr-ks>
   where the oblate spheroidal radius $r$ solves $r^4 - (x^2 + y^2 + z^2 - a^2) r^2 - a^2 y^2 = 0$. Unlike ingoing coordinates (regular on the future horizon $cal(H)^+$), outgoing Kerr--Schild keeps backward-traced exterior null rays regular down to the outer event horizon $r_+ = M + sqrt(M^2 - a^2)$ while conserving the null Hamiltonian $cal(H) = 1/2 g^(mu nu) k_mu k_nu = 0$ and axial angular momentum $L_y$. The prograde accretion-disk inner edge anchors at the exact Bardeen--Press--Teukolsky (1972) @bardeen1972 radius $r_"ISCO"(a^*)$ (`6.000 M` at $a^* = 0$, `1.237 M` at $a^* = 0.998$).

=== Novikov--Thorne Disk, Unclamped Planck Emission & Lupton Stretch

Both Schwarzschild and Kerr renderers embed a geometrically thin, optically thick Novikov--Thorne @novikov1973 turbulent accretion disk inside an optically thin spherical hot corona (`SchwarzschildDiskCorona`), evaluated via unbiased Woodcock delta-tracking under an exact triangle-inequality segment majorant. The disk flux scales with the relativistic profile $f_"NT"(x) = (1 - x^(-1/2)) \/ x^3$ ($x = rho \/ r_"in"$), modulated by 4-octave Keplerian-sheared 3D plasma turbulence.

Specific intensity transforms invariantly along null geodesics via Liouville's theorem ($I_nu \/ nu^3 = "const"$). With covariant redshift and relativistic Doppler beaming factor
$ g = (-k_mu u_"obs"^mu) / (-k_mu u_"em"^mu), $ <eq:astro-redshift>
observed radiance evaluates the unclamped Planck function $B_lambda(lambda, g T_"emit")$ at sRGB effective wavelengths $(650, 540, 450) thin "nm"$ (normalized so $6000 thin "K"$ emits $[1, 1, 1]$). Dynamic range spanning multiple decades is compressed using the Lupton et al. (2004) @lupton2004 astronomical `asinh` stretch:
$ I_"out" = I_"in" dot.op ("asinh"(alpha dot.op I_"lum" \/ s)) / (alpha dot.op I_"lum"), $ <eq:astro-lupton>
preserving chromaticity from warm amber outer plasma to electric blue-white Doppler-boosted approaching inner orbits. Dynamic extensions include *slow-light retardation* (advecting Keplerian spiral phase by coordinate travel time) and analytical *GRMHD MAD/SANE* magnetized plasma emissivities.

=== 4-Stokes Polarized Synchrotron Transfer (EHT Gold)

To reproduce Event Horizon Telescope (EHT) `86`, `230`, and `345 GHz` observables @gold2020_eht, `atome-astro-rt::pol` integrates the covariant 4-Stokes radiative transfer equation for $upright(S) = (I, Q, U, V)^T$ @landi2004:
$
  dv(upright(S), lambda) = mat(j_I; j_Q; j_U; j_V) - mat(
    alpha_I, alpha_Q, alpha_U, alpha_V;
    alpha_Q, alpha_I, rho_V, -rho_U;
    alpha_U, -rho_V, alpha_I, rho_Q;
    alpha_V, rho_U, -rho_Q, alpha_I;
  ) upright(S),
$ <eq:astro-stokes>
using Dexter (2016) @dexter2016 thermal synchrotron emissivities, absorptivities, and Faraday rotation/conversion coefficients $(rho_V, rho_Q, rho_U)$ satisfying Kirchhoff's law $j_I \/ alpha_I = B_nu(T_e)$. Polarization basis vectors $f^mu$ are parallel-transported along outgoing Kerr--Schild null geodesics ($dv(f^mu, lambda) = -Gamma^mu_(alpha beta) k^alpha f^beta$), verified against exact conservation of the complex Kerr Penrose--Walker constant $kappa_"PW"$ and the complex azimuthal spiral mode $beta_2$.

== Cosmological Gravitational Lensing, Cosmic-Web IGM & Deep-Field Sky <sec:phys-astro-cosmo>

=== Thin-Lens Cosmological Optics

In the weak-field, thin-screen cosmological limit @schneider1992_lensing, angular source position $beta$ maps from observed image angle $theta$ via the gravitational lens equation $beta = theta - alpha(theta)$, where the scaled deflection angle $alpha(theta)$ derives from the projected surface mass density $Sigma(theta)$ normalized by the critical surface density $Sigma_"cr" = c^2 D_s \/ (4 pi G D_l D_(l s))$:
1. *Point-mass (Schwarzschild) lens (`PointMassLens`):*
   $ alpha(theta) = theta_E^2 theta / norm(theta)^2, quad theta_(plus.minus) = 1 / 2 (beta plus.minus sqrt(beta^2 + 4 theta_E^2)), quad mu_(plus.minus) = 1 / 2 ( (u^2 + 2) / (u sqrt(u^2 + 4)) plus.minus 1 ), $ <eq:cosmo-point-lens>
   with $u = norm(beta) \/ theta_E$ and Einstein radius $theta_E = sqrt(4 G M D_(l s) \/ (c^2 D_l D_s))$.
2. *Singular Isothermal Sphere dark-matter halo (`SisHaloLens`):*
   $ alpha(theta) = theta_E hat(theta), quad kappa(theta) = gamma(theta) = theta_E / (2 norm(theta)), $ <eq:cosmo-sis-lens>
   where $kappa$ is dimensionless convergence and $gamma$ is shear.
3. *Cluster strong-lensing Einstein arcs (`atome-astro-galaxy::agn::eval_strong_lens_arcs`):* Models a galaxy-cluster core with an elliptical cored-SIS potential (axis ratio $q = 1 - e$, core radius $r_c$, external tidal shear $gamma_"ext"$) perturbed by four member subhalos:
   $
     alpha_x = theta_E x / r_"ell" + gamma_"ext" x + sum_(m=1)^4 s_m (x - x_m) / r_m, quad
     alpha_y = theta_E (y \/ q^2) / r_"ell" - gamma_"ext" y + sum_(m=1)^4 s_m (y - y_m) / r_m,
   $ <eq:cosmo-cluster-lens>
   with $r_"ell" = sqrt(x^2 + (y \/ q)^2 + r_c^2)$ and $r_m = sqrt((x - x_m)^2 + (y - y_m)^2 + r_(s,m)^2)$. Tracing six blue/golden background source galaxies straddling the diamond caustic produces realistic tangential Einstein arcs.

=== 3D Cosmic-Web Filament & Cluster Halo Gas (`CosmicFilamentMedium`)

For intergalactic-medium (IGM) radiative transfer, `atome-astro-rt::medium::CosmicFilamentMedium` combines a spherical $beta$-model galaxy-cluster halo with an axially modulated cylindrical cosmic-web filament:
$
  Sigma_t(x, y, z) = sigma_h / (1 + (r \/ r_c)^2)^(3\/2) + sigma_f exp(-1 / 2 (rho \/ r_f)^2) (0.7 + 0.3 cos(k_z z)),
$ <eq:cosmo-filament>
where $r = sqrt(x^2 + y^2 + z^2)$ and $rho = sqrt(x^2 + y^2)$ (Mpc). The global analytic upper bound $Sigma_"maj" = sigma_h + sigma_f$ holds unconditionally across $RR^3$, enabling exact unbiased Woodcock delta-tracking.

=== Extragalactic Hubble/JWST Deep-Field Sky

To eliminate unphysical flat-black backgrounds in cosmological, galaxy, and deep-exposure scenes, `atome-astro-galaxy::volrt::extragalactic_deep_field_sky_rgb` and `atome-astro-rt::metric::background_sky_rgb` project rays onto a deterministic 6-face cubemap (`cubemap_project`):
- *Multi-layer pinpoint star catalog:* three (`VolRT`) to four (`GRRT`) hashed angular grids spanning bright foreground stars down to faint field stars, each tinted by Planckian O/B/A/F/G/K/M stellar chromaticity.
- *Distant background galaxy field (`sky_distant_galaxies`):* sparse elliptical and disk galaxies placed on a `72 x 72` per-face cubemap grid with random position angles, axis ratios $q in [0.28, 0.73]$, and two-component radial surface-brightness profiles ($0.35 e^(-r_n) + 0.65 e^(-3.6 r_n)$) splitting between warm evolved ellipticals and blue star-forming spirals. Behind gravitational lenses (Section 9.1--9.2), these galaxies naturally shear into weak-lensing arclets and strong-lensing Einstein rings.
- *Galactic plane mode (`GRRT` / Stars):* adds a tilted Milky Way bulge, multi-octave fBm Great Rift dark dust lanes, and H-$alpha$/O-III emission nebulae; extragalactic deep-field scenes disable Milky Way haze to maintain an uncontaminated cosmological background.

== Multi-Population Galaxy Dynamics, SPH & 3D Dust RT <sec:phys-astro-galaxy>

`atome-astro-galaxy` evolves five coupled populations (`Smbh`, `Bulge`, `DiskStar`, `GasNebula`, `DarkMatter`) initialized via deterministic counter streams (`SplitMix64` / `StreamAllocator`):
1. *Softened gravitation:* Plummer-softened Newtonian acceleration $a_i = -sum_(j != i) G m_j (rvec_i - rvec_j) \/ (norm(rvec_i - rvec_j)^2 + epsilon^2)^(3\/2)$, evaluated by exact direct summation, monopole Morton-LBVH, or compact quadrupole LBVH.
2. *3D Wendland $C^2$ SPH hydrodynamics @wendland1995:* Compactly supported smooth kernel $W(q) prop (1 - q)^4 (1 + 4 q)$ ($q = r \/ h in [0, 1]$) solving adaptive smoothing-length density $rho_i = sum_j m_j W(r_(i j), h_i)$, symmetric pressure-gradient momentum with Balsara-limited artificial viscosity, radiative cooling, and Kennicutt--Schmidt star-formation conversion.
3. *`SKIRT`-lite 3D volumetric dust RT (`volrt`) & AGN feedback:* Deposits stellar emission and interstellar dust onto nested 3D grids, applies 2-stage domain-warped dust filaments with Cardelli et al. (1989) @cardelli1989 $R_V = 3.1$ optical/NIR extinction ratios (`[0.68, 1.00, 1.44]` in `R/G/B`), and composites optional AGN biconical ionization cones, relativistic Doppler-boosted jets ($delta = [Gamma (1 - beta cos theta)]^(-1)$), and M82-style starburst H-$alpha$ superwinds across a 15-scene Hubble morphological catalog.

== Compact Objects, Stellar Photospheres, Supernovae & TDEs (Track E) <sec:phys-astro-stars>

`atome-astro-stars` completes the multi-scale astrophysics hierarchy from neutron-star interiors to explosive transients:
1. *Relativistic TOV neutron stars (`neutron_star`):* Integrates the Tolman--Oppenheimer--Volkoff hydrostatic equilibrium equations:
   $ dv(P, r) = - (G (rho + P \/ c^2)(m + 4 pi r^3 P \/ c^2)) / (r (r - 2 G m \/ c^2)), quad dv(m, r) = 4 pi r^2 rho, $ <eq:astro-tov>
   using the 4-segment `SLy` low-density crust matched continuously to 3-piece core polytropes (`SLy4`, `AP4`, `MPA1`, `H4`) from Read et al. (2009) @read2009_tov.
2. *Self-lensed millisecond pulsar (NICER):* Combines AlGendy--Morsink rotational oblateness with exact Schwarzschild light bending and Shapiro time delay @beloborodov2002 @bogdanov2019_nicer plus Radhakrishnan--Cooke rotating-vector-model (RVM) polarization sweeps.
3. *1D LTE stellar photospheres (`stellar`):* Plane-parallel formal radiative transfer using the Krishna Swamy (1966) $T(tau_500)$ relation ($T_"eff" = 5772 thin "K"$ solar baseline) and John (1988) $H^-$ bound-free + free-free opacity ratios with zero fitted parameters, validated against Neckel & Labs (1994) @neckel1994.
4. *Supernovae, kilonovae & TDEs (`supernova`, `tde`):* Couples pure-Rust `CRAM-16` radioactive decay chains (`56Ni -> 56Co -> 56Fe` and 8-species $r$-process) into integrating-factor Arnett (1982) @arnett1982 diffusion light curves for Type Ia `W7` @nomoto1984_w7 (with Sobolev P-Cygni `Si II 6355 Å` line synthesis) and `GW170817` kilonovae, plus Lane--Emden polytrope + SPH tidal disruption events exhibiting $t^(-5\/3)$ fallback scaling.

== Astrophysics & Cosmology Oracle Validation Matrix <sec:phys-astro-oracles>

@tab:astro-oracles summarizes all `11/11` external literature oracles verified in `atome-results/studies/astro/` and certified live on NVIDIA L4 (`benchmarks/results_gpu/l4/astro/cert_summary.csv`).

#figure(
  table(
    columns: (1.25fr, 1.35fr, 1.5fr, 0.7fr),
    [*Oracle / Domain*], [*Reference*], [*Archived Residual / Value*], [*Status*],
    [Schwarzschild shadow], [Bardeen (1973) @bardeen1973], [$a^* = 0$, $r_"cam" = 10^5 M$ vs. $3 sqrt(3) M$ (`< 1e-4`)], [PASS],
    [Kerr 4-spin D-shadow], [Bardeen (1973) @bardeen1973], [$a^* in {0.0, 0.6, 0.998}$, $max |cal(H)| < 10^(-12)$], [PASS],
    [EHT polarized GRRT], [Gold et al. (2020) @gold2020_eht], [`86/230/345 GHz`, `pw_drift = 5.224e-15`, `faraday_err = 0.0`], [PASS],
    [3D Sod shock tube], [Toro (2009) @toro2009_riemann], [`L1(rho)` order `1.281`, finest `< 2.5%`], [PASS],
    [3D Sedov--Taylor blast], [Kamm & Timmes (2007) @kamm2007_sedov], [Self-similar shock radius convergence], [PASS],
    [Plummer gravity CDF], [Direct $O(N^2)$ sum ($N = 1024$)], [`FlatLbvH` & `CompactQuadLbvh` CDF verified], [PASS],
    [Flared-disk dust RT], [Pascucci et al. (2004) @pascucci2004], [Cardelli @cardelli1989 + Woodcock MC transmission], [PASS],
    [TOV neutron stars], [Read et al. (2009) @read2009_tov], [`SLy4`: $M_"max" = 2.048 M_dot.o$ (`0.03%`), $R_(1.4) = 11.71 thin "km"$ (`0.26%`)], [PASS],
    [NICER pulsar waveform], [Bogdanov (2019) @bogdanov2019_nicer], [`0.2017%` max / `0.1285%` RMS (`binet = 1.323e-9 rad`)], [PASS],
    [Solar limb darkening], [Neckel & Labs (1994) @neckel1994], [`373.7`--`850 nm` RMS `0.0116`--`0.0250` (0 free params)], [PASS],
    [Type Ia `W7` & CRAM-16], [Nomoto (1984) @nomoto1984_w7; Arnett @arnett1982], [`L_pk = 1.217e43 erg/s`, `v_SiII = 10802.9 km/s`, `r`-proc `2.40e-15`], [PASS],
  ),
  caption: [External astrophysics and cosmology oracle matrix (`11/11 PASS` on CPU and NVIDIA L4 `sm_89`). Note: thermal MIR/FIR dust re-emission lies outside `volrt` scope.],
) <tab:astro-oracles>
