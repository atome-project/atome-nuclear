#import "../common/template.typ": *
#import "../common/notation.typ": *

= Monte Carlo, Cosmology & Astrophysics Solvers <sec:num-mc-astro>

This chapter documents the discrete algorithms, device-resident GPU layouts, and `v0.2.0` cross-hardware microarchitectural optimizations for the three non-deterministic-reactor subsystems added alongside Chapters 1--5c: the physics-agnostic Monte Carlo substrate (`atome-mc`), continuous-energy nuclear/fusion Monte Carlo (`atome-continuous-mc`), and cosmology and relativistic astrophysics (`atome-astro`).

== Physics-Agnostic & Continuous-Energy Monte Carlo Numerics <sec:num-mc>

=== Counter-Based RNG, SoA `ParticleBank` & Canonical Reduction

`atome-mc-kernel` (`#![forbid(unsafe_code)]`) avoids stateful mutable RNG streams in favor of deterministic counter-based `SplitMix64` sampling paired with an injective `StreamAllocator`, ensuring every history $(b, p, d)$ produces identical draws regardless of CPU thread count or GPU warp scheduling. On GPU (`atome-mc-cuda`), active particles reside in a Structure-of-Arrays (SoA) `ParticleBank` packed to exactly *`96 B/particle`* (under the `128 B/particle` budget), minimizing strided global loads and matching checked prefix-sum compaction (`compact_queue.cu`: `compact_queue_block_scan`, `compact_queue_scan_blocks`, `compact_queue`).

Floating-point tally accumulation eliminates warp atomic non-determinism via canonical two-pass 256-lane `f64` reduction (`reduce_tallies.cu`: `reduce_tallies_pass1`, `reduce_tallies`), proven bit-invariant under arbitrary CTA arrival schedules (`L1_MC_Reduction.v` `MC-RED-1`, golden digest `0x403507a786c22683` and `0`-ULP across `40 + 40` permuted C++20 `opgraph` schedules).

=== Device-Resident Continuous-Energy GPU Event Loop

Following GPU event-based transport principles @hamilton2019_shift @tramm2022_openmc_gpu, `atome-continuous-mc` decomposes each transport round into uniform kernels over the compact active queue (`4` nuclear `.cu` files plus `2` core `atome-mc` `.cu` files, `23` `__global__` entry points total across all `6` files):
1. `xs_lookup` / `xs_lookup_hashed`: unionized energy-grid binary search and macroscopic cross-section evaluation;
2. `geom_distance_csg` / `surface_cross_csg`: analytic CSG free-flight and surface-crossing distance evaluation;
3. `advance_track` / `advance_track_and_tally`: fused particle advection and track-length scoring;
4. `collision` / `collision_ce`: real vs. virtual Woodcock interaction sampling, `MF=4/5/6` kinematics, and fission-bank emission;
5. `compact_queue` + `reduce_tallies`: dead-particle compaction and deterministic tally reduction;
6. `energy_bucket_keys` + `energy_bit_flag` + `energy_bit_scatter`: optional 4-pass radix energy sort.

*Dispatch heuristic (`stable` vs. `energy` vs. `auto`):* On NVIDIA L4 (`sm_89`) `spx-cmp-het` runs (`benchmarks/results_gpu/l4/microbench_v020/`), `stable` ordering sustains `2.51M p/s` at `1M` histories/batch (`2.386 s`) versus `1.23M p/s` (`4.886 s`) for `energy` sorting, because sorting overhead outweighs cache coherence gains on compact nuclide tables. The `auto` selector (`2.51M p/s`, `2.388 s`) disables sorting below the nuclide/history threshold while preserving `0`-ULP parity (`BitwiseParityHarness`, `max_ulp = 0`, `sort_ulp = 0`).

=== CPU Pass 3 Memory & Lookup Optimizations

On Apple M2, Pass 3 profiling eliminated two severe host pathologies:
- *`ParticleBank` host staging (`mc_cuda_bench_host`):* switching staging access patterns and page alignment collapsed dTLB MPKI by `98.7%` (`28.272 -> 0.379`), dropped MemSpec flushes from `1,985.6` to `0.17 MPMI`, raised IPC from `3.19` to `4.41` (`57.6%` TMA Useful), and sped up `bank_push` (`2.31x`) and `bank_compact_into` (`1.68x`).
- *Energy-grid lookup (`continuous_mc_godiva`):* streamlining the transport/lookup loop cut retired instructions by `15%` (`2.0B -> 1.7B`) and MemSpec MPMI by `70%` (`118.6 -> 35.95` on `1T`), pushing single-thread IPC to `3.405` and 8-thread scaling to `10.14M p/s` (`2.03x` vs. baseline).

== Cosmology & Relativistic Astrophysics Numerical Methods <sec:num-astro>

=== Outgoing Kerr--Schild RK4 & Polarized Parallel Transport

1. *Adaptive geodesic integration (`grrt_woodcock.cu`, `grrt_kerr.cu`):* Schwarzschild rays use piecewise-linear deflection kicks tightened inside `3.5 r_s` (`min_ds = 0.012 r_s`). Kerr rays integrate exact 6D Hamiltonian equations in outgoing Kerr--Schild coordinates via 4th-order Runge--Kutta with zero `powf` or `atan2` calls, keeping $max |cal(H)| < 10^(-12)$ across $a^* in {0.0, 0.6, 0.998}$ and compiling with `0/0 B` register spills on `sm_89`. CPU Pass 3 instruction-level-parallelism (ILP) refactoring reduced instructions by `31.6%` (`7.9B -> 5.4B`) and lifted `kerr_grrt` by `2.08x` (`712.0 -> 342.1 ms`) at `0`-ULP parity.
2. *Contraction-first polarized transport (`grrt_kerr_pol.cu`):* Rather than materializing a 40-element Christoffel symbol table per RK4 stage, `grrt_kerr_pol_step` contracts $-Gamma^mu_(alpha beta) k^alpha f^beta$ directly into 4-vector components, followed by the exact Landi Degl'Innocenti $4 times 4$ matrix update (`pw_drift = 5.224e-15`, `faraday_err = 0.0`).

=== Parallel Morton-LBVH, Quadrupole Gravity & Wendland $C^2$ SPH

`atome-astro-galaxy` implements a Karras (2012) @karras2012 Linear Bounding Volume Hierarchy (`galaxy_lbvh_build.cu`):
- *30-bit Morton codes & GPU radix sort:* Quantizes normalized particle positions to `10` bits/axis (`galaxy_lbvh_morton_codes`, 4-bit radix histogram/scan/scatter passes).
- *Binary radix tree & fused upper merge:* Builds internal split ranges in parallel (`galaxy_lbvh_karras_ranges`), computes depth/skip links (`galaxy_lbvh_compute_skip`) for stackless GPU traversal (`galaxy_tree.cu`), and fuses top-level AABB and quadrupole reductions in shared memory (`galaxy_lbvh_merge_upper`, `galaxy_lbvh_quad_merge_upper_f32`).
- *Symplectic KDK & Wendland $C^2$ SPH:* Time integration uses kick--drift--kick leapfrog paired with `CompactQuadLbvh` (`f32` quadrupole moments), `galaxy_sph_density_h`, `galaxy_sph_forces`, and `galaxy_sph_cool_sfr` (`0/0 B` spills).

=== Brick-Skipped 3D Dust `VolRT`, 18K Tiling & Bloom Post-Processing

Hierarchical volumetric dust radiative transfer (`galaxy_volrt.cu`) executes eight header-free stages: particle deposition onto nested grids (`galaxy_volrt_deposit`), empty-brick occupancy masking (`galaxy_volrt_occ_mask`), local majorant bounds (`galaxy_volrt_majorant`), nested ray marching (`galaxy_volrt_render_nested`), dust-attenuated point stars (`galaxy_volrt_star_attenuate`), extragalactic deep-field sky compositing (`galaxy_volrt_composite_sky_f32`), and elliptical cored-SIS strong-lensing / AGN jet compositing (`galaxy_volrt_agn_pass`).

Large stills (up to True IMAX `18000 x 12588`, `58B` rays on A100-80GB) use resumable horizontal strip tiling with bounded host RSS (`4.44 GiB` peak). HDR post-processing (`postproc_bloom.cu`) performs 5-octave pyramid downsampling/separable Gaussian blur, Lupton `asinh` or ACES filmic tone mapping, and optional 24-step/LUT Planck temperature inversion regrading.

=== Track E Quadrature, TOV ODE & Shared-Memory Caching

In `atome-astro-stars` (`stars_rt.cu`), the self-lensed pulsar applies the singularity-free substitution $x = 1 - y^2$ evaluated via 32-point Gauss--Legendre quadrature, agreeing with an independent Binet RK4 ODE integrator to `1.323e-9 rad`. The TOV solver integrates with adaptive radial step `dr` across the continuous 4-segment `SLy` crust and 3-piece core. Pass 2 on L4 (`sm_89`) cached hot scene descriptors in shared memory (`3.5`--`3.8 KiB` SMEM) inside `stars_photosphere_trace`, `stars_supernova_trace`, and `stars_tde_trace`, delivering a `45.73x` speedup on `tde_stream` (`17,696.1 -> 386.9 ms` at `1080p`, `0/0 B` spill).

== Cross-Hardware Optimization Principles (CPU Pass 3 & GPU Pass 2) <sec:num-opt-principles>

Across all five layers, `v0.2.0` locked four transferable engineering principles:
1. *Hide serial latency with small-width ILP:* Batching 4 independent Thomas solves (`tdma_solve_batch4`) raised M2 IPC from `2.577` to `5.093` (`66.7%` TMA Useful, `3.1x/sys`) while halving MemSpec MPMI (`54.52 -> 28.43`).
2. *Eliminate register spills globally:* Tuning launch bounds and shared-memory staging eliminated every live spill across all `234/234` `sm_89` entry points in `ptxas_all_kernels.csv`—including `coarse_bicgstab_1block_f64` (`72/144 -> 0/0 B`), `cram16_batched_ipf_f64` (`56/288 -> 0/0 B`, `1.20x` speedup), and `subchannel_axial_march_block_f64` (`48/48 -> 0/0 B`).
3. *Tile `INT8` Tensor-Core Ozaki GEMM:* Replacing un-tiled slicing with `18 KiB` shared-memory tiling (`atg_ozaki_gemm_tiled_s8_f64`) reached `6.22x` speedup on `dense_128x128` (`s4_tc`, `1,225.0 GF/s`) and `2.49x` on `cram_64x64` (`s6_tc`, `478.4 GF/s`, `1.30e-13` relative $L_2$ error) on L4 `sm_89`.
4. *Keep profiling honest about hardware throttling:* Separating `1:64` FP64-throttled Ada/Blackwell (`L4`, `G4`) from `1:2` FP64 Ampere (`A100`) and measuring hardware PMU counters (IPC, L1D/dTLB MPKI, MemSpec MPMI, NCU L1/L2/divergence) prevents mistaking launch overhead or cache amplification for DRAM saturation.
