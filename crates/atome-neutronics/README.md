# atome-neutronics

Tier 1 deterministic neutron transport, diffusion, lattice, kinetics, and adjoint sensitivity solver crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

`atome-neutronics` is completely reactor-family-agnostic: it consumes geometry meshes from `atome-mesh`, cross-section bundles from `atome-data`, and Creusot/Kani-verified numerical contracts from `atome-kernel` and `atome-nuclear-kernel`.

---

## Architecture & Module Map

| Module | Role |
| :--- | :--- |
| `sp3` | Multi-group `SP3` (`2x2` BSR) and `P1` finite-volume within-group assembly, precomputed `MeshSparsityPattern`, compact lower/upper storage, and optional `GET` discontinuity factors (`FaceAdfTable`). |
| `eigen` | Forward and exact algebraic discrete-adjoint (`M^T`, `F^T`) multi-group eigenvalue drivers (`odCMFD`, Wielandt shift, Krylov–Schur), thermal upscatter (`allow_upscatter = true` GS + right-preconditioned `GMRES(m)`), kinetics parameters, and exact perturbation reactivity. |
| `cmfd` | 1-group and 2-group optimal-diffusive `odCMFD` acceleration (`agg`, `collapse`, `coarse_op`, `coarse_iter`, `cycle`, `resident`), uniform block and variable CSR `SpatialPartition` aggregation, flat contiguous coarse workspaces, and device-resident / lane-batched backend traits. |
| `nem` | Trigonal-Z `SP3` Nodal Expansion Method (`TrigonalNemSolver`, `NodalKrylovSolver`, two-node response matrices with `ADF` support, M-matrix-safe `D_hat` equivalence updates, partial control-rod cusping, and 1G-`CMFD` acceleration). |
| `sn` | `DGFEM-P1` discrete-ordinates (`S_N`) prism transport (`SnPrismSolver`, Chebyshev–Legendre / level-symmetric quadratures, `P0`–`P3` real spherical-harmonic scattering, flat CSR topological sweep ordering, and flat contiguous scattering tables). |
| `moc` | Cyclic modular 2D Method of Characteristics (`Moc2dSolver`, `build_cyclic_ray_trace`, Tabuchi–Yamamoto 3-point polar quadrature, CSR ray-segment tables, zero-allocation `MocWorkspace`) and coupled `2D/1D` axial diffusion/transverse-leakage transport (`Moc2d1dSolver`). |
| `gpt` | Generalized Perturbation Theory (`compute_keff_sensitivities_gpt`, deflated-`GMRES` singular generalized adjoint `solve_gpt_response_ratio_sensitivity`), sandwich uncertainty propagation (`sandwich_variance`), and `GLLS` nuclear-data assimilation (`run_glls_assimilation`). |
| `adf` & `boron` | Generalized Equivalence Theory (`FaceAdfTable`, Smith 1986) surface discontinuity factors and bracketed critical soluble-boron search (`find_critical_boron_ppm`, backed by verified `BrentSearch`). |
| `xs` & `sph` | Bondarenko self-shielded cross-section evaluation (`BondarenkoXsProvider`, sharded `Arc<[f64]>` `sigma0` memoization, flat CSR scattering builders) and Superhomogenization (`SPH`) mesh calibration. |
| `krylov` | Preconditioned conjugate gradient (`PCG`), restarted flexible `GMRES(m)` with reusable `GmresWorkspace`, matrix-free `BiCGSTAB`, and opaque `Block2x2Precond` / `ScalarPrecond` builders (`IC(0)`, block-Jacobi, envelope/nested-dissection Cholesky). |
| `transient` | Predictor-Corrector Quasi-Static (`PCQM`) space-time transients, adaptive step halving/BDF-2, `Radau IIA` point kinetics (`PRK`), delayed neutron precursors, and decay heat. |
| `atg` | Adaptive Tensor-Grid (`ATG`) compression (`ThinSvd`, `TtTensor`, dyadic quantization, and multi-slice signed `INT8` Ozaki GEMM reference). |

---

## Example

```rust
use atome_neutronics::moc::{
    MocLatticeSpec, MocPinCellSpec, PolarQuadrature, build_cyclic_ray_trace,
};

let ty = PolarQuadrature::tabuchi_yamamoto_3();
assert!((ty.weight_sum() - 1.0).abs() < 1.0e-12);

let pin = MocPinCellSpec::concentric(1.26, vec![0.40], vec![0, 1]);
let spec = MocLatticeSpec {
    nx: 1,
    ny: 1,
    pitch: 1.26,
    pins: vec![pin],
    n_azim_half: 4,
    ray_spacing_req: 0.10,
    reflective: true,
};
let trace = build_cyclic_ray_trace(&spec)?;
assert_eq!(trace.n_fsr, 2);
assert!((trace.total_track_volume - trace.total_geom_volume).abs() < 1.0e-10);
# Ok::<(), atome_neutronics::NeutronicsError>(())
```

---

## Verification Commands

```bash
cargo test -p atome-neutronics --locked
cargo clippy -p atome-neutronics --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-neutronics --no-deps
```

## Documentation & Links

- API reference: <https://docs.rs/atome-neutronics>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
