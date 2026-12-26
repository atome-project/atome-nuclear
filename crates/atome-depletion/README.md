# atome-depletion

Sparse Bateman matrix assembly, Gilbert–Peierls complex LU factorization with Smith division, substepped `CRAM-14`/`CRAM-16` isotopic depletion, flux–burnup coupling, and multi-cycle refueling/cooling for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Role & Boundaries

`atome-depletion` integrates stiff nuclear transmutation and radioactive decay ODEs (`dN/dt = A(phi) * N`) across single burnup zones and full multi-cycle reactor cores:

- **Zero IO, zero `unsafe`:** operates purely on in-memory `NuclearDataBundle`, `ShieldedMicroXs`, `ThField`, and `CsrMatrixF64` inputs.
- **Formal kernel enforcement:** delegates Bateman CSR/triplet invariants (`validate_bateman_csr`), non-negative post-CRAM clamping (`clamp_nuclide_densities_f64`), sparse LU pivot/permutation guards (`validate_pivot_perm`, `check_complex_pivot_f64`), shuffle-map bijections (`validate_shuffle_map`), and nucleon mass-balance checks (`check_isotope_mass_balance_f64`) to Creusot-verified `atome-nuclear-kernel`.

## Modules & Capabilities

| Module | Key Types & Functions | Purpose & Performance Invariants |
| :--- | :--- | :--- |
| `bateman` | `BundleBatemanBuilder`, `BatemanOptions`, `YieldMode`, `assemble_bateman_from_micro_xs` | Assembles canonical Bateman CSR matrices (strictly sorted columns per row, explicit `(r, r)` diagonal slot, `n_nuc < u32::MAX`) with `OpenMC`-style cumulative chain reduction and actinide-keyed `LFP` remapping; uses flat CSR reverse decay tables, contiguous `[n_energies * n_nuc]` cumulative yield buffers, and two-pass counting-sort CSR finalization |
| `c64` | `C64`, `SmithDiv` | Overflow-safe IEEE-754 complex double arithmetic using Smith's scaled division, precomputing pivot reciprocals once per diagonal pivot |
| `sparse_lu` | `SymbolicOrdering`, `SparseComplexLu` | Minimum-Degree fill-reducing ordering on `A + A^T` (with a degree-48 hub clique cap) and left-looking Gilbert–Peierls sparse complex LU with `0.1 * max_abs` threshold partial pivoting; uses `u32` factor indices + `u32::MAX` pivot sentinel, shares `Arc<SymbolicLuPattern>` across CRAM poles, and supports guarded numeric-only template refactorization with generation-stamped scratch buffers |
| `cram` | `CramConfig`, `CramOrder`, `CramForm`, `CramFactorizedStep`, `cram_expm_vec`, `deplete_zones_parallel` | Substepped `CRAM-14` and `CRAM-16` in `IPF` and `PFD` forms; reuses cached `(L_k, U_k)` factors across all `M_sub` substeps, parallelizes independent burnup zones via Rayon, and clamps minor negative round-off with exact loss accounting |
| `coupling` | `DepletionCoupling`, `CramDepletionEngine`, `BurnupStepper`, `integrate_celi_cf4`, `integrate_time_varying_bateman` | `ConstantEuler`, `CE/LI`, and `LE/QI` 4th-order Commutator-Free Magnus (`CF4`) time-varying flux integrators with Metzler-clamped midpoint fallback and automatic `Xe-135`/`Sm-149` poison substepping |
| `multicycle` | `MultiCycleChain`, `MultiCycleDriver`, `MultiCycleSchedule`, `CycleOperation`, `FuelBatchInventory`, `build_reference_180_nuclide_chain` | Standalone `150–300+`-nuclide (including a reference `180`-nuclide 3-cycle chain) irradiation, cooling, and refueling/shuffling driver; precomputes a flux-invariant `(n + 2) x (n + 2)` `AugmentedBaryonTemplate` (`N_in`/`N_out` Metzler nucleon-exchange accumulators) for zero-allocation in-place assembly updates and `< 1e-10` relative nucleon mass-balance verification |
| `metrics` | `BreedingMetrics`, `BreedingWeights`, `compute_breeding_metrics`, `heavy_metal_mass_kg`, `specific_burnup_gwd_per_thm` | Precursor-propagated `IBG`, `EBG`, `BR`, `BR_atom`, heavy-metal mass (`Z >= 90`), and specific burnup (`GWd/tHM`) |
| `error` | `DepletionError`, `DepletionResult` | Typed depletion and solver errors |

## Examples

```rust
use atome_depletion::{
    CycleOperation, DEFAULT_ASSEMBLY_VOLUME_CM3, DEFAULT_MASS_BALANCE_TOL_REL,
    FuelBatchInventory, MultiCycleDriver, MultiCycleSchedule,
    build_reference_180_nuclide_chain, build_reference_fresh_fuel_inventory,
};

let chain = build_reference_180_nuclide_chain()?;
assert_eq!(chain.n_nuclides(), 180);
assert!(chain.nucleon_column_balance_decay() < 1.0e-14);

let fresh = build_reference_fresh_fuel_inventory(&chain);
let mut inv = FuelBatchInventory::new(&chain, vec![fresh], DEFAULT_ASSEMBLY_VOLUME_CM3)?;
let driver = MultiCycleDriver::new(chain, DEFAULT_MASS_BALANCE_TOL_REL)?;
let sched = MultiCycleSchedule::new(vec![CycleOperation::Cooling {
    dt_s: 86_400.0,
    n_substeps: 1,
}]);
let report = driver.run(&mut inv, &sched)?;
assert!(report.max_mass_balance_err < 1.0e-10);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Verification Commands

Run from the repository root:

```bash
cargo test -p atome-depletion --locked
cargo clippy -p atome-depletion --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-depletion --no-deps
```

## Documentation & Links

- Architecture guide: [`doc/ARCHITECTURE-GUIDE.md`](../../doc/ARCHITECTURE-GUIDE.md)
- API reference: <https://docs.rs/atome-depletion>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT ([`LICENSE`](../../LICENSE))
- Documentation: CC-BY 4.0 ([`doc/LICENSE`](../../doc/LICENSE))
