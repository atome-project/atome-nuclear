# atome-nuclear-kernel

Formally verified pure nuclear physics, transport, depletion, thermal-hydraulic, and reactor-control kernels for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Role & Boundaries

`atome-nuclear-kernel` is the nuclear formal-verification root of the workspace:

- **Zero IO, zero `unsafe`:** enforces `#![forbid(unsafe_code)]` and depends solely on `atome-kernel` (`atome-core`) and `creusot-std`.
- **Single source of truth:** empirical correlations and rational constants are defined once via `atome_kernel::define_rat_const!` and shared between Creusot ghost `Real` proofs and checked runtime `f64` evaluators.
- **Verification inventory:** **`137` Creusot `0.16` proof files** (`why3find.proofs/`, `make creusot`) and **`34` Kani bounded model-checking harnesses** (`make kani`) across **`21` kernel modules**, backed by machine-checked Layer 1 theorems in [`rocq/`](../../rocq/README.md).

## Modules & Verified Contracts

| Domain | Module | Scope & Invariants | Creusot Proofs |
| :--- | :--- | :--- | :---: |
| **Neutronics & Transport** | `marshak` | SP3 / P1 Marshak boundary elimination (`W*H` symmetry, strict determinant positivity) | `10` |
| | `nodal` | 5-face prism slots, `Tri(1)` intra-hex involution, coarse-group collapse, rod-tip bounds, SP3 Helmholtz roots, M-matrix `D_hat` clamping, bilinear rod cusping, `i32` cuSPARSE index bounds | `13` |
| | `transport` | 3D `Sn` discrete-ordinates quadrature validation and `SPH` factor positivity | `5` |
| | `wielandt` | Adaptive Wielandt eigenvalue shift clamp (`k_s > k > 0`) | `2` |
| | `kinetics` | Cancellation-free exponential-differencing precursor weights, Taylor series guards, delayed-group checks | `2` |
| | `damping` | odCMFD `2^-level` prolongation damping ladder and 3-calm-cycle full restoration | `3` |
| | `axial` | Constructive 5-zone SFR assembly column layer allocation (conservation, symmetry, `20*k` uniformity) | `1` |
| | `moc_rays` | Method of Characteristics azimuthal angle counts, reflective/cyclic pairing involution, pitch track counts, CSR ray-segment bounds, cancellation-free `1 - exp(-tau)` attenuation, volume renormalization | `5` |
| **Depletion & Multi-Cycle** | `zai` | Canonical `ZAI = 10000*Z + 10*A + M` encode/decode bijection and reserved LFP range `[9_900_000, 9_909_999]` | `7` |
| | `bateman` | Canonical Bateman CSR/triplet index validation and non-negative density clamping with exact loss accounting | `9` |
| | `cram_ctrl` | CRAM-14 / CRAM-16 complex pole-pair count (`7`/`8`) and strictly positive substep schedule | `3` |
| | `cram_lu` | Sparse complex LU pivot permutation bijection, strict lower/upper triangular CSR bounds, NaN-safe complex pivot guard | `7` |
| | `multicycle` | Refueling shuffle-map bijection validation (`FRESH_FUEL_SLOT` sentinel, no duplicates/OOB) and nucleon mass-balance verification | `2` |
| **Coupling & Control** | `pcqm_ctrl` | PCQM adaptive macro-step denominator guard, rejection halving termination, zero-stable variable-step BDF-2 weights | `6` |
| | `coupling` | Current-consistent upwind CMFD face couplings preserving M-matrix signs | `2` |
| | `stall` | CMFD no-progress fallback window and pin-Picard TDMA round-off stopping floor | `3` |
| | `m20_contracts` | Assembly discontinuity factor (ADF) table dimensions/surface ratio bounds and critical soluble-boron bisection termination & bracket checks | `5` |
| **Thermal-Hydraulics** | `closures` | Carbajo MOX `k(T)` (including 64-panel degree-9 Chebyshev table), `UO2`/`PuO2` `c_p`, 316Ti cladding, Ross-Stoute gap, Fink-Leibowitz liquid sodium, Cheng-Todreas friction, liquid-metal Nusselt laws | `17` |
| | `coolant_eos` | Multi-coolant EOS positivity & domain guards: `IAPWS-IF97` light water, Petersen helium, `FLiBe` / `NaF-ZrF4` molten salts, OECD/NEA liquid lead | `10` |
| | `channel` | Upwind flow-reversal indexing, finite-volume enthalpy telescoping, sodium boiling/melt alarms | `6` |
| | `subchannel` | Flat 3D/4D SoA indexing, symmetric `i32` CSR adjacency & pin-map validation, 1D CUDA launch grid math, Cheng-Todreas wire-wrap mixing | `19` |
| **Total** | **`21` modules** | | **`137`** |

## Examples

```rust
use atome_nuclear_kernel::coolant_eos::{SaltKind, lead_rho_f64, salt_rho_f64, water_rho_f64};
use atome_nuclear_kernel::m20_contracts::{validate_adf_table_dims, validate_boron_bracket_f64};
use atome_nuclear_kernel::moc_rays::{moc_angle_index_partner, moc_azimuthal_count};
use atome_nuclear_kernel::multicycle::{FRESH_FUEL_SLOT, validate_shuffle_map};
use atome_nuclear_kernel::zai::{zai_decode_checked, zai_encode_checked};

assert_eq!(zai_encode_checked(92, 238, 0), Some(922_380));
assert_eq!(zai_decode_checked(922_380), Some((92, 238, 0)));

assert!((water_rho_f64(573.15, 15.5e6)? - 726.0).abs() / 726.0 < 0.01);
assert!(salt_rho_f64(SaltKind::Flibe, 900.0)? > 1700.0);
assert!(lead_rho_f64(700.0)? > 10_000.0);

assert!(validate_adf_table_dims(4, 2, 8));
validate_boron_bracket_f64(0.0, 2000.0, 3000.0, 1.08, 0.92)?;

let n_azim = moc_azimuthal_count(8).expect("valid half count");
assert_eq!(moc_angle_index_partner(0, n_azim), Some(n_azim - 1));
assert!(validate_shuffle_map(3, &[1, FRESH_FUEL_SLOT, 0]));
# Ok::<(), atome_nuclear_kernel::SolverErr>(())
```

## Verification Commands

Run from the repository root:

```bash
cargo test -p atome-nuclear-kernel --locked
cargo clippy -p atome-nuclear-kernel --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p atome-nuclear-kernel --no-deps
make creusot   # Replay all 137 Creusot 0.16 proofs
make kani      # Run 34 nuclear-kernel + 2 atome-data Kani harnesses
```

## Documentation & Links

- Proof architecture: [`doc/PROOF-LAYERS.md`](../../doc/PROOF-LAYERS.md) and [`doc/BRIDGE-MAP.md`](../../doc/BRIDGE-MAP.md)
- API reference: <https://docs.rs/atome-nuclear-kernel>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT ([`LICENSE`](../../LICENSE))
- Documentation: CC-BY 4.0 ([`doc/LICENSE`](../../doc/LICENSE))
