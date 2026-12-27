# `0.2.0` Proof Closure & `M20` Multi-Reactor Specification — `atome-nuclear`

Concrete technical specification for closing **`0.2.0` (`M11` Gate 3 / `opgraph` `6/6` / Faial DRF / Gate 6)** and implementing **`M20` (`v0.4.0`) — multi-reactor families (`PWR`, `HTGR`, `MSR`/`LFR`)** on branch `dev/0.2.0`.

For the actionable step-by-step checklist, see [`TODO.md`](TODO.md). For live verification gates, see [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md). For numeric pass/fail targets, see [`ROADMAP-VALIDATION-THRESHOLDS.md`](ROADMAP-VALIDATION-THRESHOLDS.md).

---

## 1. `0.2.0` Proof & Release Closure (`N-0.2a`)

`atome-nuclear` ships `14` crates, `14` Rocq modules (`73/73` audited headline theorems, `106 Qed.`, `0 Admitted`), `140 + 24` Creusot proofs, `37 + 2 + 11 + 3 = 53` Kani harnesses, `112/112` `CheckedLaunch` (`80` `KernelSig`), `85/85` `feature-powerset`, and live `opgraph/` on `6/6` `.cu` kernels (`4` unit + `16` integration + `3` doc tests, `14/14` negative checks: `3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence). Tracks 1–3 (`N-M20a/b/c`) are complete; the remaining `0.2.0` closure items are:

1. **Live-GPU Gate 3 Sign-Off (Sunday campaign):**
   - Execute `make cuda-sanitize` (`memcheck`, `racecheck`, `initcheck`) on `G4`/`A100`/`L4` under [`../opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md) (`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`).
   - Record CPU-oracle parity (`<= 1e-10`) and NVRTC flag timing deltas; flip the Gate 3 live-GPU checkbox in [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md).
2. **Live `opgraph/` (`6/6` `.cu` kernels — complete):**
   - Covers all `6/6` live `.cu` files including `sp3_bsr_kernels.cu`, `atg_int8_kernels.cu`, and `moc_2d_kernels.cu` (`opgraph_moc_2d_sweep_matches_unmodified_cu`).
3. **Faial Data-Race Freedom (DRF):**
   - `scripts/check_faial_drf.sh`, `make faial-drf`, and CI job `faial-drf` (`ghcr.io/atome-project/faial-drf:2026.12`) are wired across all `6` `.cu` files (`cmfd_resident.cu`, `cram16_batched.cu`, `subchannel_th.cu`, `sp3_bsr_kernels.cu`, `atg_int8_kernels.cu`, `moc_2d_kernels.cu`); live solver execution awaits GHCR publish.
4. **Post-`0.1.0` CI Cleanup & Gate 6:**
   - Remove the temporary pre-publish sibling `[patch.crates-io]` fallback in `.github/workflows/ci.yml` once `atome-core 0.1.0` is live on crates.io.
   - `creusot-replay` (`ghcr.io/atome-project/creusot-why3:0.16`) is wired into `.github/workflows/ci.yml` and `ci-gate` for automated `make creusot && make layer2`; live execution awaits GHCR publish (closes **Gate 6**).
5. **Modularization (complete):**
   - Split `L1_1_ChebyshevClosures.v` into `L1_1a_ChebyshevBase.v` (`374` LOC, `13 Qed.`) + `L1_1b_ChebyshevBounds.v` (`711` LOC, `17 Qed.`).

---

## 2. `M20` (`v0.4.0`) — Multi-Reactor Families (`PWR`, `HTGR`, `MSR`/`LFR`)

### 2.1 Neutronics & Data Extensions

- **Thermal upscatter (`crates/atome-neutronics/`):**
  - Activate `allow_upscatter = true` in `SP3`/`P1`/`NEM` outer sweeps using Gauss-Seidel or Krylov inner-group coupling whenever `g' > g` scattering entries are present (zero overhead when `allow_upscatter = false`).
- **Critical soluble boron search (`crates/atome-neutronics/`):**
  - Bracketed root find on `k_eff(C_B) = 1.0` (`ppm`) reusing `atome-kernel`'s verified `BrentSearch` with explicit physical bounds `[0, C_B_max]` and fail-closed non-convergence errors.
- **Assembly discontinuity factors (`ADF`):**
  - Surface flux-jump coefficients `f_{g,s}` at heterogeneous assembly interfaces in `FVM` and `NEM`, defaulting to `1.0` (exact bit-identity with `M10` SFR runs).
- **Schema `2.1.0` / `3.0.0` (`crates/atome-data/`):**
  - Support thermal upscatter CSR matrices and separate elastic/inelastic covariance tags; preserve full drop-in compatibility with native `atome-ndgen` bundles (`ND-4`).

### 2.2 Generalized Coolant EOS & Contracts `C50`–`C52`

- Define a physics-agnostic **`CoolantEos`** trait in `crates/atome-th/` alongside existing sodium closures:
  - **`WaterEos`** (`PWR`): subcooled `IAPWS-IF97` density, viscosity, specific heat, thermal conductivity.
  - **`HeliumEos`** (`HTGR`): ideal/real-gas helium properties over high-temperature envelopes.
  - **`SaltEos`** (`MSR`): `FLiBe` / `NaF-ZrF4` molten-salt liquid-phase correlations.
  - **`LeadEos`** (`LFR`): liquid-lead correlations for optional `ALFRED`/`MYRRHA` studies.
- **Verified Kernel Contracts (`crates/atome-nuclear-kernel/`, `#![forbid(unsafe_code)]`):**
  - **`C50`**: `WaterEos` / `SaltEos` / `HeliumEos` temperature-pressure domain clamping and strictly positive outputs (`rho, mu, cp, k > 0`).
  - **`C51`**: `ADF` positivity and safe surface-ratio bounds (`0 < f_min <= f_{g,s} <= f_max`).
  - **`C52`**: Soluble boron bracket monotonicity & termination preconditions for `BrentSearch`.
  - **Layer 1 Rocq:** `rocq/theories/L1_9_WaterSaltEos.v` proving positivity and monotonicity bounds on the locked `atome-rocq` switch.

### 2.3 Tier 2 Family Crates & `atome-sdk` Feature Flags

| Crate (Implemented) | Feature Flag | Geometry | Primary Benchmark (`atome-results`) |
| :--- | :--- | :--- | :--- |
| `crates/atome-sfr` *(existing)* | `sfr` *(default)* | `HexZ` / `PinCutoutHexZ` | `studies/sfr/superphenix/`, `studies/sfr/astrid/` |
| `crates/atome-pwr` | `pwr` | `Xyz3dMesh` (`atome-core` `M20`) | `studies/pwr/vera/` (CASL `VERA` 1–5) |
| `crates/atome-htgr` | `htgr` | `HexZ` / `Xyz3dMesh` | Pebble/prismatic HTGR cases |
| `crates/atome-msr` | `msr` | `Xyz3dMesh` / `RZ` | `studies/msr/msre/` |

**Compatibility guarantee:** `atome-sdk` keeps compiling with `--no-default-features` (`make test-no-sfr`), and every `M10` SFR benchmark and proof count must stay 100% regression-free.
