# Implementation TODO — `atome-nuclear` (`dev/0.2.0` → `M35`)

Actionable, milestone-ordered checklist for **`atome-nuclear`** on branch `dev/0.2.0` (`v0.1.0` is tagged on `main` at `f5069d2`; `dev/0.2.0` is staged for `v0.2.0` merge).

For the technical spec, see [`M20-MULTI-REACTOR-SPEC.md`](M20-MULTI-REACTOR-SPEC.md); for live gates, see [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md); for numeric thresholds, see [`ROADMAP-VALIDATION-THRESHOLDS.md`](ROADMAP-VALIDATION-THRESHOLDS.md).

---

## Track 0 — `N-0.2a`: `0.2.0` Proof & Gate 3/6 Closure (Start Now on `dev/0.2.0`)

- [x] Extend `opgraph/` to **`sp3_bsr_kernels.cu`** (core + extended + fused PCG + lane-batched): `sp3_vec_axpy_f64`, `sp3_bsr2x2_spmv_f64`, `sp3_compact_spmv_f64` (`C18`), `sp3_extract_diag_inv_f64` (invertible + singular branch), `sp3_group_scatter_rhs_f64` (non-zero + zero scatter), `sp3_reconstruct_pins_f64` (3-pin + 0-pin SA skip) (`23/23` DAGs), fused PCG pipeline (`8` kernels, `114/114` DAGs + branch trace), ticketed permuted `sp3_bsr2x2_spmv_dot_alpha_f64` (`24/24` `S_4` perms + `13/13` DAGs), and 2D lane-batched variants (`6` kernels, `144/144` DAGs + disabled-lane skip) verified (`f32` kept as native `float`).
- [x] Extend `opgraph/` to **`atg_int8_kernels.cu`** (`3/3` kernels): `atg_fp64_gemm_batched_ref` (`4/4` DAGs), `atg_ozaki_gemm_batched_s8_f64` (`4/4` DAGs + `max_acc_out`), and shared-memory tiled `atg_ozaki_gemm_tiled_s8_f64` (`4/4` DAGs + `max_acc_out`) verified with first-class `Op::Ldexp` and ascending-diagonal negative mutation.
- [x] Extend `opgraph/` to **`moc_2d_kernels.cu`** (`6/6` `.cu` files, `4` unit + `16` integration + `3` doc tests incl. `opgraph_moc_2d_sweep_matches_unmodified_cu`, `14/14` negative checks: `3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence, `16 B` packed `Node`/`Key` arena + `CtaPool`).
- [x] Add `scripts/check_faial_drf.sh`, `make faial-drf`, and CI job `faial-drf` (`ghcr.io/atome-project/faial-drf:2026.12`) across all `6` `.cu` kernel files (`80` balanced `/*@...@*/` annotation blocks checked locally; `112/112` `CheckedLaunch`, `80` `KernelSig`).
- [ ] Run live **Faial** DRF solver across all `6` `.cu` kernel files once `ghcr.io/atome-project/faial-drf:2026.12` publishes.
- [ ] **Live-GPU Gate 3:** run `make cuda-sanitize` (`memcheck`/`racecheck`/`initcheck`) and record `--fmad=false` timing/parity delta on `G4`/`A100`/`L4`; check off Gate 3 in [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md).
- [ ] After `atome-core 0.2.0` publishes to crates.io, drop temporary pre-publish sibling `[patch.crates-io]` fallback in `.github/workflows/ci.yml`.
- [x] Wire shared `ghcr.io/atome-project/creusot-why3:0.16` CI job (`creusot-replay`) into `.github/workflows/ci.yml` and `ci-gate` to run `make creusot && make layer2`.
- [ ] Confirm live `creusot-replay` CI execution once `atome-ci-images` publishes `ghcr.io/atome-project/creusot-why3:0.16` (closes **Gate 6**).
- [x] Split `rocq/theories/L1_1_ChebyshevClosures.v` into `L1_1a_ChebyshevBase.v` (`374` LOC, `2` headline / `13 Qed.`, pure Stdlib) + `L1_1b_ChebyshevBounds.v` (`711` LOC, `8` headline / `17 Qed.`, Flocq + Interval + `MoxKCoeffs`).

---

## Track 1 — `N-M20a`: Thermal Upscatter, `ADF` & Soluble Boron Search

- [x] Implement `allow_upscatter = true` Gauss-Seidel/Krylov outer sweep in `atome-neutronics` (`g' > g`, automatic right-preconditioned matrix-free `GMRES(m)` escalation on slow contraction in FVM & NEM), preserving bit-identity when `false`.
- [x] Implement critical soluble boron search (`ppm`) in `crates/atome-neutronics/src/boron.rs` (`BoronSearchConfig`, `BoronSearchResult`, `apply_soluble_boron_macro_xs`, `find_critical_boron_ppm`) using `atome_kernel::BrentSearch` with fail-closed non-convergence errors.
- [x] Add Assembly Discontinuity Factors (`FaceAdfTable`, default `1.0`) in `crates/atome-neutronics/src/adf.rs` to `FVM` (Smith 1986 GET, non-symmetric `GMRES(m)` + exact `M^T` adjoint) and `NEM` (`solve_two_node_sp3_current_with_adf`, `solve_eigenvalue_with_adf`) interface equations.
- [x] Support `Schema 2.1.0` / `3.0.0` thermal upscatter CSR (`P0 >= 0`, signed `P1+`, `!allow_upscatter` fail-closed) and separate elastic (`MT=2`) / inelastic (`MT=4`) covariance tags (`CovarianceReactionTag`) in `atome-data` and `atome-io`.

---

## Track 2 — `N-M20b`: `CoolantEos`, Contracts `C50`–`C52` & `L1_9`

- [x] Define `CoolantEos` trait in `atome-th` and implement `WaterEos` (`IAPWS-IF97`), `HeliumEos`, `SaltEos` (`FLiBe`/`NaF-ZrF4`), and `LeadEos` alongside sodium (`crates/atome-th/src/coolants.rs`).
- [x] Add verified contracts **`C50`–`C52`** (EOS clamping/positivity, `ADF` bounds, boron bracket preconditions) in `crates/atome-nuclear-kernel/src/{coolant_eos,m20_contracts}.rs` + Creusot/Kani replays.
- [x] Prove `rocq/theories/L1_9_WaterSaltEos.v` on the locked `atome-rocq` switch; update [`BRIDGE-MAP.md`](BRIDGE-MAP.md) and assumption counts atomically (`73/73`).

---

## Track 3 — `N-M20c`: Tier 2 Family Crates & `atome-sdk` Feature Gates (`M20` / `v0.4.0`)

- [x] Create `crates/atome-pwr` (`features = ["pwr"]`), `crates/atome-htgr` (`features = ["htgr"]`), and `crates/atome-msr` (`features = ["msr"]`) consuming `atome-core`'s `Xyz3dMesh`.
- [x] Wire feature flags cleanly in `crates/atome-sdk/Cargo.toml` (`sfr`, `pwr`, `htgr`, `msr`, `all-families`, `cuda`); verify `make test-no-sfr` and `cargo-hack --feature-powerset` (`85/85`) stay green.
- [x] Verify zero regression on every `M10` SFR benchmark and proof count.

---

## Track 4 — `N-M25`: GPU `2D MOC` + `2D/1D` Lattice Solver & Multi-Cycle Burnup

- [x] Implement `2D MOC` coupled with 1D axial transport (`2D/1D`) and core-reflector traverse calculations (`crates/atome-neutronics/src/moc/`) plus header-free `moc_2d_kernels.cu` / `atome_cuda::moc_gpu`.
- [x] Support multi-cycle refueling, assembly shuffling, cooling periods, and `180`-nuclide reference chain (`crates/atome-depletion/src/multicycle.rs`).
- [x] Add verified contracts **`C53`–`C56`** (ray tracking & isotope mass conservation) in `crates/atome-nuclear-kernel/src/{moc_rays,multicycle}.rs` + `rocq/theories/L1_10_MocBurnup.v`.

---

## Track 5 — `N-M30` / `N-M35`: Whole-Plant TH, Core Mechanics & `GPT`/`GLLS`

- [x] `M30` (`v0.8.0`): primary/secondary cooling loops (`plant_loop.rs`), two-phase boiling physics (`two_phase.rs`), and 3D core mechanics feedback (`core_mechanics.rs`).
- [x] `M35` (`v1.0.0`): exact discrete-adjoint `GPT` sensitivities and `GLLS` data assimilation (`crates/atome-neutronics/src/gpt.rs`, `crates/atome-sdk/src/sensitivity.rs`).

---

## Parallel-Work Synchronization Matrix

| Parallel Repo | Blocking? | Hand-Off Point |
| :--- | :---: | :--- |
| `atome-core` | **No** (`dev/0.2.0`) | `C-M20b` (`Xyz3dMesh`) landed and consumed by `atome-pwr` / `atome-htgr`; `0.1.0` publish removes pre-publish CI `[patch.crates-io]` |
| `atome-ndgen` | **No** | `ND-4` native `--no-njoy` (`build-native-mg`, `v8b` `+22.9 pcm` vs NJOY2016 SPX); `< 10 pcm` closure & `MF=32` covariances pending |
| `atome-results` | **No** | All `6` study crates, offline `M25`/`M30`/`M35` runners, `scorecard` (`12/12`), and `9/9` PDFs live-verified; live GPU Gate 3 + external `JEFF-3.3`/`OpenMC` pending |
| `atome-mc` | **No** | Permanently decoupled (zero solver dependency; offline `MC-2` ACE+HDF5, `MC-3` physics/Woodcock, and `MC-4` ICSBEP decks complete) |
