# Machine-Checked Layer 1 ↔ Layer 2 ↔ Layer 3 Bridge Map (`atome-nuclear`)

Maps **all `73/73` audited Layer 1 Rocq headline theorems** (verified against `scripts/check_rocq_assumptions.sh`, `rocq/theories/*.v`, and live Rust/CUDA/opgraph harnesses by `scripts/check_bridge_map.sh`) to their production artifacts in `atome-nuclear`.

> **Semantic seam status:** Semi-automated (bit-exact `scripts/export_mox_k` certificate + `opgraph/src/bin/export_opgraph_flocq.rs` `ExprDag`-to-Flocq AST generator + CI-checked `73/73` bijection + bounded `Kani` harnesses + live `opgraph` symbolic DAG equivalence). Automated `Real`-to-`f64` refinement from Rocq to Rust/CUDA is out of scope.

---

## 1. Complete 73-Theorem Layer 1 → Domain → Layer 2 / Layer 3 Map

| Layer 1 Rocq Theorem | Module | Target Artifact (`atome-nuclear`) | Key Hypothesis / Caveat |
| :--- | :--- | :--- | :--- |
| `mox_k_coeffs_panel_count` | `rocq/theories/MoxKCoeffs.v` | `scripts/export_mox_k/src/main.rs` (`--check`) | `64` uniform panels on `[298.15, 3100.0]` K |
| `mox_k_coeffs_all_len10` | `rocq/theories/MoxKCoeffs.v` | `scripts/export_mox_k/src/main.rs` (`--check`) | Degree `9` (`10` IEEE-754 dyadic coeffs/panel) |
| `clenshaw_deg9_eq_chebyshev_sum` | `rocq/theories/L1_1a_ChebyshevBase.v` | `crates/atome-th/src/pin.rs` | Exact real algebraic equivalence |
| `eval_panel_horner_eq_clenshaw` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-th/src/pin.rs` | Exact algebraic equivalence |
| `chebyshev_mox_k_f64_eval_error` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-th/src/pin.rs` | Unconditional `error_N_FLT` (`<= 5500*u64`, `<= 1e-12`) |
| `mox_k_all_panels_sum_abs_le_10` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `scripts/export_mox_k/src/main.rs` | Uses `coq-interval` kernel primitives |
| `mox_k_analytic_lower_bound` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-nuclear-kernel/src/closures.rs` | Uses `coq-interval` kernel primitives |
| `chebyshev_mox_k_approx_error_1e12` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `scripts/export_mox_k/src/main.rs` | Uses `coq-interval` kernel primitives |
| `chebyshev_mox_k_total_within_1e8K` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-th/src/pin.rs` | Uses `coq-interval` kernel primitives |
| `chebyshev_mox_k_end_to_end_within_1e8K` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-cuda/kernels/subchannel_th.cu` | Nominal fresh MOX (`x=0.02, p=0.05, bu=0`), first-order `delta_T` proxy |
| `cheb_T_lipschitz_deg9` | `rocq/theories/L1_1a_ChebyshevBase.v` | `crates/atome-th/src/pin.rs` | `k^2 * |u1 - u2|` via `MVT_cor2` |
| `chebyshev_mox_k_end_to_end_with_u_err_within_1e8K` | `rocq/theories/L1_1b_ChebyshevBounds.v` | `crates/atome-cuda/kernels/subchannel_th.cu` | Nominal fresh MOX incl. `|u_f - u_map| <= 16*u64` |
| `zai_encode_bounds` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Constructive over `Z`, `0 <= ZAI <= 1,183,009` (`C1`) |
| `zai_encode_valid_physical` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Valid `(Z, A, M)` encodes to `valid_physical_zai` |
| `zai_decode_encode_roundtrip` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Left inverse `decode(encode(z, a, m)) = (z, a, m)` |
| `zai_encode_decode_roundtrip` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Right inverse `encode(decode(zai)) = zai` |
| `zai_encode_injective` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Distinct valid `(Z, A, M)` yield distinct keys |
| `zai_physical_lfp_disjoint` | `rocq/theories/L1_2_ZaiCodec.v` | `crates/atome-nuclear-kernel/src/zai.rs` | Physical keys disjoint from `[9_900_000, 9_909_999]` |
| `clamp_nonneg_ge_zero` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | Entrywise `clamp_nonneg x >= 0` (`C9`) |
| `clamp_loss_ge_zero` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | Non-negative loss `clamp_loss x >= 0` |
| `clamp_exact_accounting` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | Exact `clamp_nonneg x - clamp_loss x = x` |
| `clamp_idempotent` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | `clamp_nonneg (clamp_nonneg x) = clamp_nonneg x` |
| `clamp_list_all_nonneg` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | Vector clamping preserves `>= 0` on all nuclides |
| `clamp_list_exact_conservation` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | `sum(clamp) - sum(loss) = sum(x)` |
| `clamp_list_sum_monotone_bound` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | `sum(x) <= sum(clamp(x))` |
| `clamp_nonneg_f64_exact` | `rocq/theories/L1_3_Bateman.v` | `crates/atome-nuclear-kernel/src/bateman.rs` | Flocq `FLT_exp (-1074) 53` format preservation |
| `cram_half_order_spec` | `rocq/theories/L1_4_CramCtrl.v` | `crates/atome-nuclear-kernel/src/cram_ctrl.rs` | Closed over `nat`; exact pole-pair count for `K in {14, 16}` (`C10`) |
| `cram_total_solves_pos` | `rocq/theories/L1_4_CramCtrl.v` | `crates/atome-nuclear-kernel/src/cram_ctrl.rs` | Closed over `nat`; `m_sub * half_order >= 1` (`C10`) |
| `cram_substep_pos` | `rocq/theories/L1_4_CramCtrl.v` | `crates/atome-nuclear-kernel/src/cram_ctrl.rs` | `dt > 0, m_sub >= 1 => h = dt / m_sub > 0` in `R` |
| `cram_substep_reconstruct` | `rocq/theories/L1_4_CramCtrl.v` | `crates/atome-nuclear-kernel/src/cram_ctrl.rs` | Exact macro-step reconstruction `m_sub * h = dt` in `R` |
| `damping_level_next_bounds` | `rocq/theories/L1_5_Damping.v` | `crates/atome-nuclear-kernel/src/damping.rs` | Closed over `nat`; keeps `level in 0..=3` (`C28`) |
| `damping_calm_3_restores_zero` | `rocq/theories/L1_5_Damping.v` | `crates/atome-nuclear-kernel/src/damping.rs` | Closed over `nat`; 3 calm cycles restore `level = 0` (`C28`) |
| `damping_omega_step_exact` | `rocq/theories/L1_5_Damping.v` | `crates/atome-nuclear-kernel/src/damping.rs` | Exact match with `max(w/2, 1/8)` / `min(2w, 1)` and `w = 1 <-> level = 0` |
| `damping_omega_b64_exact` | `rocq/theories/L1_5_Damping.v` | `crates/atome-nuclear-kernel/src/damping.rs` | Flocq `FLT_exp (-1074) 53` exact power-of-two representation |
| `progress_best_cycle_le` | `rocq/theories/L1_6_Stall.v` | `crates/atome-nuclear-kernel/src/stall.rs` | Closed over `nat`; maintains `best_cycle <= cycle` (`C32`) |
| `no_progress_latency_exact` | `rocq/theories/L1_6_Stall.v` | `crates/atome-nuclear-kernel/src/stall.rs` | Closed over `nat`; `cycle - best >= window <-> best + window <= cycle` |
| `picard_stop_below_sound` | `rocq/theories/L1_6_Stall.v` | `crates/atome-nuclear-kernel/src/stall.rs` | Stops below `tol`; never stops shrinking or above-floor iterates (`C32`) |
| `picard_round_off_floor_nonneg` | `rocq/theories/L1_6_Stall.v` | `crates/atome-nuclear-kernel/src/stall.rs` | Non-negative TDMA floor for all `eps >= 0` |
| `pcqm_eta_denom_pos` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | `max(eta_psi, 1e-8) >= 1e-8 > 0` (`C14`) |
| `pcqm_accept_next_dt_in_bounds` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | Accepted step clamped inside `[dt_min, dt_max]` (`> 0`) |
| `pcqm_halve_strictly_decreases` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | `0 < 0.5 * dt_shape < dt_shape` |
| `pcqm_halve_terminates_below_min` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | Archimedean finite termination `exists k, dt * (1/2)^k < dt_min` |
| `bdf2_coeffs_consistency_and_signs` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | `a0 > 1, a1 < -1, a2 > 0, a0 + a1 + a2 = 0` on `0 < r <= 2` |
| `bdf2_exact_on_quadratics` | `rocq/theories/L1_7_PcqmCtrl.v` | `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` | Exact derivative on arbitrary quadratics `c0 + c1*t + c2*t^2` |
| `axial_zone_layers_exact_sum` | `rocq/theories/L1_8_Axial.v` | `crates/atome-nuclear-kernel/src/axial.rs` | Closed over `nat`; 5-zone layer counts sum to `n` (`C25`) |
| `axial_zone_layers_all_pos_and_sym` | `rocq/theories/L1_8_Axial.v` | `crates/atome-nuclear-kernel/src/axial.rs` | Closed over `nat`; every zone `>= 1` and symmetric (`lp=up`, `lab=uab`) |
| `axial_zone_layers_proportional_bounds` | `rocq/theories/L1_8_Axial.v` | `crates/atome-nuclear-kernel/src/axial.rs` | Closed over `nat`; matches `20/30/100/30/20` cm share within `1` layer |
| `axial_zone_layers_uniform_mult20` | `rocq/theories/L1_8_Axial.v` | `crates/atome-nuclear-kernel/src/axial.rs` | Closed over `nat`; exact `2:3:10:3:2` uniform split when `n = 20*k` |
| `water_subcooled_density_pos` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | Subcooled `IAPWS-IF97` density strictly positive on domain (`C50`) |
| `water_enthalpy_strictly_increasing` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | Positive `cp` implies strictly monotone enthalpy `h(T)` (`C50`) |
| `helium_ideal_density_pos` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | Helium gas density strictly positive for `P > 0, T > 0` (`C50`) |
| `salt_flibe_density_pos_and_decreasing` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | `FLiBe` linear density positive and strictly decreasing (`C50`) |
| `salt_nafzrf4_density_pos_and_decreasing` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | `NaF-ZrF4` linear density positive and strictly decreasing (`C50`) |
| `salt_arrhenius_viscosity_pos` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | Arrhenius molten-salt viscosity strictly positive (`C50`) |
| `lead_density_pos_and_decreasing` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/coolant_eos.rs` | Liquid-lead linear density positive and strictly decreasing (`C50`) |
| `adf_ratio_bounds_and_identity` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/m20_contracts.rs` | `ADF` ratio bounded in `[f_min/f_max, f_max/f_min]`; unit identity (`C51`) |
| `boron_bracket_midpoint_preserves` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/m20_contracts.rs` | Bisection midpoint preserves sign-change bracket invariant (`C52`) |
| `boron_bracket_halving_terminates` | `rocq/theories/L1_9_WaterSaltEos.v` | `crates/atome-nuclear-kernel/src/m20_contracts.rs` | Archimedean finite termination of boron bracket halving (`C52`) |
| `moc_cyclic_spacing_pos_and_le` | `rocq/theories/L1_10_MocBurnup.v` | `crates/atome-nuclear-kernel/src/moc_rays.rs` | Adjusted cyclic MOC ray spacing `0 < d_eff <= d_req` (`C53`) |
| `moc_attenuation_factor_bounds` | `rocq/theories/L1_10_MocBurnup.v` | `crates/atome-nuclear-kernel/src/moc_rays.rs` | Attenuation `1 - exp(-tau) in [0, 1)` for `tau >= 0` (`C54`) |
| `moc_flux_update_nonneg` | `rocq/theories/L1_10_MocBurnup.v` | `crates/atome-nuclear-kernel/src/moc_rays.rs` | Track angular flux update preserves non-negativity (`C54`) |
| `shuffle_map_bijection_count_eq` | `rocq/theories/L1_10_MocBurnup.v` | `crates/atome-nuclear-kernel/src/multicycle.rs` | Closed over `nat`; assembly shuffle map preserves slot counts (`C55`) |
| `cooling_decay_nucleon_conservation` | `rocq/theories/L1_10_MocBurnup.v` | `crates/atome-nuclear-kernel/src/multicycle.rs` | Pure decay conserves total nucleon number across chain (`C56`) |
| `carlvik_sigma_e_bounds` | `rocq/theories/L1_12_SelfShielding.v` | `crates/atome-nuclear-kernel/src/self_shielding.rs` | Carlvik (1967) escape XS strictly positive and bounded by `1.5*(1-c)/l` (`C59`) |
| `subgroup_eff_2_bounds` | `rocq/theories/L1_12_SelfShielding.v` | `crates/atome-nuclear-kernel/src/self_shielding.rs` | Two-band subgroup effective XS lies in `[s1, s2]` (`C60`) |
| `subgroup_eff_2_monotone_s0` | `rocq/theories/L1_12_SelfShielding.v` | `crates/atome-nuclear-kernel/src/self_shielding.rs` | Two-band subgroup effective XS monotone in background `sigma0` (`C60`) |
| `sph_clamp_bounds_pos` | `rocq/theories/L1_12_SelfShielding.v` | `crates/atome-nuclear-kernel/src/self_shielding.rs` | SPH equivalence clamping preserves positivity and `[mu_min, mu_max]` (`C61`) |
| `opgraph_flocq_ast_count` | `rocq/theories/OpgraphFlocqAst.v` | `opgraph/src/bin/export_opgraph_flocq.rs` (`--check`) | Exactly `6` exported live `ExprDag` kernel ASTs (SHA-256 checked) |
| `opgraph_all_consts_binary64_format` | `rocq/theories/OpgraphFlocqAst.v` | `opgraph/src/bin/export_opgraph_flocq.rs` | Every constant in all `6` ASTs satisfies Flocq `FLT_exp (-1074) 53` |
| `opgraph_sp3_axpy_real_eq` | `rocq/theories/OpgraphFlocqAst.v` | `crates/atome-cuda/kernels/sp3_bsr_kernels.cu` | Exact `eval_real` equivalence for `sp3_vec_axpy_f64` (`y0 + alpha * x0`) |
| `opgraph_clad_k_real_pos` | `rocq/theories/OpgraphFlocqAst.v` | `crates/atome-cuda/kernels/subchannel_th.cu` | 316Ti clad conductivity `> 0` for all `t_k >= 273.15 K` |
| `opgraph_sp3_axpy_rnd_format` | `rocq/theories/OpgraphFlocqAst.v` | `crates/atome-cuda/kernels/sp3_bsr_kernels.cu` | `eval_rnd` result lies in Flocq `FLT_exp (-1074) 53` under `ZnearestE` |
| `opgraph_clad_k_rnd_format` | `rocq/theories/OpgraphFlocqAst.v` | `crates/atome-cuda/kernels/subchannel_th.cu` | `eval_rnd` result lies in Flocq `FLT_exp (-1074) 53` under `ZnearestE` |

---

## 2. Layer 2 & Layer 3 Targets

| Layer Obligation | File | Proof / Test Mechanism |
| :--- | :--- | :--- |
| **In-Kernel & Data Contracts** | `crates/atome-nuclear-kernel/src/` & `crates/atome-data/` | Creusot (`140` proofs, `0` `#[trusted]`) + `37 + 2 = 39` Kani harnesses (+ `11` in `atome-continuous-mc`) |
| **Host Controller Typestate & Panic Freedom** | `layer2_rust/host_audit/src/lib.rs` | Creusot (`24` proofs; `drive_to_termination`) + `3` Kani harnesses (`check_cmfd_cycle_terminates`, `check_batched_lane_offset_bounds`, `check_within_group_storage_no_panic`) |
| **Live CUDA `ExprDag` & Branch-Trace Equivalence** | `opgraph/tests/opgraph_equiv.rs` | Compiles all **6/6** live `crates/atome-cuda/kernels/{cmfd_resident,cram16_batched,subchannel_th,atg_int8_kernels,sp3_bsr_kernels,moc_2d_kernels}.cu` (`-ffp-contract=off -Wall -Wextra -Werror`, `16` ops incl. `Op::Ldexp`, packed `16 B` `Node`/`Key` arena + `CtaPool`), `4` unit + `16` integration + `3` doc tests incl. `opgraph_moc_2d_sweep_matches_unmodified_cu` (`5/5` DAGs + `>T`/`>F` branch trace), `opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3` (`40` perms), `opgraph_cram16_all_branches_and_trace_match`, `opgraph_subchannel_th_matches_unmodified_cu` (`5/5` closure DAGs incl. `exp`/`pow`/`atan` + branch trace), `opgraph_atg_ozaki_batched_and_tiled_match_unmodified_cu` (`4/4 + 4/4` batched/tiled Ozaki + `max_acc_out`), `opgraph_sp3_extended_kernels_and_branches_match_unmodified_cu` (`15/15` DAGs + trace), `opgraph_sp3_pcg_pipeline_matches_unmodified_cu` (`8` fused PCG kernels, `114/114` DAGs + trace), `opgraph_sp3_bsr2x2_spmv_dot_alpha_permuted_schedule_matches_cu` (`24/24` `S_4` perms + `13/13` DAGs), `opgraph_sp3_lanes_match_unmodified_cu` (`6` 2D lane-batched kernels, `144/144` DAGs), **`14/14`** negative checks (`3/3` toy + `10/10` live `.cu` mutations + branch-trace divergence) caught, [`opgraph/NVRTC_FLAGS.md`](../opgraph/NVRTC_FLAGS.md) |
| **CUDA Launch Safety & Static DRF Annotations** | `crates/atome-cuda/src/launch.rs` & `scripts/check_faial_drf.sh` | **`112/112`** `CheckedLaunch` sites (`0` raw `launch_builder` outside `launch.rs`), **`80`** `KernelSig` descriptors matching all `80` `__global__` kernels across **`6/6`** header-free `.cu` files, **`80`** balanced `/*@ ... @*/` Faial DRF blocks (`make faial-drf`) |
