# Layer 3 — Symbolic CUDA ↔ Rust Mirror Op-Graph Equivalence

Compiles **all `6/6` live** production CUDA C++20 kernels directly from `../crates/atome-cuda/kernels/` (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`, `atg_int8_kernels.cu`, `sp3_bsr_kernels.cu`, and `moc_2d_kernels.cu`) against a strict non-reassociating C++20 symbolic `ExprDag` scalar (`opgraph::Real64`), checking exact canonical topological DAG equality (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror`) and concrete branch-decision trace parity against pure Rust mirrors across exercised inputs and permuted CTA arrival schedules.

---

## Architecture & Memory/Runtime Design

- **Packed 16-byte `Node` / `Key` + side-table arena (`cpp/expr_dag.h` & `src/lib.rs`):** Both C++20 and Rust store interned DAG nodes and hash-consing keys in exact `16 B` (`align 4`, `static_assert` / `const assert!`-guarded) records `(a: u32, b: u32, c: u32, op: u8)`. Input labels live in a separate `input_labels` side table indexed by `Node.a`, keeping hot node vectors compact (`16 B/node`, zero per-node heap strings), and `DagArena::sexpr_into` serializes canonical topological S-expressions in `O(|DAG|)` time via a flat remap table.
- **Persistent 256-thread `CtaPool` (`cpp/opgraph_harness.cpp`):** Permuted CTA arrival schedules (`launch_pool_permuted` / `launch_pool_permuted_2d`) reuse a persistent 256-thread worker pool gated by `std::barrier<>` start/done fences, eliminating repeated thread creation/join overhead while enforcing strict per-CTA `__syncthreads()` and warp-0 `__shfl_down_sync` isolation.
- **Strict non-reassociation:** Hash-consing keys on exact `(op, a, b, c)` bit patterns with zero commutativity or associativity folding, so operand swaps (`a * b` vs `b * a`) and reordered reductions immediately diverge.

---

## Verified Suite (`make opgraph` — `4` Unit + `16` Integration + `3` Doc Tests)

| Test | Kernel / Scope | Check | Result |
| :--- | :--- | :--- | :--- |
| `opgraph_cram16_matches_unmodified_cu` | `cram16_batched.cu` (`cram16_batched_ipf_f64`) | 2-zone × 3-row × 8-pole complex IPF Gaussian elimination + branch trace | ✅ **6/6** output DAGs + trace bit-identical |
| `opgraph_cram16_all_branches_and_trace_match` | `cram16_batched.cu` (`cram16_branches` fixture) | Covers zero-skip, partial-pivot swap, both sides of `dev_cmag_safe`/`dev_cdiv_smith`, and `clamp_neg` | ✅ **3/3** DAGs + full trace (`<T/<F/=T/=F/>T/>F/GT/GF`) identical |
| `opgraph_cmfd_fission_and_scale_match_unmodified_cu` | `cmfd_resident.cu` (`cmfd_fission_f64`, `cmfd_scale_copy_f64`, `cmfd_scale_f64`) | 4 cells × 2 groups fission + scale kernels | ✅ **24/24** output DAGs bit-identical |
| `opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3` | `cmfd_resident.cu` (`coarse_dot3_last_block`) | All `4! = 24` `S_4` (`grid=4`) + `16` `grid=6` CTA arrival permutations vs `blocked_dot3` mirror | ✅ **40/40** schedules identical |
| `opgraph_subchannel_th_matches_unmodified_cu` | `subchannel_th.cu` (`dev_mox_k_fast`, `dev_clad_k`, `dev_ross_stoute_h_gap_fast`) | Fresh MOX `k(T)`, irradiated MOX `k(T)`, `T > 3100 K` clamp, clad `k(T)`, Ross-Stoute gap conductance + branch trace | ✅ **5/5** closure DAGs (`exp`/`pow`/`atan`) + trace bit-identical |
| `opgraph_atg_fp64_gemm_matches_unmodified_cu` | `atg_int8_kernels.cu` (`atg_fp64_gemm_batched_ref`) | Batched FP64 reference GEMM: `C[b][r][c] = sum_p A[b][r][p] * B[b][c][p]` (1×2×2×3) + branch trace | ✅ **4/4** output DAGs + trace bit-identical |
| `opgraph_atg_ozaki_batched_and_tiled_match_unmodified_cu` | `atg_int8_kernels.cu` (`atg_ozaki_gemm_batched_s8_f64`, `atg_ozaki_gemm_tiled_s8_f64`) | Batched + shared-memory tiled signed INT8 → `i64` → FP64 Ozaki GEMM (1×2×2×2, `n_slices=3`, `Op::Ldexp`) + `max_acc_out` | ✅ **4/4 + 4/4** DAGs + `max_acc_out` identical |
| `opgraph_sp3_vec_axpy_matches_unmodified_cu` | `sp3_bsr_kernels.cu` (`sp3_vec_axpy_f64`) | Vector AXPY: `y[i] += alpha * x[i]` (n=4) + branch trace | ✅ **4/4** output DAGs + trace bit-identical |
| `opgraph_sp3_bsr2x2_spmv_matches_unmodified_cu` | `sp3_bsr_kernels.cu` (`sp3_bsr2x2_spmv_f64`) | BSR 2×2 SpMV: 2 cells × 2 blocks/row, exact summation order + branch trace | ✅ **4/4** output DAGs + trace bit-identical |
| `opgraph_sp3_extended_kernels_and_branches_match_unmodified_cu` | `sp3_bsr_kernels.cu` (`sp3_compact_spmv_f64`, `sp3_extract_diag_inv_f64`, `sp3_group_scatter_rhs_f64`, `sp3_reconstruct_pins_f64`) | Compact `SP3` SpMV, invertible + singular diagonal inverse, non-zero + zero scatter RHS, 3-pin + 0-pin SA reconstruction + branch trace | ✅ **15/15** DAGs + trace (`>T/<T/!T/!F`) identical |
| `opgraph_sp3_pcg_pipeline_matches_unmodified_cu` | `sp3_bsr_kernels.cu` (`sp3_pcg_init_res_precond_f64_f64`, `sp3_pcg_init_scalars_tol_f64`, `sp3_bsr2x2_spmv_and_dot_dev_f64`, `sp3_pcg_finalize_alpha_f64`, `sp3_pcg_xr_precond_dots_beta_f64_f64`, `sp3_pcg_finalize_beta_f64`, `sp3_pcg_finalize_beta_devtol_f64`, `sp3_pcg_update_p_dev_f64`) | Fused PCG init/finalize/update pipeline: `cold_start=1` & `0`, `running`/`converged`/`breakdown` ticketed reduction branches (`grid=2`) + branch trace | ✅ **114/114** DAGs + trace bit-identical |
| `opgraph_sp3_bsr2x2_spmv_dot_alpha_permuted_schedule_matches_cu` | `sp3_bsr_kernels.cu` (`sp3_bsr2x2_spmv_dot_alpha_f64`) | All `4! = 24` `S_4` CTA arrival permutations on a 4-block 772-cell mesh (ticket reset verified) | ✅ **24/24** schedules + **13/13** DAGs identical |
| `opgraph_sp3_lanes_match_unmodified_cu` | `sp3_bsr_kernels.cu` (`sp3_bsr2x2_spmv_dot_alpha_lanes_f64`, `sp3_pcg_update_p_lanes_f64`, `sp3_group_scatter_rhs_lanes_f64`, `sp3_copy_lanes_f64`, `sp3_update_phi0_group_lanes_f64`, `sp3_compact_spmv_dot_alpha_lanes_f64`) | 2D grid (`gridDim.y = 3`, `lane_on = [1, 0, 1]`), interleaved 2D ticketed schedules, disabled-lane sentinel isolation | ✅ **144/144** DAGs + disabled-lane skip identical |
| `opgraph_moc_2d_sweep_matches_unmodified_cu` | `moc_2d_kernels.cu` (`moc_sweep_ray_batch_f64`) | 2-ray × 3-segment CSR 2D MOC sweep exercising both attenuating (`tau > 0`, `>T`) and void (`tau == 0`, `>F`) segments + branch trace | ✅ **5/5** DAGs + (`>T`/`>F`) trace bit-identical |
| `opgraph_extra_ops_fma_max_min_assign_match_cpp` | All 16 `Op` variants + `*=`/`/=` | `fma`, `max`, `min`, `ldexp`, `*=`, `/=` C++ ↔ Rust parity | ✅ Exact match |
| `opgraph_negative_mutations_are_caught` | Toy + live `.cu` + branch-trace negative mutations | `3/3` toy `expr_dag` checks, `10/10` live mirror-vs-`.cu` mutations (`cmfd_scale`, `cmfd_fission`, `coarse_dot3_last_block`, `subchannel_th`, `atg_ozaki`, `sp3_bsr2x2_spmv`, `sp3_pcg_update_p_dev`, `sp3_pcg_xr_precond_dots_beta`, `sp3_bsr2x2_spmv_dot_alpha` reversed block order, `moc_2d_kernels` swapped `delta_psi * weight`), plus branch-trace divergence check | ✅ **14/14** caught |
| `shared_global_arena_works_across_threads` (unit) | Shared global `DagArena` | Multi-threaded recording matching C++ `std::mutex` | ✅ Green |
| `real64_comparisons_match_values` (unit) | `PartialEq`/`PartialOrd` on `Real64` | Value comparisons against `Real64` and `f64` | ✅ Green |
| `branch_trace_records_all_comparison_tags` (unit) | `DagArena::branch_trace` | All 6 comparison tags (`=`, `!`, `<`, `L`, `>`, `G`) record exact `T`/`F` outcomes | ✅ Green |
| `ldexp_f64_exact_powers_of_two` (unit) | `ldexp_f64` | Exact IEEE-754 power-of-two scaling incl. `exp = 1030` on `1/127^2` | ✅ Green |

> **Input-Dependent Branching Limitation:** Both C++ `opgraph::Real64` and Rust `Real64` evaluate comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) on their concrete `.val` field. Consequently, DAG equivalence certifies the **specific branch paths exercised by the test inputs** (e.g., `cdiv_smith`, `cmag_safe`, and `tau > 0` branches) — it is not universally quantified over all possible inputs.

> **Flocq AST Emitter TCB (`export_opgraph_flocq` → `rocq/theories/OpgraphFlocqAst.v`):**
> `src/bin/export_opgraph_flocq.rs` is an **unverified Rust AST emitter** inside the TCB for the `ExprDag`-to-Rocq link. Its provenance is protected by a pure-Rust FIPS-180-4 SHA-256 drift gate (`make export-opgraph-flocq-check`), exact IEEE-754 dyadic constant encoding rendered in Rocq as `F2R (Float radix2 m k)` (never decimal strings), and an explicit structural contract distinguishing single-rounding `EFma` (`rnd64 (a * b + c)`) from unfused `EAdd (EMul a b) c` (`rnd64 (rnd64 (a * b) + c)`). Over those emitted ASTs, Rocq/Flocq proves properties under **both** `eval_b64` (`Binary.Bplus`/`Bmult`/`Bfma`/etc. IEEE-754 binary64 semantics) and `eval_rnd` (`round radix2 (FLT_exp (-1074) 53) ZnearestE` real-valued rounding semantics), as well as `eval_real` — it does **not** verify Rust (`rustc`/LLVM) or CUDA (`NVRTC`/`PTXAS`) compiler lowering.

---

## Files

| Path | Role |
| :--- | :--- |
| `cpp/expr_dag.h` | Thread-safe hash-consing `DagArena` (`16 B` packed `Node`/`Key` + `input_labels` side table) & `opgraph::Real64` (`16` ops incl. `Op::Ldexp`, `O(|DAG|)` topological `sexpr_into`, zero reassociation) |
| `cpp/opgraph_harness.cpp` | Minimal host CUDA shim (`f32 = float`) + persistent 256-thread `CtaPool` & 1D/2D `launch_serial_2d` / `launch_pool_permuted_2d` drivers `#include`-ing all `6/6` live `crates/atome-cuda/kernels/*.cu` |
| `../crates/atome-cuda/kernels/` | Live production header-free CUDA C++20 kernels (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`, `atg_int8_kernels.cu`, `sp3_bsr_kernels.cu`, `moc_2d_kernels.cu`) |
| `src/lib.rs` | Shared Rust `ExprDag` (`16 B` `Node`/`Key`, `16` ops, `*=`, `/=`, `PartialEq`/`PartialOrd`, zero panics) + exact kernel mirrors |
| `tests/opgraph_equiv.rs` | Compiles C++20 harness (`-Werror`), compares canonical DAGs, validates `40 + 24` perms, extra ops & `14/14` negative checks (`3/3` toy + `10/10` live `.cu` + branch-trace) |
| [`NVRTC_FLAGS.md`](NVRTC_FLAGS.md) | NVRTC strict floating-point flag specification across all `6` `.cu` modules & live-GPU validation protocol |

## Usage

```bash
make opgraph
# or directly:
cargo test --manifest-path opgraph/Cargo.toml -- --nocapture
```
