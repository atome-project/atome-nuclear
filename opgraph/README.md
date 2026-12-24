# Layer 3 — Symbolic CUDA ↔ Rust Mirror Op-Graph Equivalence

Compiles live production CUDA kernels (`../crates/atome-cuda/kernels/cram16_batched.cu`, `../crates/atome-cuda/kernels/cmfd_resident.cu`, and `../crates/atome-cuda/kernels/subchannel_th.cu`) against a strict non-reassociating C++20 symbolic `ExprDag` scalar (`opgraph::Real64`), checking exact canonical topological DAG equality (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror`) and concrete branch-decision trace parity against pure Rust mirrors across exercised inputs and permuted CTA arrival schedules.

---

## Verified Suite (`make opgraph` — `3` Unit + `7` Integration Tests)

| Test | Kernel / Scope | Check | Result |
| :--- | :--- | :--- | :--- |
| `opgraph_cram16_matches_unmodified_cu` | `cram16_batched.cu` (`cram16_batched_ipf_f64`) | 2-zone × 3-row × 8-pole complex IPF Gaussian elimination + branch trace | ✅ **6/6** output DAGs + trace bit-identical |
| `opgraph_cram16_all_branches_and_trace_match` | `cram16_batched.cu` (`cram16_branches` fixture) | Covers zero-skip, partial-pivot swap, both sides of `dev_cmag_safe`/`dev_cdiv_smith`, and `clamp_neg` | ✅ **3/3** DAGs + full trace (`<T/<F/=T/=F/>T/>F/GT/GF`) identical |
| `opgraph_cmfd_fission_and_scale_match_unmodified_cu` | `cmfd_resident.cu` (`cmfd_fission_f64`, `cmfd_scale_copy_f64`, `cmfd_scale_f64`) | 4 cells × 2 groups fission + scale kernels | ✅ **24/24** output DAGs bit-identical |
| `opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3` | `cmfd_resident.cu` (`coarse_dot3_last_block`) | All `4! = 24` `S_4` (`grid=4`) + `16` `grid=6` CTA arrival permutations vs `blocked_dot3` mirror | ✅ **40/40** schedules identical |
| `opgraph_subchannel_th_matches_unmodified_cu` | `subchannel_th.cu` (`dev_mox_k_fast`, `dev_clad_k`, `dev_ross_stoute_h_gap_fast`) | Fresh MOX `k(T)`, irradiated MOX `k(T)`, `T > 3100 K` clamp, clad `k(T)`, Ross-Stoute gap conductance + branch trace | ✅ **5/5** closure DAGs (`exp`/`pow`/`atan`) + trace bit-identical |
| `opgraph_extra_ops_fma_max_min_assign_match_cpp` | All 15 `Op` variants + `*=`/`/=` | `fma`, `max`, `min`, `*=`, `/=` C++ ↔ Rust parity | ✅ Exact match |
| `opgraph_negative_mutations_are_caught` | Toy + live `.cu` + branch-trace negative mutations | `3/3` toy `expr_dag` checks, `4/4` live mirror-vs-`.cu` mutations (`cmfd_scale`, `cmfd_fission`, `coarse_dot3_last_block`, `subchannel_th`), plus branch-trace divergence check | ✅ **8/8** caught |
| `shared_global_arena_works_across_threads` (unit) | Shared global `DagArena` | Multi-threaded recording matching C++ `std::mutex` | ✅ Green |
| `real64_comparisons_match_values` (unit) | `PartialEq`/`PartialOrd` on `Real64` | Value comparisons against `Real64` and `f64` | ✅ Green |
| `branch_trace_records_all_comparison_tags` (unit) | `DagArena::branch_trace` | All 6 comparison tags (`=`, `!`, `<`, `L`, `>`, `G`) record exact `T`/`F` outcomes | ✅ Green |

> **Input-Dependent Branching Limitation:** Both C++ `opgraph::Real64` and Rust `Real64` evaluate comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) on their concrete `.val` field. Consequently, DAG equivalence certifies the **specific branch paths exercised by the test inputs** (e.g., `cdiv_smith` / `cmag_safe` branches) — it is not universally quantified over all possible inputs.

---

## Files

| Path | Role |
| :--- | :--- |
| `cpp/expr_dag.h` | Thread-safe hash-consing `DagArena` & `opgraph::Real64` (`15` ops, `O(|DAG|)` topological serializer, zero reassociation) |
| `cpp/opgraph_harness.cpp` | Minimal host CUDA shim + `launch_pool_permuted` driver `#include`-ing live `crates/atome-cuda/kernels/*.cu` |
| `../crates/atome-cuda/kernels/` | Live production CUDA C++20 kernels (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`) |
| `src/lib.rs` | Shared Rust `ExprDag` (`15` ops, `*=`, `/=`, `PartialEq`/`PartialOrd`, zero panics) + exact kernel mirrors |
| `tests/opgraph_equiv.rs` | Compiles C++20 harness (`-Werror`), compares canonical DAGs, validates `40` perms, extra ops & `8/8` negative mutations |
| [`NVRTC_FLAGS.md`](NVRTC_FLAGS.md) | NVRTC strict floating-point flag specification & live-GPU validation protocol |

## Usage

```bash
make opgraph
# or directly:
cargo test --manifest-path opgraph/Cargo.toml -- --nocapture
```
