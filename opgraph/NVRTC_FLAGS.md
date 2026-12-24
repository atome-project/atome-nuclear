# NVRTC Floating-Point Flag Hardening Protocol

Documents the NVRTC compilation flags assumed by the Layer 1 rounding theorems (`L1_7_GpuReductions.v`) and the GPU validation protocol required before tightening kernel flags to strict IEEE-754 mode.

---

## 1. Local Kernel Flag Matrix

Only the two production kernels compiled by `opgraph/` from `crates/atome-cuda/kernels/` are tracked here:

| `.cu` Module | Kernels | `__shared__` | `__syncthreads` | Baseline Flag | Target Hardened Flags |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `cmfd_resident.cu` | `27` | `30` | `31` | `--fmad=false` | `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `cram16_batched.cu` | `1` | `0` | `0` | `--fmad=true` | Evaluate `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |

---

## 2. Why Strict Flags Matter for Layer 1 (`L1_7_GpuReductions.v`)

- `--fmad=true` permits NVRTC/PTXAS to contract `a * b + c` into fused multiply-add arbitrarily, breaking bit-for-bit equality with IEEE-754 unfused host mirrors (`-ffp-contract=off`).
- `--ftz=true` (if enabled) flushes subnormal `f32`/`f64` values to zero, violating the exact subnormal addition theorem `b64_plus_rel_error_exact_subnormal` in `L1_7_GpuReductions.v`.
- `--prec-div=false` / `--prec-sqrt=false` trade IEEE-754 correctly-rounded division/sqrt for approximate reciprocals — unacceptable for `cram16_batched.cu` Smith complex division and diagonal matrix inverses.

---

## 3. Hardening Validation Protocol (Requires Live GPU)

1. Pin explicit NVRTC flag strings inside compilation cache keys so strict and relaxed PTX artifacts never collide.
2. Run CPU-host symbolic DAG equivalence (`make opgraph`).
3. Run live GPU parity and dynamic sanitizer checks (`compute-sanitizer --tool memcheck/racecheck/initcheck`).
4. Benchmark before/after timing deltas across target GPU architectures and record Δ wall time and Δ residual norm.
5. Keep explicit `__fma_rn` only where intentional contraction is covered by `spmv_row_fma_depth_d_bound` (`L1_7_GpuReductions.v`).
