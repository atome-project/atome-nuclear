# NVRTC Floating-Point Flag Hardening Protocol

Documents the NVRTC compilation flags currently passed by `crates/atome-cuda/src/kernels.rs`, the IEEE-754 invariants assumed by the Layer 1 rounding theorems (`atome-core/rocq/theories/L1_7_GpuReductions.v` and `rocq/theories/L1_1b_ChebyshevBounds.v`), and the live-GPU validation protocol required before tightening throughput-oriented kernel modules to strict IEEE-754 mode.

---

## 1. Complete Kernel Flag Matrix (`6/6` `.cu` Modules, `80` `__global__` Kernels)

All six production header-free C++20 `.cu` modules in `crates/atome-cuda/kernels/` (compiled live by `opgraph/` and registered in `atome_cuda::launch::KERNEL_SIGS`) are tracked here:

| `.cu` Module | `__global__` Kernels | `__shared__` | `__syncthreads` | Baseline Flag (`kernels.rs`) | Target Hardened Flags |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `cmfd_resident.cu` | `27` | `30` | `31` | `--fmad=false` | `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `atg_int8_kernels.cu` | `3` | `2` | `2` | `--fmad=false` | `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `moc_2d_kernels.cu` | `1` | `0` | `0` | `--fmad=false` | `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `sp3_bsr_kernels.cu` | `43` | `37` | `14` | `--fmad=true` | Evaluate `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `subchannel_th.cu` | `5` | `4` | `19` | `--fmad=true` | Evaluate `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| `cram16_batched.cu` | `1` | `0` | `0` | `--fmad=true` | Evaluate `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |

---

## 2. Why Strict Flags Matter for Layer 1 Rounding Theorems

- `--fmad=true` permits NVRTC/PTXAS to contract `a * b + c` into fused multiply-add arbitrarily, breaking bit-for-bit equality with IEEE-754 unfused host mirrors (`-ffp-contract=off`). That is why `cmfd_resident.cu`, `atg_int8_kernels.cu`, and `moc_2d_kernels.cu` already pin `--fmad=false` in `crates/atome-cuda/src/kernels.rs`.
- `--ftz=true` (if enabled) flushes subnormal `f32`/`f64` values to zero, violating the exact subnormal addition theorem `b64_plus_rel_error_exact_subnormal` in sibling `atome-core`'s `L1_7_GpuReductions.v`.
- `--prec-div=false` / `--prec-sqrt=false` trade IEEE-754 correctly rounded division and square root for approximate reciprocals — unacceptable for `cram16_batched.cu` Smith complex division, `sp3_bsr_kernels.cu` diagonal `2x2` matrix inverses, and `subchannel_th.cu` MOX `k(T)` / gap closures.

---

## 3. Hardening Validation Protocol (Requires Live GPU)

1. Pin explicit NVRTC flag strings inside `PtxDiskCache::cache_key` so strict and relaxed PTX artifacts never collide.
2. Run CPU-host symbolic DAG equivalence across all `6/6` modules (`make opgraph`).
3. Run live GPU parity and dynamic sanitizer checks (`make cuda-sanitize`: `compute-sanitizer --tool memcheck/racecheck/initcheck`).
4. Benchmark before/after timing deltas across target GPU architectures (`G4`/`A100`/`L4`/`RTX 5090`) and record Δ wall time and Δ residual norm before switching `sp3_bsr_kernels.cu`, `subchannel_th.cu`, and `cram16_batched.cu` to `--fmad=false`.
5. Keep explicit `__fma_rn` only where intentional contraction is covered by `spmv_row_fma_depth_d_bound` (`atome-core`'s `L1_7_GpuReductions.v`).
