# atome-cuda

Tier 1 isolated CUDA / `cudarc` GPU backend, header-free C++20 kernel suite, checked launch layer, and SHA-256 NVRTC PTX cache for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

---

## Design & Safety Boundaries

- **CPU-only default build:** All GPU runtime dependencies (`cudarc`, driver, NVRTC, `cuSPARSE`, `cuBLAS`, `CUPTI`) are strictly optional behind `--features cuda`. Default workspace builds remain pure Rust and automatically run all **`19` C++20 `-ffp-contract=off` kernel emulation tests** (`tests/kernel_emulation.rs`) in CI without GPU hardware.
- **Sole GPU `unsafe` boundary:** `atome-cuda` holds a single crate-level `#![allow(unsafe_code)]`; every `unsafe` block carries an explicit `SAFETY:` banner enforced by `scripts/check_rust_style.sh`.
- **Checked launches (`112/112` sites, `80` `KernelSig` descriptors):** Every CUDA launch routes through `launch::CheckedLaunch` (unit-tested to reject any raw `launch_builder` call outside `launch.rs`). `KERNEL_SIGS` is verified 1-to-1 against all `80` `__global__` declarations across the `6` embedded `.cu` files, checking argument types, slice extents, block rules, and grid rules before invoking the driver.
- **Layer 3 `opgraph` & Faial DRF verification:** All **`6/6` live `.cu` files** are compiled directly by the workspace `opgraph/` harness (`make opgraph`) for non-reassociating C++20 ↔ Rust `ExprDag` and branch-trace equivalence (`4` unit + `16` integration + `3` doc tests, `14/14` negative checks), and carry `80` balanced `/*@ ... @*/` Faial DRF pointer annotation blocks checked by `make faial-drf`.

---

## Embedded Header-Free C++20 Kernel Modules (`kernels/*.cu`)

| Module | Kernels | NVRTC `--fmad` Flag | Role |
| :--- | ---: | :--- | :--- |
| `sp3_bsr_kernels.cu` | `43` | `--fmad=true` | Row-major `2x2` BSR & compact `SP3` SpMV, `f32`/`f64` block-Jacobi preconditioning, fused device-resident PCG, 2D lane-batched and `K=4` shared-base sweeps, pin power reconstruction. |
| `cmfd_resident.cu` | `27` | `--fmad=false` | Device-resident `odCMFD` fission, scaling, 1G collapse/aggregation (uniform & variable partition), prolongation, deterministic block partial reductions, and single-CTA / multi-block coarse `BiCGSTAB`. |
| `subchannel_th.cu` | `5` | `--fmad=true` | Wire-wrapped subchannel axial enthalpy marchers (nominal & scaled), per-pin radial `TDMA`/Picard conduction (`3100 K` hold), and per-`(sa, iz)` TH feedback reduction. |
| `atg_int8_kernels.cu` | `3` | `--fmad=false` | Batched & shared-memory tiled signed `INT8 -> i64 -> FP64` Ozaki GEMM (`mma.sync` / `ldexp` rescaling) plus matched FP64 reference GEMM. |
| `cram16_batched.cu` | `1` | `--fmad=true` | Chunked batched 16-pole `CRAM` IPF complex Gaussian elimination with partial pivoting and Smith complex division. |
| `moc_2d_kernels.cu` | `1` | `--fmad=false` | Deterministic 2D MOC cyclic ray-batch attenuation sweep (`moc_sweep_ray_batch_f64`) with void-segment (`tau == 0`) guard and pure-Rust CPU mirror (`moc_gpu.rs`). |

See [`opgraph/NVRTC_FLAGS.md`](https://github.com/atome-project/atome-nuclear/blob/main/opgraph/NVRTC_FLAGS.md) for the strict IEEE-754 flag hardening protocol.

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `cuda` | No | Enables `cudarc`, `CudaRuntime`, `GpuKernelLibrary`, live GPU solver engines (`GpuSp3Solver`, `GpuResidentCmfd`, `GpuBatchedResidentCmfd`, `GpuCram16Engine`, `GpuSubchannelEngine`, `GpuAtgInt8Engine`, `GpuMoc2dEngine`), and `verify_gpu_against_cpu_oracle`. |

---

## Example

```rust
use atome_cuda::{CudaError, MocGpuConfig, cram_chunk_zones, moc_sweep_ray_batch_cpu_ref};

fn check_helpers() -> Result<(), CudaError> {
    let chunk = cram_chunk_zones(16, 128)?;
    assert!((1..=128).contains(&chunk));

    let cfg = MocGpuConfig::default();
    cfg.validate()?;
    let out = moc_sweep_ray_batch_cpu_ref(
        &[0, 1], &[0], &[0.5], &[0.1], &[0.4], &[1.0], 1.0, &[2.0],
    )?;
    assert!(out.psi_out[0] > 1.0 && out.psi_out[0] < 2.0);
    Ok(())
}
```

---

## Verification Commands

```bash
# Default CPU build + all 19 C++20 kernel emulation tests
cargo test -p atome-cuda --locked

# Feature-gated CUDA compilation & lint gate (no GPU required)
make cuda-check

# Live Layer 3 ExprDag equivalence & Faial DRF annotation audit
make opgraph
make faial-drf

# Live GPU dynamic sanitizer (GPU hosts only)
make cuda-sanitize
```

## Documentation & Links

- API reference: <https://docs.rs/atome-cuda>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
