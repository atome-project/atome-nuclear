# atome-cuda

Isolated CUDA / `cudarc` GPU backend and NVRTC PTX cache for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

All GPU runtime dependencies (`cudarc`) are strictly optional behind `--features cuda`, keeping default builds pure Rust and CPU-testable (including the `19` C++20 `-ffp-contract=off` kernel emulation tests in `tests/kernel_emulation.rs`). Enforces `111/111` `CheckedLaunch` descriptors across 5 embedded `.cu` kernel files.

## Example

```rust
use atome_cuda::{CudaError, cram_chunk_zones};

fn chunk() -> Result<usize, CudaError> {
    cram_chunk_zones(16, 128)
}
```

## Documentation & Links

- API reference: <https://docs.rs/atome-cuda>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
