# atome-nuclear-kernel

Formally verified pure nuclear physics, transport, depletion, and reactor-control kernels for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Builds on `atome-kernel` (`atome-core`) with `115` Creusot `0.16` proof files (`make creusot`) and `26` Kani symbolic harnesses (`make kani`), covering neutronics (`marshak`, `nodal`, `transport`, `wielandt`, `kinetics`, `damping`, `axial`), depletion/CRAM (`zai`, `bateman`, `cram_ctrl`, `cram_lu`), coupling (`pcqm_ctrl`, `coupling`, `stall`), and thermal-hydraulic closures (`closures`, `channel`, `subchannel`).

## Example

```rust
use atome_nuclear_kernel::zai::{zai_decode_checked, zai_encode_checked};

assert_eq!(zai_encode_checked(92, 238, 0), Some(922_380));
assert_eq!(zai_decode_checked(922_380), Some((92, 238, 0)));
```

## Documentation & Links

- API reference: <https://docs.rs/atome-nuclear-kernel>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
