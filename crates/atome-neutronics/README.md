# atome-neutronics

Multi-group `SP3`/`P1` finite-volume neutronics, Trigonal-Z `NEM`, `DGFEM` `S_N` transport, Bondarenko `XS` evaluation, eigenvalue (`odCMFD`, Wielandt, Krylov–Schur), exact discrete adjoint, `PCQM` transients, and `ATG` tensor/Ozaki compression for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Example

```rust
let (q, rel_err) = atome_neutronics::quantize_dyadic(&[1.0, 0.5], 16);
assert_eq!(q, vec![1.0, 0.5]);
assert!(rel_err <= 1e-12);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-neutronics>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
