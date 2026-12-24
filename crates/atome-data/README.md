# atome-data

Pure, zero-IO flat `FP64` `SoA`/CSR domain structs and `NuclearDataBundle` schema validation for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Includes `f64_order_key`, `CsrMatrixF64`, symmetric `2x2` `Bsr2x2MatrixF64`, `MacroXsField`, `ThField`, `CoreMap`, `core_regions`, and `GpuBufferLayout`. Verified with `2` Kani harnesses (`make kani`).

## Example

```rust
use atome_data::f64_order_key;

assert!(f64_order_key(-1.0) < f64_order_key(0.0));
assert_eq!(f64_order_key(-0.0), f64_order_key(0.0));
```

## Documentation & Links

- API reference: <https://docs.rs/atome-data>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
