# atome-depletion

Bateman matrix assembly, sparse complex LU factorization with Smith division, and substepped `CRAM-14`/`CRAM-16` isotopic depletion engine for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Includes `CE/LI` and `LE/QI` CF4 flux coupling, poison substepping, and breeding/burnup metrics.

## Example

```rust
let z = atome_depletion::C64::new(3.0, 4.0);
assert_eq!(z.re, 3.0);
assert_eq!(z.im, 4.0);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-depletion>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
