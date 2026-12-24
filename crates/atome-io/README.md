# atome-io

Sole IO boundary for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**: filesystem access, `libhdf5` bundle loading, JSON manifests, SHA-256/`TOCTOU` verification, and CPU-vs-GPU parity fixture suites (`oracle`).

Links system `libhdf5` via `pkg-config` (`DOCS_RS` skips C compilation for documentation builds).

## Example

```rust
assert_eq!(atome_io::MAX_MANIFEST_BYTES, 64 * 1024);
assert_eq!(atome_io::MAX_LEGENDRE_ORDER, 16);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-io>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
