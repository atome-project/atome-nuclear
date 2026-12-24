# atome-sdk

Reactor-family-agnostic public SDK facade for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Re-exports lower solver crates plus feature-gated reactor families (`features = ["sfr"]`, default enabled) and optional CUDA support (`features = ["cuda"]`). Builds cleanly with `--no-default-features`.

## Example

```rust
let cfg = atome_sdk::EigenRunConfig::default();
assert_eq!(cfg.mode, atome_sdk::atome_neutronics::TransportMode::TransportSp3);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-sdk>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
