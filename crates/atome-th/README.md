# atome-th

Radial MOX fuel-pin `TDMA` conduction, conservative liquid-sodium channel and subchannel thermal-hydraulics, thermal-mechanical expansion feedback, and Anderson-accelerated Picard coupling for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

## Example

```rust
assert!(atome_th::NA_T_MELT_K < atome_th::NA_T_CP_MAX_K);
assert!(atome_th::NA_T_CP_MAX_K < atome_th::NA_T_CRIT_K);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-th>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
