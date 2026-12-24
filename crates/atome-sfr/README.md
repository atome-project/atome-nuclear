# atome-sfr

Sodium-cooled Fast Reactor (`SFR`) family crate for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Provides SFR core specifications, multi-segment axial stacks, liquid-sodium thermal-hydraulic closures, safety-margin evaluators, and rod-worth / S-curve pipelines. Re-exported by `atome-sdk` behind `features = ["sfr"]`.

## Example

```rust
let limits = atome_sfr::SfrSafetyLimits::default();
assert!(limits.min_boiling_margin_k > 0.0);
```

## Documentation & Links

- API reference: <https://docs.rs/atome-sfr>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
