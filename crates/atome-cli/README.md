# atome-cli

Reactor-agnostic inspection CLI for **[`atome-nuclear`](https://github.com/atome-project/atome-nuclear)**.

Provides `info`, `inspect-bundle`, `inspect-core-map`, and optional `check-gpu` (under `--features cuda`) without embedding plant-specific models.

## Example

```rust
use atome_cli::{CliError, Command, parse_args};

fn parse_info() -> Result<Command, CliError> {
    parse_args(&["info".to_owned()])
}
```

## Documentation & Links

- API reference: <https://docs.rs/atome-cli>
- Repository: <https://github.com/atome-project/atome-nuclear>
- MSRV: Rust `1.89` (Edition `2024`)

## Licenses

- Source code: MIT (`LICENSE`)
- Documentation: CC-BY 4.0 (`doc/LICENSE`)
