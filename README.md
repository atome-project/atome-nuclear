# atome-nuclear

**`atome-nuclear`** is the nuclear reactor physics engine of the **[Atome Project](https://github.com/atome-project)**.

It builds directly on the physics-agnostic verified foundation in [`atome-core`](https://github.com/atome-project/atome-core) (`atome-kernel`, `atome-mesh`, `atome-uq`, `atome-viz`) and follows a **3-tier Rust and CUDA architecture**:

1. **Tier 1 — Nuclear engine crates:** `atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, and isolated `atome-cuda`.
2. **Tier 2 — Reactor-family crates:** `atome-sfr` (liquid-sodium fast reactors), with future families (`atome-pwr`, `atome-htgr`, `atome-msr`) added as implemented.
3. **Tier 3 — Public facade & CLI:** `atome-sdk` (feature-gated `features = ["sfr"]`, `["cuda"]`; works cleanly with `--no-default-features`) and `atome-cli`.

---

## Verified Baseline

- **Creusot deductive proofs:** `114` proved files in `atome-nuclear-kernel` (`make creusot`; `330` combined with `atome-core`'s `216`).
- **Kani symbolic `f64` harnesses:** `28` harnesses (`26` `atome-nuclear-kernel` + `2` `atome-data`; `39` combined with `atome-core`'s `11`).
- **CUDA launch safety:** `111/111` `CheckedLaunch` sites across 5 header-free C++20 `.cu` kernel files (`79` `KernelSig` entries).
- **Formatting & lints:** zero warnings under `clippy --workspace --all-targets -- -D warnings`, exact 90-column Rust / 79-column CUDA style checkers.

---

## Quick Start

Both repositories live as siblings (`../atome-core` and `../atome-nuclear`):

```bash
make build         # Build the workspace (--locked)
make test          # Run all workspace tests (incl. atome-sfr and atome-sdk)
make test-no-sfr   # Verify atome-sdk compiles & passes with --no-default-features
make clippy        # Workspace clippy with -D warnings
make fmt-check     # Rustfmt + 90-col Rust + 79-col CUDA style checkers
make cuda-check    # Feature-gated CUDA check, clippy, and gate tests
make creusot       # Replay all 114 Creusot proof files in atome-nuclear-kernel
make docs-specs    # Compile ATOME-SPEC-01/02 PDFs to export/
```

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `crates/` | `atome-nuclear-kernel`, `atome-data`, `atome-io`, `atome-neutronics`, `atome-depletion`, `atome-th`, `atome-sfr`, `atome-sdk`, `atome-cli`, and isolated `atome-cuda` |
| `verif/` | Replayed Creusot / Why3 proof session artifacts (`114` files) |
| `doc/specs/` | Formal specifications (`ATOME-SPEC-01` physics & `ATOME-SPEC-02` numerics) |
| `doc/` | Overview, roadmap, validation thresholds, and documentation license |
| `scripts/` | Style checkers (`check_rust_style.sh`, `check_cuda_style.sh`), CI, and GPU benchmark runners |
| `.github/workflows/` | GitHub Actions CI (`ci.yml`) |
| `Makefile` | Root build, test, lint, proof, and spec-build commands |
| `CHANGELOG.md` | Version history and release map (`0.1.0` = `M10` to `1.0.0` = `M35`) |

---

## Companion Repositories

- [`.github`](https://github.com/atome-project/.github) · [`atome-core`](https://github.com/atome-project/atome-core) · [`atome-ndgen`](https://github.com/atome-project/atome-ndgen) · [`atome-results`](https://github.com/atome-project/atome-results) · [`atome-articles`](https://github.com/atome-project/atome-articles) · [`atome-proof-layering`](https://github.com/atome-project/atome-proof-layering) · [`atome-mc`](https://github.com/atome-project/atome-mc)

## Licenses

- **Source code:** MIT License ([`LICENSE`](LICENSE)).
- **Documentation and non-code assets:** CC-BY 4.0 ([`doc/LICENSE`](doc/LICENSE)).
