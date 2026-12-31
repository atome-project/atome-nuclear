# `atome-nuclear/layer2_rust/` — Isolated Layer 2 Verification Workspace

Isolated (`publish = false`, excluded from the root Cargo workspace) Rust verification workspace enforcing `unsafe_code = "forbid"`, `#![deny(clippy::indexing_slicing)]`, and zero `unwrap`/`expect`/`panic!` in non-test code.

## Purpose & Architecture

`layer2_rust/` isolates host-driver typestate and memory-indexing contracts from the main numerical workspace so Creusot `0.16` and Kani can prove structural panic-freedom independently of GPU drivers, Rayon, or IO crates.

| Crate | Verified Components | Creusot Proofs | Kani Harnesses |
| :--- | :--- | :---: | :---: |
| [`host_audit/`](host_audit/README.md) (`atome-host-audit`) | 1. `WithinGroupStorage<F, C>` (`Full` vs `SteadyCompact`) eliminating empty-`Vec` sentinels<br>2. `CmfdController` with monotone step counts, bounded renewals, compact-mode fallback rejection, and `drive_to_termination` (`#[variant]`)<br>3. `BatchedLaneLayout` + `count_active_lanes` overflow-checked `(lane, group)` offsets<br>4. `SharedXsLease<'t, T>` borrow-checked generation keys replacing raw pointer-address cache keys | **`24`** (`why3find.proofs/`) | **`3`** (`check_cmfd_cycle_terminates`, `check_batched_lane_offset_bounds`, `check_within_group_storage_no_panic`) |

## Repository-Wide Layer 2 Verification Totals

| Location | Creusot `0.16` Proofs | Kani Harnesses |
| :--- | :---: | :---: |
| `crates/atome-nuclear-kernel/` | `137` (`../why3find.proofs/`) | `34` |
| `crates/atome-data/` | — | `2` |
| `layer2_rust/host_audit/` | `24` (`why3find.proofs/`) | `3` |
| **Combined Total** | **`161`** (`137 + 24`) | **`39`** (`34 + 2 + 3`) |

## Verification Commands

Run from the repository root:

```bash
make layer2   # Runs cargo test, clippy -D warnings, cargo creusot --replay (24/24), and cargo +stable kani (3/3)
```

Or individually inside `layer2_rust/`:

```bash
cd layer2_rust
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo creusot --replay
cargo +stable kani --workspace --output-format terse
```

## Further Reading

- Verification layer overview: [`doc/PROOF-LAYERS.md`](../doc/PROOF-LAYERS.md)
- Theorem-to-code bridge map: [`doc/BRIDGE-MAP.md`](../doc/BRIDGE-MAP.md)
