# `atome-nuclear/layer2_rust/` — Isolated Layer 2 Verification Workspace

Isolated (`publish = false`, excluded from the root workspace) Rust verification workspace enforcing `unsafe_code = "forbid"` and `#![deny(clippy::indexing_slicing)]`.

## Contents

| Crate | Purpose | Creusot Proofs | Kani Harnesses |
| :--- | :--- | :---: | :---: |
| `host_audit/` (`atome-host-audit`) | Mode-safe `WithinGroupStorage`, budget-preserving `CmfdController` with verified `drive_to_termination`, overflow-checked `BatchedLaneLayout`, lifetime-bound `SharedXsLease` | `24` (`why3find.proofs/`) | `3` (`check_cmfd_cycle_terminates`, `check_batched_lane_offset_bounds`, `check_within_group_storage_no_panic`) |

The `115` existing in-kernel Creusot proofs and `28` Kani harnesses remain in `crates/atome-nuclear-kernel/` and `crates/atome-data/` unchanged.

## Commands (from repo root)

```bash
make layer2   # cargo test, clippy -D warnings, cargo creusot --replay, cargo kani
```
