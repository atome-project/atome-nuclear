# Host Controller Typestate & Panic Freedom (`atome-host-audit`)

Proves four structural panic-freedom and typestate properties in Creusot and Kani.

- **`#![deny(clippy::indexing_slicing)]`**, `unsafe_code = "forbid"`, zero `unwrap`/`expect`/`panic!` in non-test code.
- **Verified components (`src/lib.rs`):**
  1. `WithinGroupStorage<F, C>` (`Full { ops, compact }` vs `SteadyCompact(compact)`): eliminates empty-`Vec` sentinels.
  2. `CmfdController`: monotone step counter, bounded renewals, budget-preserving `step` postconditions, verified `run_until_terminal` and `drive_to_termination` (`#[ensures((^self).is_terminal())]` via decreasing `#[variant]`), and rejects compact-mode `FallbackWielandt`.
  3. `BatchedLaneLayout` + `count_active_lanes`: overflow-checked `lane * n_groups + group` offset and checked slice lookups.
  4. `SharedXsLease<'t, T>`: lifetime-bound cache sharing replacing raw pointer-address keys.
- **Checks:** `5/5` unit tests, **`24` Creusot proof files** (`0` unproved goals), **`3` Kani harnesses** (`check_cmfd_cycle_terminates` multi-step loop with fresh symbolic `CmfdEvent` per step and `kani::cover!(saw_fallback)`, `check_batched_lane_offset_bounds`, `check_within_group_storage_no_panic`).
