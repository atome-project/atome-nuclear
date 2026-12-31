# atome-continuous-mc

Continuous-energy nuclear and fusion Monte Carlo solver inside `atome-nuclear`,
built directly on the physics-agnostic verified `atome-mc` substrate
(`atome-mc-kernel`, `atome-mc-adapter`, and `atome-mc-cuda`).

## Architecture

- **`data`**: Schema `3.0.0-ce` HDF5 bundle reader (`Hdf5BundleReader`),
  independent ASCII Type-1 ACE reader (`AsciiAceReader`, `4E20.11`),
  `PathCrossValidator`, URR probability tables, unionized macro cross-sections,
  and analytic toy benchmarks.
- **`transport`**: Auditable CPU gold reference (`CpuTransport`), MF=4 elastic
  and discrete inelastic kinematics, MF=5 Watt fission spectra, MF=6 coupled
  energy-angle Kalbach-Mann scattering, Tier 3 D-T fusion `Li-6`/`Li-7` tritium
  breeding ratio and KERMA nuclear-heating tallies (`fusion`), power-iteration
  criticality (`EigenvalueController`), Wilks 95/95 batch statistics, and
  multi-region Woodcock delta-tracking.
- **`gpu`**: Event-based GPU execution engine (`EventEngine`), zero-tolerance
  CPU↔GPU bitwise parity harness (`BitwiseParityHarness`), and four nuclear
  header-free CUDA C++20 kernels (`kernels/{xs_lookup,advance_track,surface_cross,collision}.cu`)
  paired with `atome-mc-cuda`'s shared `compact_queue.cu` and `reduce_tallies.cu`.
- **`decks`** & **`atome-continuous-mc` CLI**: Typed Tier 1 ICSBEP
  (`Jezebel`, `Godiva`, `Flattop`) and Tier 2 Superphénix 9-state (`7` hom + `2`
  het with `HexLattice` Woodcock pin zones) builders plus reproducible demos
  (`slab`, `eigenvalue`, `delta`, `jezebel`).
