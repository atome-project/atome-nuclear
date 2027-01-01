# Implementation TODO — `atome-nuclear` (`dev/0.2.0` → `M35`)

Open items for **`atome-nuclear`** on branch `dev/0.2.0` (`v0.1.0` tagged on `main` at `f5069d2`).

For technical specs, see [`M20-MULTI-REACTOR-SPEC.md`](M20-MULTI-REACTOR-SPEC.md); for live gates, see [`TESTING-AND-PROMOTION.md`](TESTING-AND-PROMOTION.md); for numeric thresholds, see [`ROADMAP-VALIDATION-THRESHOLDS.md`](ROADMAP-VALIDATION-THRESHOLDS.md).

---

## Completed in `0.2.0`

- **Formal proofs & Layer 3 `opgraph`:** `14` Rocq modules, Creusot + Kani (`55/55` incl. `atome-continuous-mc`), `opgraph/` covering `sp3_bsr_kernels.cu`, `atg_int8_kernels.cu`, `moc_2d_kernels.cu`, `cmfd_resident.cu`, `cram16_batched.cu`, and `subchannel_th.cu`; static `check_faial_drf.sh` across `11/11` `.cu` files (`113/113` `CheckedLaunch`).
- **Live-GPU certification (NVIDIA L4 `sm_89`):** `234/234` functions `0/0 B` spill, 4-tool `compute-sanitizer` CLEAN, `ATOME_REQUIRE_GPU=1` tests PASS, Pass 2 GPU microbench + NCU counters archived in `atome-results/benchmarks/results_gpu/l4/microbench_v020/`.
- **Physics tracks (`M20`–`M35`):** thermal upscatter + GMRES, soluble boron search, GET/NEM ADFs, `CoolantEos` (`Water`, `Helium`, `Salt`, `Lead`, `Sodium`), family crates (`atome-pwr`, `atome-htgr`, `atome-msr`), `2D MOC` + `2D/1D`, multi-cycle `180`-nuclide burnup, `plant_loop`, `two_phase`, `core_mechanics`, discrete-adjoint `GPT`/`GLLS`, and persistent GPU `atome-continuous-mc` (`23` entry points).
- **Error & logging parity:** typed error hierarchies, unified `tracing` on `stderr`, single-boundary CLI error reporting (no duplicate `eprintln!`, no logging propagated errors).

---

## Remaining Open Items

- [ ] Run live **Faial** DRF solver across all `6` core `atome-cuda` `.cu` files on `ghcr.io/atome-project/faial-drf:2026.12` (confirm CI job green).
- [ ] Confirm live `creusot-replay` CI execution on `ghcr.io/atome-project/creusot-why3:0.16` (closes **Gate 6**).
- [ ] Optional Blackwell `sm_120` / `A100` delta: record live-GPU real-`JEFF-3.3` CE parity (`atome-continuous-mc` vs OpenMC `0.15.3`) and `--fmad=false` timing deltas alongside L4 Gate 3 results.
- [ ] After `atome-core 0.2.0` publishes to crates.io, drop the temporary sibling `[patch.crates-io]` fallback in `.github/workflows/ci.yml`.

### Security Hardening (`v0.2.1` / `v0.3.0` — deferred during `v0.2.0` code freeze)
- [ ] **PTX cache ownership & permission checks (`atome-cuda`, Finding 2):** In `crates/atome-cuda/src/nvrtc_cache.rs` (`PtxDiskCache::load_cached` / `store_cached`), enforce on Unix that the cache root and `.ptx` entries are not symlinks, are owned by the current effective UID, and are non-group/world-writable (`0700` dir, `0600` files) before loading cached PTX via CUDA `load_module`.
- [ ] **CPU-oracle manifest trust boundary (`atome-io`, Finding 3):** In `crates/atome-io/src/oracle.rs`, support an optional caller-supplied expected `manifest.json` SHA-256 and Unix owner/permission checks when loading oracle directories so a shared `/tmp` directory cannot be pre-populated with self-consistent hashes.

### CLI & Ergonomics (`v0.3.0`)
- [ ] **Unified simulation runner (`atome-cli run <deck.json>`):** Extend `atome-cli` (CPU and `--features cuda` GPU) beyond inspection commands so `cargo install atome-cli` can execute standalone paper/study decks directly without cloning `atome-results`.

### GPU Memory Budgeting & Portability (`v0.3.0`)
- [ ] **VRAM-capped `extreme` execution on 24 GiB L4 (`atome-cuda`):** Support a hard VRAM budget (`--vram-cap-gib` / automatic detection at ~85% of free device memory) across `GpuBatchedResidentCmfd`, `GpuSp3SessionCache`, `GpuSubchannelEngine`, and `GpuCram16Engine` via dynamic lane/batch chunking, Tier 2b subchannel tiling, and optional pinned-host staging so the full `>= 75 GiB` `extreme` flagship workload runs cleanly (slower, zero OOM, same numerical accuracy) on 24 GiB L4 and smaller GPUs.
