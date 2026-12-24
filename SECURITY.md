# Security Policy (`atome-nuclear`)

## Supported Versions

| Version | Status |
| :--- | :--- |
| `0.1.x` | Supported (active security & correctness fixes) |
| `< 0.1.0` | Unsupported |

## Reporting a Vulnerability

Please report security issues privately by emailing **contact@buzzybis.com**. Do **not** open a public GitHub issue or pull request for an unpatched vulnerability.

Include:
- Affected crate, module, kernel, or version (`0.1.x`).
- Minimal reproduction case (e.g., malformed HDF5 bundle, CLI input, or CUDA launch configuration).
- Impact assessment (memory safety, crash/DoS, corrupted physics output, or verification gate bypass).

We aim to acknowledge reports within **72 hours** and coordinate disclosure once a fix is verified.

## Security Scope & Safety Posture

- **Isolated `unsafe` boundary:**
  - `crates/atome-nuclear-kernel` and `layer2_rust/host_audit` enforce `#![forbid(unsafe_code)]` (`0` `unsafe` blocks).
  - `unsafe` is strictly restricted to `atome-io` (`libhdf5` C FFI, gated by Linux AddressSanitizer CI `asan-io`) and `atome-cuda` (`cudarc` GPU FFI, gated by `KernelSig` / `CheckedLaunch` wrappers).
- **In scope:** Memory-safety bugs or leaks in `atome-io` HDF5 parsing of untrusted nuclear data bundles; out-of-bounds buffer indexing or unsafe launch violations in `atome-cuda`; panics or overflows on malformed CLI/config inputs; bypasses of Rocq, Creusot, Kani, or `opgraph` verification gates.
- **Out of scope:** Physical nuclear reactor licensing/regulatory qualification (e.g., ASME NQA-1 / ISO 19443); unverified defects in external system libraries (`libhdf5`, CUDA runtime/driver, GPU silicon); see [`doc/TCB-BOUNDARIES.md`](doc/TCB-BOUNDARIES.md).
