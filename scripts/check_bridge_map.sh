#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Mechanically verifies doc/BRIDGE-MAP.md against:
#   1. scripts/check_rocq_assumptions.sh (exact 69/69 theorem bijection)
#   2. rocq/theories/*.v (every cited theorem exists)
#   3. Live Rust, CUDA, Layer 2 host_audit, and Layer 3 opgraph harnesses

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

python3 - "${ROOT_DIR}" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])

bridge = (root / "doc" / "BRIDGE-MAP.md").read_text(encoding="utf-8")
assump = (root / "scripts" / "check_rocq_assumptions.sh").read_text(encoding="utf-8")

# 1. Exact theorem bijection with scripts/check_rocq_assumptions.sh
assump_thms = re.findall(r"^Print Assumptions ([A-Za-z0-9_.]+)\.$", assump, flags=re.MULTILINE)
row_re = re.compile(
    r"^\|\s*`([A-Za-z0-9_.]+)`\s*\|\s*`(rocq/theories/[^`]+\.v)`\s*\|",
    flags=re.MULTILINE,
)
bridge_rows = row_re.findall(bridge)
bridge_thms = [t for t, _ in bridge_rows]

errors = []
if len(assump_thms) != 73:
    errors.append(f"check_rocq_assumptions.sh has {len(assump_thms)} theorems (expected 73)")
if set(bridge_thms) != set(assump_thms):
    missing = sorted(set(assump_thms) - set(bridge_thms))
    extra = sorted(set(bridge_thms) - set(assump_thms))
    if missing:
        errors.append(f"BRIDGE-MAP.md missing theorems: {missing}")
    if extra:
        errors.append(f"BRIDGE-MAP.md has un-audited theorems: {extra}")
if len(bridge_thms) != len(set(bridge_thms)):
    errors.append("BRIDGE-MAP.md contains duplicate theorem entries")

# 2. Every cited Rocq theorem exists in its declared rocq/theories/*.v file
for thm, rel_v in bridge_rows:
    vpath = root / rel_v
    if not vpath.is_file():
        errors.append(f"missing Rocq file: {rel_v}")
        continue
    leaf = thm.split(".")[-1]
    text = vpath.read_text(encoding="utf-8")
    if not re.search(rf"\b(?:Lemma|Theorem|Corollary|Proposition)\s+{re.escape(leaf)}\b", text):
        errors.append(f"theorem '{thm}' not found in {rel_v}")

# 3. Live Rust, CUDA, Layer 2, Layer 3 & generator paths exist
local_paths = [
    "crates/atome-nuclear-kernel/src/closures.rs",
    "crates/atome-nuclear-kernel/src/zai.rs",
    "crates/atome-nuclear-kernel/src/bateman.rs",
    "crates/atome-nuclear-kernel/src/cram_ctrl.rs",
    "crates/atome-nuclear-kernel/src/damping.rs",
    "crates/atome-nuclear-kernel/src/stall.rs",
    "crates/atome-nuclear-kernel/src/pcqm_ctrl.rs",
    "crates/atome-nuclear-kernel/src/axial.rs",
    "crates/atome-nuclear-kernel/src/coolant_eos.rs",
    "crates/atome-nuclear-kernel/src/m20_contracts.rs",
    "crates/atome-nuclear-kernel/src/moc_rays.rs",
    "crates/atome-nuclear-kernel/src/multicycle.rs",
    "crates/atome-th/src/pin.rs",
    "crates/atome-cuda/kernels/cmfd_resident.cu",
    "crates/atome-cuda/kernels/cram16_batched.cu",
    "crates/atome-cuda/kernels/subchannel_th.cu",
    "crates/atome-cuda/kernels/atg_int8_kernels.cu",
    "crates/atome-cuda/kernels/sp3_bsr_kernels.cu",
    "crates/atome-cuda/kernels/moc_2d_kernels.cu",
    "layer2_rust/host_audit/src/lib.rs",
    "opgraph/tests/opgraph_equiv.rs",
    "opgraph/NVRTC_FLAGS.md",
    "scripts/export_mox_k/src/main.rs",
    "opgraph/src/bin/export_opgraph_flocq.rs",
]
for rel in local_paths:
    if not (root / rel).is_file():
        errors.append(f"missing local path cited in BRIDGE-MAP.md: {rel}")

local_checks = [
    ("layer2_rust/host_audit/src/lib.rs", "fn check_cmfd_cycle_terminates"),
    ("layer2_rust/host_audit/src/lib.rs", "fn check_batched_lane_offset_bounds"),
    ("layer2_rust/host_audit/src/lib.rs", "fn check_within_group_storage_no_panic"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_cram16_all_branches_and_trace_match"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_subchannel_th_matches_unmodified_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_atg_ozaki_batched_and_tiled_match_unmodified_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_sp3_extended_kernels_and_branches_match_unmodified_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_sp3_pcg_pipeline_matches_unmodified_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_sp3_bsr2x2_spmv_dot_alpha_permuted_schedule_matches_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_sp3_lanes_match_unmodified_cu"),
    ("opgraph/tests/opgraph_equiv.rs", "fn opgraph_moc_2d_sweep_matches_unmodified_cu"),
]
for rel, needle in local_checks:
    p = root / rel
    if p.is_file() and needle not in p.read_text(encoding="utf-8"):
        errors.append(f"missing identifier '{needle}' in {rel}")

if errors:
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    sys.exit(1)

print(
    f"PASS: BRIDGE-MAP.md verified "
    f"({len(bridge_thms)}/{len(assump_thms)} Rocq theorems, {len(local_paths)} local files, "
    f"{len(local_checks)} local harnesses)"
)
PY
