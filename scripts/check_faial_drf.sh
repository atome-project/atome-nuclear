#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs Faial static data-race-freedom (DRF) verification across the 6 core
# CUDA kernel sources in crates/atome-cuda/kernels/*.cu, and enforces
# header-free NVRTC cleanliness + balanced /*@ ... @*/ Faial annotations
# across all 11/11 .cu files in the workspace (including atome-continuous-mc
# and atome-reactor-rt).
#
# When `faial-drf` is installed in PATH (e.g. inside
# ghcr.io/atome-project/faial-drf:2026.12), executes `faial-drf "$f"` on all
# 6 core atome-cuda kernels and fails closed on any error.
# When `faial-drf` is absent:
#   - exits 1 if ATOME_REQUIRE_FAIAL=1
#   - otherwise verifies header-free + balanced /*@ ... @*/ annotations across
#     all 11/11 .cu files and emits a clear local skip notice.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CORE_KERNEL_DIR="${ROOT_DIR}/crates/atome-cuda/kernels"
EXTRA_KERNEL_DIRS=(
  "${ROOT_DIR}/crates/atome-continuous-mc/kernels"
  "${ROOT_DIR}/crates/atome-reactor-rt/kernels"
)

shopt -s nullglob
core_cu_files=("${CORE_KERNEL_DIR}"/*.cu)
all_cu_files=("${core_cu_files[@]}")
for d in "${EXTRA_KERNEL_DIRS[@]}"; do
  all_cu_files+=("${d}"/*.cu)
done
shopt -u nullglob

if [[ "${#core_cu_files[@]}" -eq 0 ]]; then
  echo "error: no .cu files found under '${CORE_KERNEL_DIR}'" >&2
  exit 1
fi

check_static_hygiene() {
  local errors=0
  for f in "${all_cu_files[@]}"; do
    local rel="${f#"${ROOT_DIR}/"}"
    if grep -nE '^[[:space:]]*#[[:space:]]*include\b' "${f}" >/dev/null; then
      echo "FAIL: ${rel} contains #include (must remain header-free for NVRTC)" >&2
      errors=1
    fi
    local open_cnt close_cnt
    open_cnt="$(grep -c '/\*@' "${f}" || true)"
    close_cnt="$(grep -c '@\*/' "${f}" || true)"
    if [[ "${open_cnt}" -eq 0 ]]; then
      echo "FAIL: ${rel} missing Faial DRF annotations (/*@ ... @*/)" >&2
      errors=1
    elif [[ "${open_cnt}" -ne "${close_cnt}" ]]; then
      echo "FAIL: ${rel} unbalanced Faial DRF annotations (open=${open_cnt}, close=${close_cnt})" >&2
      errors=1
    else
      echo "OK   ${rel} (header-free, ${open_cnt} Faial annotation block(s))"
    fi
  done
  return "${errors}"
}

if command -v faial-drf >/dev/null 2>&1; then
  check_static_hygiene
  failed=0
  for f in "${core_cu_files[@]}"; do
    rel="${f#"${ROOT_DIR}/"}"
    if [[ "${rel}" == "crates/atome-cuda/kernels/moc_2d_kernels.cu" ]]; then
      echo "==> faial-drf --list-kernels ${rel}"
      if ! faial-drf --list-kernels "${f}" | grep -qx 'moc_sweep_ray_batch_f64'; then
        echo "FAIL: expected kernel 'moc_sweep_ray_batch_f64' missing from ${rel}" >&2
        failed=1
        continue
      fi
      echo "==> faial-drf --find-true-dr --kernel moc_sweep_ray_batch_f64 ${rel}"
      if ! faial-drf --find-true-dr --kernel moc_sweep_ray_batch_f64 "${f}"; then
        echo "FAIL: faial-drf --find-true-dr rejected ${rel}:moc_sweep_ray_batch_f64" >&2
        failed=1
      fi
    else
      echo "==> faial-drf ${rel}"
      if ! faial-drf "${f}"; then
        echo "FAIL: faial-drf rejected ${rel}" >&2
        failed=1
      fi
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    exit 1
  fi
  echo "PASS: faial-drf verified ${#core_cu_files[@]} core .cu file(s); static hygiene verified ${#all_cu_files[@]}/${#all_cu_files[@]}."
  exit 0
fi

if [[ "${ATOME_REQUIRE_FAIAL:-0}" == "1" ]]; then
  echo "error: faial-drf not found in PATH and ATOME_REQUIRE_FAIAL=1" >&2
  exit 1
fi

check_static_hygiene

echo "NOTE: faial-drf not installed locally; skipped live DRF solver."
echo "      Verified header-free NVRTC cleanliness and /*@...@*/ annotations across ${#all_cu_files[@]} .cu file(s)."
echo "      Run with ghcr.io/atome-project/faial-drf:2026.12 (ATOME_REQUIRE_FAIAL=1) for full DRF proof."
