#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs Faial static data-race-freedom (DRF) verification across every CUDA
# kernel source in crates/atome-cuda/kernels/*.cu.
#
# When `faial-drf` is installed in PATH (e.g. inside the
# ghcr.io/atome-project/faial-drf:2026.12 CI container), executes
# `faial-drf "$f"` on every kernel and fails closed on any error.
# When `faial-drf` is not installed:
#   - exits 1 if ATOME_REQUIRE_FAIAL=1
#   - otherwise verifies header-free NVRTC cleanliness (no `#include`) and
#     balanced `/*@` / `@*/` Faial DRF annotations on every `.cu` file, and
#     emits a clear local skip notice.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
KERNEL_DIR="${ROOT_DIR}/crates/atome-cuda/kernels"

shopt -s nullglob
cu_files=("${KERNEL_DIR}"/*.cu)
shopt -u nullglob

if [[ "${#cu_files[@]}" -eq 0 ]]; then
  echo "error: no .cu files found under '${KERNEL_DIR}'" >&2
  exit 1
fi

if command -v faial-drf >/dev/null 2>&1; then
  failed=0
  for f in "${cu_files[@]}"; do
    rel="${f#"${ROOT_DIR}/"}"
    echo "==> faial-drf ${rel}"
    if ! faial-drf "${f}"; then
      echo "FAIL: faial-drf rejected ${rel}" >&2
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    exit 1
  fi
  echo "PASS: faial-drf verified ${#cu_files[@]} CUDA kernel file(s)."
  exit 0
fi

if [[ "${ATOME_REQUIRE_FAIAL:-0}" == "1" ]]; then
  echo "error: faial-drf not found in PATH and ATOME_REQUIRE_FAIAL=1" >&2
  exit 1
fi

errors=0
for f in "${cu_files[@]}"; do
  rel="${f#"${ROOT_DIR}/"}"
  if grep -nE '^[[:space:]]*#[[:space:]]*include\b' "${f}" >/dev/null; then
    echo "FAIL: ${rel} contains #include (must remain header-free for NVRTC)" >&2
    errors=1
  fi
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

if [[ "${errors}" -ne 0 ]]; then
  exit 1
fi

echo "NOTE: faial-drf not installed locally; skipped live DRF solver."
echo "      Verified header-free NVRTC cleanliness and /*@...@*/ annotations across ${#cu_files[@]} .cu file(s)."
echo "      Run with ghcr.io/atome-project/faial-drf:2026.12 (ATOME_REQUIRE_FAIAL=1) for full DRF proof."
