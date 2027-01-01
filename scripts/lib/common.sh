#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shared shell helpers for Atome scripts (path normalization, sibling-repo resolution,
# SHA-256 verification, GPU compute-capability slot mapping, Ubuntu HDF5 fallback, JSON,
# structured stderr logging, and ERR trap diagnostics).
# Caller contract: source this library from scripts running with `set -euo pipefail`.

atome_log_info() {
  printf '%s [INFO] %s: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${0##*/}" "$*" >&2
}

atome_log_warn() {
  printf '%s [WARN] %s: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${0##*/}" "$*" >&2
}

atome_log_err() {
  printf '%s [ERROR] %s: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${0##*/}" "$*" >&2
}

atome_enable_err_trap() {
  set -o errtrace
  trap 'rc=$?; atome_log_err "line ${LINENO}: command \`${BASH_COMMAND}\` exited with status ${rc}"' ERR
}

atome_abs_path() {
  local p="$1"
  if [[ "${p}" == /* ]]; then
    printf '%s\n' "${p}"
  else
    printf '%s/%s\n' "${PWD}" "${p}"
  fi
}

atome_resolve_repos() {
  local caller_root="$1"
  local org_dir="${ATOME_ORG_DIR:-$(dirname "${caller_root}")}"
  export ATOME_ORG_DIR="${org_dir}"
  export ATOME_CORE_DIR="${ATOME_CORE_DIR:-${org_dir}/atome-core}"
  export ATOME_NUCLEAR_DIR="${ATOME_NUCLEAR_DIR:-${org_dir}/atome-nuclear}"
  export ATOME_RESULTS_DIR="${ATOME_RESULTS_DIR:-${org_dir}/atome-results}"
  export ATOME_NDGEN_DIR="${ATOME_NDGEN_DIR:-${org_dir}/atome-ndgen}"
  export ATOME_CUDA_DIR="${ATOME_CUDA_DIR:-${ATOME_NUCLEAR_DIR}/crates/atome-cuda}"
  export ATOME_BENCH_DIR="${ATOME_BENCH_DIR:-${ATOME_RESULTS_DIR}/runners/sfr-bench}"
}

atome_sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "error: neither sha256sum nor shasum is available" >&2
    return 1
  fi
}

atome_verify_sha256() {
  local file="$1"
  local expected="$2"
  local label="${3:-${file}}"
  local got
  got="$(atome_sha256_file "${file}")"
  if [[ "${got}" != "${expected}" ]]; then
    echo "error: SHA-256 mismatch for ${label}: got ${got}, expected ${expected}" >&2
    return 1
  fi
}

ATOME_RUSTUP_VERSION="1.29.4"
ATOME_RUSTUP_SHA256_X86_64="dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13"
ATOME_RUSTUP_SHA256_AARCH64="62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125"

atome_install_rustup() {
  local arch target sha url tmp_dir tmp_init rc=0
  arch="$(uname -m)"
  case "${arch}" in
    x86_64|amd64)
      target="x86_64-unknown-linux-gnu"
      sha="${ATOME_RUSTUP_SHA256_X86_64}"
      ;;
    aarch64|arm64)
      target="aarch64-unknown-linux-gnu"
      sha="${ATOME_RUSTUP_SHA256_AARCH64}"
      ;;
    *)
      echo "error: unsupported architecture '${arch}' for pinned rustup-init ${ATOME_RUSTUP_VERSION}" >&2
      return 1
      ;;
  esac
  url="https://static.rust-lang.org/rustup/archive/${ATOME_RUSTUP_VERSION}/${target}/rustup-init"
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/atome_rustup.XXXXXX")"
  tmp_init="${tmp_dir}/rustup-init"
  if ! curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "${tmp_init}" "${url}"; then
    rm -rf "${tmp_dir}"
    return 1
  fi
  if ! atome_verify_sha256 "${tmp_init}" "${sha}" "rustup-init ${ATOME_RUSTUP_VERSION} (${target})"; then
    rm -rf "${tmp_dir}"
    return 1
  fi
  chmod +x "${tmp_init}"
  "${tmp_init}" -y "$@" || rc=$?
  rm -rf "${tmp_dir}"
  return "${rc}"
}

atome_resolve_slot_from_cc() {
  case "$1" in
    12.*) echo "g4" ;;
    9.*) echo "h100" ;;
    8.9) echo "l4" ;;
    8.0) echo "a100" ;;
    7.5) echo "t4" ;;
    *) return 1 ;;
  esac
}

atome_detect_gpu() {
  local dev="${1:-}"
  DETECTED_NAME=""
  DETECTED_CC=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    local query_args=(--query-gpu=name,compute_cap --format=csv,noheader)
    [[ -n "${dev}" ]] && query_args+=(-i "${dev}")
    local first_gpu
    first_gpu="$(nvidia-smi "${query_args[@]}" 2>/dev/null | head -n 1 || true)"
    DETECTED_NAME="$(printf '%s' "${first_gpu}" | cut -d',' -f1 | sed 's/^ *//;s/ *$//')"
    DETECTED_CC="$(printf '%s' "${first_gpu}" | cut -d',' -f2 | tr -d '[:space:]')"
  fi
}

atome_export_ubuntu_hdf5_fallback() {
  if [[ "$(uname -s)" == "Linux" ]]; then
    if ! pkg-config --exists hdf5 >/dev/null 2>&1; then
      if [[ -f "/usr/include/hdf5/serial/hdf5.h" ]]; then
        export CPATH="/usr/include/hdf5/serial${CPATH:+:${CPATH}}"
        export LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/hdf5/serial${LIBRARY_PATH:+:${LIBRARY_PATH}}"
        return 0
      fi
    fi
  fi
  return 1
}

atome_json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '%s' "${s}"
}

atome_json_list() {
  local out="" p esc
  for p in "$@"; do
    esc="$(atome_json_escape "${p}")"
    out="${out:+${out}, }\"${esc}\""
  done
  printf '%s' "${out}"
}
