#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Atome nuclear workspace CI verification script (expects sibling ../atome-core).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck source=scripts/lib/common.sh
source "$REPO_ROOT/scripts/lib/common.sh"
atome_enable_err_trap

if [[ ! -d "$REPO_ROOT/../atome-core/crates" ]]; then
  atome_log_err "sibling ../atome-core checkout not found"
  exit 1
fi

atome_log_info "(a) Shell syntax check across scripts/"
for s in "$REPO_ROOT"/scripts/*.sh "$REPO_ROOT"/scripts/gpu_bench "$REPO_ROOT"/scripts/bench_multi_gpu "$REPO_ROOT"/scripts/lib/*.sh; do
  [[ -f "$s" ]] && bash -n "$s"
done

echo "==> (b) Rocq style, strict axiom scan, bridge map & status claims"
"$REPO_ROOT/scripts/check_rocq_style.sh"
"$REPO_ROOT/scripts/check_rocq_axioms.sh" --strict
"$REPO_ROOT/scripts/check_bridge_map.sh"
"$REPO_ROOT/scripts/check_status_claims.sh"

echo "==> (c) Rust, CUDA & C++20 formatting, style checks, Clippy, tests, and CUDA gate"
export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS:--Dwarnings}"
cargo fmt --all -- --check
(cd layer2_rust && cargo fmt --all -- --check)
(cd opgraph && cargo fmt --all -- --check)
(cd crates/atome-continuous-mc/opgraph && cargo fmt --all -- --check)
(cd scripts/export_mox_k && cargo fmt --all -- --check)
"$REPO_ROOT/scripts/check_rust_style.sh"
"$REPO_ROOT/scripts/check_cuda_style.sh"
"$REPO_ROOT/scripts/check_cpp_style.sh"
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --locked
cargo test -p atome-sdk --no-default-features --locked
make cuda-check
(cd layer2_rust && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings)
cargo run --manifest-path scripts/export_mox_k/Cargo.toml -- --check
if command -v clang++ >/dev/null 2>&1; then
  make opgraph
fi

echo "==> (d) Rocq Layer 1 replay (optional locally unless ATOME_REQUIRE_ROCQ=1)"
if command -v rocq >/dev/null 2>&1 || (command -v opam >/dev/null 2>&1 && opam switch list --color=never --short 2>/dev/null | grep -qx "${ROCQ_SWITCH:-atome-rocq}"); then
  make rocq
  make check-rocq-switch
  make check-assumptions
elif [ "${ATOME_REQUIRE_ROCQ:-0}" = "1" ]; then
  echo "error: Rocq opam switch not installed and ATOME_REQUIRE_ROCQ=1" >&2
  exit 1
else
  echo "Rocq opam switch not installed; skipping Rocq replay."
fi

echo "==> (e) Creusot deductive proof replay (atome-nuclear-kernel + layer2_rust)"
if command -v cargo-creusot >/dev/null 2>&1; then
  cargo creusot --replay -p atome-nuclear-kernel
  "$REPO_ROOT/scripts/check_creusot_warnings.sh"
  (cd layer2_rust && cargo creusot --replay)
elif [ "${ATOME_REQUIRE_CREUSOT:-0}" = "1" ]; then
  echo "error: cargo-creusot not installed and ATOME_REQUIRE_CREUSOT=1" >&2
  exit 1
else
  echo "cargo-creusot not installed; skipping Creusot replay."
fi

echo "==> (f) Kani bounded model checking (atome-nuclear-kernel, atome-data, atome-continuous-mc & layer2_rust)"
if cargo +stable kani --version >/dev/null 2>&1; then
  cargo +stable kani -p atome-nuclear-kernel -j --output-format terse
  cargo +stable kani -p atome-data -j --output-format terse
  cargo +stable kani -p atome-continuous-mc -j --output-format terse
  (cd layer2_rust && cargo +stable kani --workspace --output-format terse)
elif [ "${ATOME_REQUIRE_KANI:-0}" = "1" ]; then
  echo "error: cargo-kani not installed and ATOME_REQUIRE_KANI=1" >&2
  exit 1
else
  echo "cargo-kani not installed; skipping Kani bounded model checking."
fi

echo "==> All atome-nuclear CI checks passed."
