#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Atome nuclear workspace CI verification script (expects sibling ../atome-core).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -d "$REPO_ROOT/../atome-core/crates" ]]; then
  echo "error: sibling ../atome-core checkout not found" >&2
  exit 1
fi

echo "==> (a) Shell syntax check across scripts/"
for s in "$REPO_ROOT"/scripts/* "$REPO_ROOT"/scripts/lib/*.sh; do
  [[ -f "$s" ]] && bash -n "$s"
done

echo "==> (b) Rust & CUDA formatting, style checks, Clippy, tests, and CUDA gate"
export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS:--Dwarnings}"
cargo fmt --all -- --check
"$REPO_ROOT/scripts/check_rust_style.sh"
"$REPO_ROOT/scripts/check_cuda_style.sh"
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --locked
cargo test -p atome-sdk --no-default-features --locked
make cuda-check

echo "==> (c) Creusot deductive proof replay (atome-nuclear-kernel)"
if command -v cargo-creusot >/dev/null 2>&1; then
  cargo creusot --replay -p atome-nuclear-kernel
elif [ "${ATOME_REQUIRE_CREUSOT:-0}" = "1" ]; then
  echo "error: cargo-creusot not installed and ATOME_REQUIRE_CREUSOT=1" >&2
  exit 1
else
  echo "cargo-creusot not installed; skipping Creusot replay."
fi

echo "==> (d) Kani bounded model checking (atome-nuclear-kernel & atome-data)"
if cargo +stable kani --version >/dev/null 2>&1; then
  cargo +stable kani -p atome-nuclear-kernel -j --output-format terse
  cargo +stable kani -p atome-data -j --output-format terse
elif [ "${ATOME_REQUIRE_KANI:-0}" = "1" ]; then
  echo "error: cargo-kani not installed and ATOME_REQUIRE_KANI=1" >&2
  exit 1
else
  echo "cargo-kani not installed; skipping Kani bounded model checking."
fi

echo "==> All atome-nuclear CI checks passed."
