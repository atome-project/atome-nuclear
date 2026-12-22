# SPDX-License-Identifier: MIT
.PHONY: build test test-no-sfr clippy fmt fmt-check cuda-check creusot kani docs-specs

build:
	cargo build --workspace --locked

test:
	cargo test --workspace --locked

test-no-sfr:
	cargo test -p atome-sdk --no-default-features --locked

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

fmt:
	cargo fmt --all
	cd crates/atome-cuda && cargo fmt

fmt-check:
	cargo fmt --all -- --check
	cd crates/atome-cuda && cargo fmt -- --check
	./scripts/check_rust_style.sh
	./scripts/check_cuda_style.sh

cuda-check:
	cargo check -p atome-cli --no-default-features --features cuda --locked
	cargo clippy -p atome-cli --no-default-features --features cuda --all-targets -- -D warnings
	cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked

creusot:
	cargo creusot --replay -p atome-nuclear-kernel

kani:
	cargo kani -p atome-nuclear-kernel -j --output-format terse
	cargo kani -p atome-data -j --output-format terse

docs-specs:
	mkdir -p export
	typst compile --root doc/specs doc/specs/main_physics.typ export/main_physics.pdf
	typst compile --root doc/specs doc/specs/main_numerics.typ export/main_numerics.pdf
