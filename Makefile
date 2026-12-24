# SPDX-License-Identifier: MIT
.PHONY: help build test test-no-sfr clippy doc-check fmt fmt-check cuda-check package-check check-all creusot kani docs-specs deny machete feature-powerset asan-io cuda-sanitize nextest msrv-check semver-check cov careful fuzz-smoke

help:
	@echo "atome-nuclear Makefile targets:"
	@echo "  build             Build the workspace (--locked)"
	@echo "  test              Run all workspace tests and doc-tests (--locked)"
	@echo "  test-no-sfr       Test atome-sdk with --no-default-features"
	@echo "  clippy            Workspace clippy with -D warnings"
	@echo "  doc-check         Build workspace rustdoc with -D warnings"
	@echo "  fmt               Format all Rust sources (cargo fmt --all)"
	@echo "  fmt-check         Check Rust fmt + 90-col Rust + 79-col CUDA style rules"
	@echo "  cuda-check        Feature-gated CUDA check, clippy, and gate tests"
	@echo "  deny              Check advisories, bans, licenses, and sources (cargo-deny)"
	@echo "  machete           Check for unused dependencies (cargo-machete)"
	@echo "  package-check     Package all 10 workspace crates (--no-verify --allow-dirty)"
	@echo "  check-all         Run fmt-check, clippy, doc-check, test, test-no-sfr, cuda-check, deny, machete, package-check"
	@echo "  feature-powerset  Test all feature combinations (cargo-hack)"
	@echo "  asan-io           AddressSanitizer on atome-io"
	@echo "  cuda-sanitize     NVIDIA compute-sanitizer (GPU hosts only)"
	@echo "  nextest           Run tests via cargo-nextest plus doc-tests"
	@echo "  msrv-check        Verify declared rust-version (cargo-msrv)"
	@echo "  semver-check      Check public API semver compatibility"
	@echo "  cov               Generate lcov.info coverage report (cargo-llvm-cov)"
	@echo "  careful           Run tests with extra nightly stdlib/UB checks"
	@echo "  fuzz-smoke        60s smoke fuzz of JSON/ATGTT/HDF5 parsers"
	@echo "  creusot           Replay all 115 Creusot proofs in atome-nuclear-kernel"
	@echo "  kani              Run all 28 Kani harnesses (nuclear-kernel + data)"
	@echo "  docs-specs        Compile ATOME-SPEC-01/02 PDFs to export/"

build:
	cargo build --workspace --locked

test:
	cargo test --workspace --locked

test-no-sfr:
	cargo test -p atome-sdk --no-default-features --locked

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

doc-check:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check
	./scripts/check_rust_style.sh
	./scripts/check_cuda_style.sh

cuda-check:
	cargo check -p atome-cuda --features cuda --locked
	cargo clippy -p atome-cuda --features cuda --all-targets -- -D warnings
	cargo check -p atome-cli --no-default-features --features cuda --locked
	cargo clippy -p atome-cli --no-default-features --features cuda --all-targets -- -D warnings
	cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked

creusot:
	cargo creusot --replay -p atome-nuclear-kernel

kani:
	cargo +stable kani -p atome-nuclear-kernel -j --output-format terse
	cargo +stable kani -p atome-data -j --output-format terse

deny:
	cargo deny check

machete:
	cargo machete

feature-powerset:
	cargo hack check --workspace --feature-powerset --locked

asan-io:
	@HOST_TRIPLE=$$(rustc +nightly -vV | awk '/^host:/ {print $$2}'); \
	if [ "$$(uname -s)" = "Linux" ]; then \
		echo "==> ASAN atome-io + hdf5_shim.c (target=$${HOST_TRIPLE}, detect_leaks=1)"; \
		CFLAGS="-fsanitize=address -g -fno-omit-frame-pointer" \
		RUSTFLAGS="-Zsanitizer=address -Clink-arg=-fsanitize=address" \
		RUSTDOCFLAGS="-Zsanitizer=address -Clink-arg=-fsanitize=address" \
		ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
		cargo +nightly test -p atome-io --features test-helpers --target "$${HOST_TRIPLE}" --locked; \
	else \
		echo "==> ASAN atome-io Rust boundary (target=$${HOST_TRIPLE}, detect_leaks=0; C shim ASAN runs on Linux CI to avoid Apple Clang ABI mismatch)"; \
		RUSTFLAGS="-Zsanitizer=address" \
		RUSTDOCFLAGS="-Zsanitizer=address" \
		ASAN_OPTIONS="detect_leaks=0:abort_on_error=1" \
		cargo +nightly test -p atome-io --features test-helpers --target "$${HOST_TRIPLE}" --locked; \
	fi

cuda-sanitize:
	@command -v compute-sanitizer >/dev/null 2>&1 || { echo "error: compute-sanitizer not found in PATH" >&2; exit 1; }
	@BIN=$$(cargo test --no-run -p atome-cuda --features cuda --lib --message-format=json \
		| grep -o '"executable":"[^"]*atome_cuda-[^"]*"' | tail -n 1 | cut -d'"' -f4); \
	test -n "$$BIN" && test -x "$$BIN" || { echo "error: failed to locate atome-cuda test binary" >&2; exit 1; }; \
	echo "==> compute-sanitizer memcheck ($$BIN)"; \
	compute-sanitizer --tool memcheck --error-exitcode=1 "$$BIN" --test-threads=1; \
	echo "==> compute-sanitizer racecheck ($$BIN)"; \
	compute-sanitizer --tool racecheck --error-exitcode=1 "$$BIN" --test-threads=1; \
	echo "==> compute-sanitizer initcheck ($$BIN)"; \
	compute-sanitizer --tool initcheck --error-exitcode=1 "$$BIN" --test-threads=1

nextest:
	cargo nextest run --workspace --locked
	cargo test --doc --workspace --locked

msrv-check:
	cargo msrv verify

semver-check:
	cargo semver-checks check-release

cov:
	cargo llvm-cov --workspace --locked --lcov --output-path lcov.info

careful:
	cargo +nightly careful test --workspace --locked

fuzz-smoke:
	@for t in fuzz_manifest_json fuzz_core_map_json fuzz_atgtt_codec fuzz_hdf5_statepoint; do \
		echo "==> cargo fuzz run $$t (60s)"; \
		cargo +nightly fuzz run --fuzz-dir fuzz "$$t" -- -max_total_time=60 || exit 1; \
	done

package-check:
	cargo package --workspace --no-verify --allow-dirty

check-all: fmt-check clippy doc-check test test-no-sfr cuda-check deny machete package-check

docs-specs:
	mkdir -p export
	typst compile --root doc/specs doc/specs/main_physics.typ export/main_physics.pdf
	typst compile --root doc/specs doc/specs/main_numerics.typ export/main_numerics.pdf
