# SPDX-License-Identifier: MIT
ROCQ_SWITCH ?= atome-rocq

.PHONY: help build test test-no-sfr clippy doc-check fmt fmt-check cuda-check package-check check-all creusot kani layer2 opgraph faial-drf export-mox-k-check export-opgraph-flocq export-opgraph-flocq-check rocq rocq-clean check-axioms check-axioms-strict check-assumptions check-rocq-switch check-bridge-map check-trusted check-creusot-warnings check-status-claims docs-specs deny machete feature-powerset asan-io cuda-sanitize nextest msrv-check semver-check cov careful fuzz-smoke

help:
	@echo "atome-nuclear Makefile targets:"
	@echo "  build                Build the workspace (--locked)"
	@echo "  test                 Run all workspace tests and doc-tests (--locked)"
	@echo "  test-no-sfr          Test atome-sdk with --no-default-features"
	@echo "  clippy               Workspace clippy with -D warnings"
	@echo "  doc-check            Build workspace rustdoc with -D warnings"
	@echo "  fmt                  Format Rust (root + layer2_rust + opgraph + continuous-mc/opgraph + export_mox_k)"
	@echo "  fmt-check            Check Rust fmt + 90-col Rust + 79-col CUDA/C++20 (clang-format) + 80-col Rocq style rules"
	@echo "  cuda-check           Feature-gated CUDA check, clippy, and gate tests"
	@echo "  rocq                 Build rocq/theories/*.v out-of-tree via Dune (rocq/_build/)"
	@echo "  rocq-clean           Remove compiled Rocq/Dune build output under rocq/"
	@echo "  check-axioms         Fail closed on uncommented Admitted/admit./Abort./Axiom/Parameter/Conjecture"
	@echo "  check-axioms-strict  Same as check-axioms, plus require Qed. in every rocq/theories/*.v file"
	@echo "  check-assumptions    Run Print Assumptions on all 73 headline Layer 1 theorems"
	@echo "  check-rocq-switch    Verify installed opam packages match rocq/atome-rocq.opam.switch"
	@echo "  check-bridge-map     Verify doc/BRIDGE-MAP.md matches Rocq theorems and live harnesses"
	@echo "  check-creusot-warnings Lock Creusot frontend warning census (0/0)"
	@echo "  check-status-claims  Verify README/BRIDGE-MAP status claims match live counts"
	@echo "  export-mox-k-check   Verify rocq/theories/MoxKCoeffs.v matches Carbajo (2001) SHA-256"
	@echo "  export-opgraph-flocq Regenerate rocq/theories/OpgraphFlocqAst.v from live opgraph mirrors"
	@echo "  export-opgraph-flocq-check Verify rocq/theories/OpgraphFlocqAst.v matches live opgraph SHA-256"
	@echo "  layer2               Test, clippy, Creusot-replay, and Kani-check layer2_rust/ (host_audit)"
	@echo "  opgraph              Clippy + C++20 <-> Rust symbolic ExprDag tests on all 6 live CUDA kernels"
	@echo "  faial-drf            Run Faial DRF verification across all 6 .cu kernel files (80 kernels)"
	@echo "  deny                 Check advisories, bans, licenses, and sources (cargo-deny)"
	@echo "  machete              Check for unused dependencies (cargo-machete)"
	@echo "  package-check        Package all 14 workspace crates (--no-verify --allow-dirty)"
	@echo "  check-all            Run fmt-check, rocq, check-rocq-switch, check-axioms-strict, check-assumptions, check-bridge-map, export-mox-k-check, export-opgraph-flocq-check, layer2, clippy, doc-check, test, test-no-sfr, cuda-check, opgraph, deny, machete, package-check"
	@echo "  feature-powerset     Test all 85 feature combinations (cargo-hack --feature-powerset)"
	@echo "  asan-io              AddressSanitizer on atome-io"
	@echo "  cuda-sanitize        NVIDIA compute-sanitizer (GPU hosts only)"
	@echo "  nextest              Run tests via cargo-nextest plus doc-tests"
	@echo "  msrv-check           Verify declared rust-version (cargo-msrv)"
	@echo "  semver-check         Check public API semver compatibility"
	@echo "  cov                  Generate lcov.info coverage report (cargo-llvm-cov)"
	@echo "  careful              Run tests with extra nightly stdlib/UB checks"
	@echo "  fuzz-smoke           60s smoke fuzz of JSON/ATGTT/HDF5 parsers"
	@echo "  creusot              Replay all 140 Creusot proofs in atome-nuclear-kernel"
	@echo "  kani                 Run all 52 crate Kani harnesses (37 kernel + 2 data + 13 continuous-mc)"
	@echo "  docs-specs           Compile ATOME-SPEC-01/02 PDFs to export/"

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
	cd layer2_rust && cargo fmt --all
	cd opgraph && cargo fmt --all
	cd crates/atome-continuous-mc/opgraph && cargo fmt --all
	cd scripts/export_mox_k && cargo fmt --all

fmt-check:
	cargo fmt --all -- --check
	cd layer2_rust && cargo fmt --all -- --check
	cd opgraph && cargo fmt --all -- --check
	cd crates/atome-continuous-mc/opgraph && cargo fmt --all -- --check
	cd scripts/export_mox_k && cargo fmt --all -- --check
	./scripts/check_rust_style.sh
	./scripts/check_cuda_style.sh
	./scripts/check_cpp_style.sh
	./scripts/check_rocq_style.sh

cuda-check:
	cargo check -p atome-cuda --features cuda --locked
	cargo clippy -p atome-cuda --features cuda --all-targets -- -D warnings
	cargo check -p atome-cli --no-default-features --features cuda --locked
	cargo clippy -p atome-cli --no-default-features --features cuda --all-targets -- -D warnings
	cargo test -p atome-cli --no-default-features --features cuda cuda_feature_gate --locked
	cargo check -p atome-continuous-mc --features cuda --locked
	cargo clippy -p atome-continuous-mc --features cuda --all-targets -- -D warnings
	cargo test -p atome-continuous-mc --features cuda --lib --locked

rocq:
	@if command -v dune >/dev/null 2>&1 && command -v rocq >/dev/null 2>&1; then \
		cd rocq && dune build; \
	elif command -v opam >/dev/null 2>&1 && opam switch list --color=never --short 2>/dev/null | grep -qx "$(ROCQ_SWITCH)"; then \
		cd rocq && opam exec --switch="$(ROCQ_SWITCH)" -- dune build; \
	else \
		echo "error: neither 'dune'+'rocq' in PATH nor opam switch '$(ROCQ_SWITCH)' found."; \
		echo "Provision an isolated opam switch (see rocq/README.md) before running 'make rocq'."; \
		exit 1; \
	fi

rocq-clean:
	rm -rf rocq/_build
	find rocq -type f \( -name '*.vo' -o -name '*.vok' -o -name '*.vos' -o -name '*.glob' -o -name '.*.aux' -o -name '.*.cache' -o -name 'Makefile.coq*' \) -delete

check-axioms:
	./scripts/check_rocq_axioms.sh

check-axioms-strict:
	./scripts/check_rocq_axioms.sh --strict

check-assumptions:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_assumptions.sh

check-rocq-switch:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_switch.sh

check-bridge-map:
	./scripts/check_bridge_map.sh

check-trusted:
	./scripts/check_trusted_count.sh

check-creusot-warnings:
	./scripts/check_creusot_warnings.sh

check-status-claims:
	./scripts/check_status_claims.sh

export-mox-k-check:
	cargo run --manifest-path scripts/export_mox_k/Cargo.toml -- --check

export-opgraph-flocq:
	cargo run --manifest-path opgraph/Cargo.toml --bin export_opgraph_flocq

export-opgraph-flocq-check:
	cargo run --manifest-path opgraph/Cargo.toml --bin export_opgraph_flocq -- --check

layer2:
	cd layer2_rust && cargo test --workspace
	cd layer2_rust && cargo clippy --workspace --all-targets -- -D warnings
	cd layer2_rust && cargo creusot --replay
	@if command -v cargo-kani >/dev/null 2>&1; then \
		cd layer2_rust && cargo +stable kani --workspace --output-format terse; \
	else \
		echo "note: cargo-kani not installed; skipping Kani check"; \
	fi

opgraph:
	cargo clippy --manifest-path opgraph/Cargo.toml --all-targets -- -D warnings
	cargo test --manifest-path opgraph/Cargo.toml -- --nocapture
	cargo clippy --manifest-path crates/atome-continuous-mc/opgraph/Cargo.toml --all-targets -- -D warnings
	cargo test --manifest-path crates/atome-continuous-mc/opgraph/Cargo.toml -- --nocapture

faial-drf:
	./scripts/check_faial_drf.sh

creusot:
	cargo creusot --replay -p atome-nuclear-kernel

kani:
	cargo +stable kani -p atome-nuclear-kernel -j --output-format terse
	cargo +stable kani -p atome-data -j --output-format terse
	cargo +stable kani -p atome-continuous-mc -j --output-format terse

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
	CMC_BIN=$$(cargo test --no-run -p atome-continuous-mc --features cuda --lib --message-format=json \
		| grep -o '"executable":"[^"]*atome_continuous_mc-[^"]*"' | tail -n 1 | cut -d'"' -f4); \
	test -n "$$BIN" && test -x "$$BIN" || { echo "error: failed to locate atome-cuda test binary" >&2; exit 1; }; \
	test -n "$$CMC_BIN" && test -x "$$CMC_BIN" || { echo "error: failed to locate atome-continuous-mc test binary" >&2; exit 1; }; \
	for B in "$$BIN" "$$CMC_BIN"; do \
		echo "==> compute-sanitizer memcheck ($$B)"; \
		ATOME_REQUIRE_GPU=1 compute-sanitizer --tool memcheck --error-exitcode=1 "$$B" --test-threads=1; \
		echo "==> compute-sanitizer racecheck ($$B)"; \
		ATOME_REQUIRE_GPU=1 compute-sanitizer --tool racecheck --racecheck-report=hazard --error-exitcode=1 "$$B" --test-threads=1; \
		echo "==> compute-sanitizer synccheck ($$B)"; \
		ATOME_REQUIRE_GPU=1 compute-sanitizer --tool synccheck --error-exitcode=1 "$$B" --test-threads=1; \
		echo "==> compute-sanitizer initcheck ($$B)"; \
		ATOME_REQUIRE_GPU=1 compute-sanitizer --tool initcheck --error-exitcode=1 "$$B" --test-threads=1; \
	done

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
	cargo package --workspace --exclude atome-continuous-mc --exclude atome-reactor-rt --no-verify --allow-dirty

check-all: fmt-check check-trusted check-status-claims check-creusot-warnings rocq check-rocq-switch check-axioms-strict check-assumptions check-bridge-map export-mox-k-check export-opgraph-flocq-check layer2 clippy doc-check test test-no-sfr cuda-check opgraph faial-drf deny machete package-check

docs-specs:
	mkdir -p export
	typst compile --root doc/specs doc/specs/main_physics.typ export/main_physics.pdf
	typst compile --root doc/specs doc/specs/main_numerics.typ export/main_numerics.pdf
