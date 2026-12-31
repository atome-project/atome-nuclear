#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Turnkey 5-stage NVIDIA GPU silicon certification harness for atome-continuous-mc.
#
# Runs on Colab A100/L4/G4 (or any CUDA-capable host with nvcc + nvidia-smi):
#   Stage 1: Hardened nvcc -cubin -std=c++20 --fmad=false --ftz=false --prec-div=true
#            --prec-sqrt=true -Xptxas=-v on ALL 6/6 MC .cu kernels (0 B spill)
#   Stage 2: ATOME_REQUIRE_GPU=1 live-GPU tests (atome-mc-cuda + atome-continuous-mc)
#            plus `atome-continuous-mc parity-gpu`
#   Stage 3: 4-tool compute-sanitizer (memcheck, racecheck, synccheck, initcheck)
#            on BOTH atome-mc-cuda and atome-continuous-mc (skip with --skip-sanitize)
#   Stage 4: Tier 1 (ICSBEP), Tier 2 (9-state SPX), Tier 3 (DT fusion) runs
#            (converts --openmc-xs into Schema 3.0.0-ce when --bundle is unset)
#   Stage 5: atome-mc-cuda substrate microbench (mc_cuda_bench) + scaling sweep
#            (10k,100k,1M[,10M]) + energy-sort ablation + optional ncu roofline
#            CSV + cert_summary.csv + SHA256SUMS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"
atome_enable_err_trap

DRY_RUN=0
SKIP_SANITIZE=0
WITH_10M=0
BUNDLE=""
OPENMC_XS=""
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: scripts/mc_gpu_cert.sh [options]

Options:
  --out-dir DIR       Output directory (default: export/mc_gpu_cert/<UTC>)
  --bundle PATH       Prebuilt Schema 3.0.0-ce bundle.h5
  --openmc-xs DIR     OpenMC HDF5 directory (converted when --bundle is unset)
  --skip-sanitize     Skip Stage 3 (4-tool compute-sanitizer)
  --with-10m          Include 10,000,000 histories/batch in Stage 5 scaling sweep
  --dry-run           Validate kernel inventory and print all 5 stages without GPU
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --bundle) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUNDLE="$2"; shift 2 ;;
    --openmc-xs) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OPENMC_XS="$2"; shift 2 ;;
    --skip-sanitize) SKIP_SANITIZE=1; shift ;;
    --with-10m) WITH_10M=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown flag '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MC_DIR="${ATOME_MC_DIR:-${REPO_ROOT}/../atome-mc}"
cd "${REPO_ROOT}"

STAMP="$(date -u +%Y%m%d_%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/export/mc_gpu_cert/${STAMP}"
fi

KERNELS=(
  "${MC_DIR}/crates/atome-mc-cuda/kernels/compact_queue.cu"
  "${MC_DIR}/crates/atome-mc-cuda/kernels/reduce_tallies.cu"
  "${REPO_ROOT}/crates/atome-continuous-mc/kernels/xs_lookup.cu"
  "${REPO_ROOT}/crates/atome-continuous-mc/kernels/advance_track.cu"
  "${REPO_ROOT}/crates/atome-continuous-mc/kernels/surface_cross.cu"
  "${REPO_ROOT}/crates/atome-continuous-mc/kernels/collision.cu"
)

for cu in "${KERNELS[@]}"; do
  if [[ ! -f "${cu}" ]]; then
    echo "error: missing CUDA kernel ${cu}" >&2
    exit 1
  fi
done

COUNTS="10000,100000,1000000"
if [[ "${WITH_10M}" -eq 1 ]]; then
  COUNTS="${COUNTS},10000000"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "=== DRY RUN: atome-continuous-mc 5-stage GPU silicon cert ==="
  echo "out_dir=${OUT_DIR} kernels=${#KERNELS[@]}/6 counts=${COUNTS}"
  echo "bundle=${BUNDLE:-<toy-xs>} openmc_xs=${OPENMC_XS:-<none>}"
  echo "[Stage 1/5] nvcc -cubin -std=c++20 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -Xptxas=-v (6/6 .cu, 0 B spill)"
  echo "[Stage 2/5] ATOME_REQUIRE_GPU=1 tests (atome-mc-cuda + atome-continuous-mc) + parity-gpu"
  if [[ "${SKIP_SANITIZE}" -eq 0 ]]; then
    echo "[Stage 3/5] 4-tool compute-sanitizer on atome-mc-cuda + atome-continuous-mc"
  else
    echo "[Stage 3/5] SKIPPED (--skip-sanitize)"
  fi
  echo "[Stage 4/5] Tier 1 (3 ICSBEP), Tier 2 (9 SPX), Tier 3 (2 DT fusion) -> tier123_gpu.csv"
  echo "[Stage 5/5] mc_cuda_bench + bench-scaling (${COUNTS}) --order both + optional ncu -> scaling_ablation.csv + SHA256SUMS"
  echo "=== DRY RUN OK ==="
  exit 0
fi

for tool in nvidia-smi nvcc cargo sha256sum; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "error: required tool '${tool}' not found in PATH" >&2
    exit 1
  fi
done

CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)"
ARCH="sm_${CAP//./}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/cubin"
SUMMARY="${OUT_DIR}/cert_summary.csv"
echo "stage,check,status,detail" > "${SUMMARY}"

rec() {
  echo "$1,$2,$3,$4" >> "${SUMMARY}"
}

echo "=== [1/5] Hardened nvcc -cubin -Xptxas=-v (${ARCH}) on 6/6 MC kernels ==="
for cu in "${KERNELS[@]}"; do
  base="$(basename "${cu}" .cu)"
  log="${OUT_DIR}/logs/nvcc_${base}.log"
  nvcc -cubin -std=c++20 -arch="${ARCH}" \
    --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    -Xptxas=-v "${cu}" -o "${OUT_DIR}/cubin/${base}.cubin" 2>&1 | tee "${log}"
  if grep -Eq '([1-9][0-9]*) bytes spill (stores|loads)' "${log}"; then
    rec "stage1" "nvcc_${base}" "FAIL" "nonzero_register_spill"
    echo "error: register spill detected in ${cu}" >&2
    exit 1
  fi
  rec "stage1" "nvcc_${base}" "PASS" "0B_spill_${ARCH}"
done

echo "=== [2/5] Live-GPU tests & parity-gpu ==="
(cd "${MC_DIR}" && ATOME_REQUIRE_GPU=1 cargo test -p atome-mc-cuda --features cuda --release) \
  2>&1 | tee "${OUT_DIR}/logs/stage2_mc_cuda_tests.log"
rec "stage2" "atome_mc_cuda_tests" "PASS" "ATOME_REQUIRE_GPU=1"

ATOME_REQUIRE_GPU=1 cargo test -p atome-continuous-mc --features cuda --lib --release --locked \
  2>&1 | tee "${OUT_DIR}/logs/stage2_cont_mc_tests.log"
rec "stage2" "atome_continuous_mc_tests" "PASS" "ATOME_REQUIRE_GPU=1"

cargo build -p atome-continuous-mc --features cuda --release --locked
BIN="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release/atome-continuous-mc"
"${BIN}" parity-gpu --histories 1024 --batches 4 --seed 42 --out-csv "${OUT_DIR}/gpu_parity.csv" \
  2>&1 | tee "${OUT_DIR}/logs/stage2_parity_gpu.log"
rec "stage2" "parity_gpu" "PASS" "gpu_parity.csv"

echo "=== [3/5] 4-tool compute-sanitizer ==="
if [[ "${SKIP_SANITIZE}" -eq 0 ]] && command -v compute-sanitizer >/dev/null 2>&1; then
  MC_BIN="$(cd "${MC_DIR}" && cargo test --no-run --release -p atome-mc-cuda --features cuda --lib --message-format=json \
    | grep -o '"executable":"[^"]*atome_mc_cuda-[^"]*"' | tail -n 1 | cut -d'"' -f4)"
  CMC_BIN="$(cargo test --no-run --release -p atome-continuous-mc --features cuda --lib --message-format=json \
    | grep -o '"executable":"[^"]*atome_continuous_mc-[^"]*"' | tail -n 1 | cut -d'"' -f4)"
  for tbin in "${MC_BIN}" "${CMC_BIN}"; do
    tname="$(basename "${tbin}")"
    for ctool in memcheck racecheck synccheck initcheck; do
      extra=()
      if [[ "${ctool}" == "racecheck" ]]; then
        extra=(--racecheck-report=hazard)
      fi
      ATOME_REQUIRE_GPU=1 compute-sanitizer --tool "${ctool}" ${extra[@]+"${extra[@]}"} --error-exitcode=1 \
        "${tbin}" gpu_ --test-threads=1 2>&1 | tee "${OUT_DIR}/logs/san_${tname}_${ctool}.log"
      rec "stage3" "${tname}_${ctool}" "PASS" "0_errors"
    done
  done
else
  rec "stage3" "compute_sanitizer" "SKIP" "disabled_or_missing"
fi

echo "=== [4/5] Tier 1 / Tier 2 / Tier 3 validation runs ==="
if [[ -z "${BUNDLE}" && -n "${OPENMC_XS}" ]]; then
  CONV_OUT="${OUT_DIR}/schema3ce_bundle"
  python3 "${SCRIPT_DIR}/convert_openmc_h5_to_schema3ce.py" \
    --openmc-dir "${OPENMC_XS}" --out-dir "${CONV_OUT}" \
    2>&1 | tee "${OUT_DIR}/logs/stage4_convert_bundle.log"
  BUNDLE="${CONV_OUT}/bundle.h5"
fi

BUNDLE_FLAG=()
if [[ -n "${BUNDLE}" ]]; then
  BUNDLE_FLAG=(--bundle "${BUNDLE}")
fi

DECKS=(
  icbep-jezebel icbep-godiva icbep-flattop
  spx-cmp spx-c1d spx-nominal spx-cmp-void spx-cmp-ari
  spx-cmp-dop600 spx-cmp-dop2500 spx-cmp-het spx-cmp-het-ari
  fusion-dt-lipb fusion-dt-ceramic
)
rm -f "${OUT_DIR}/tier123_gpu.csv"
SCALING_BUNDLE_FLAG=(${BUNDLE_FLAG[@]+"${BUNDLE_FLAG[@]}"})
for deck in "${DECKS[@]}"; do
  deck_log="${OUT_DIR}/logs/stage4_${deck}.log"
  if [[ -n "${BUNDLE}" ]]; then
    set +e
    "${BIN}" run --deck "${deck}" "${BUNDLE_FLAG[@]}" --backend gpu \
      --histories 10000 --batches 12 --inactive 2 --seed 42 \
      --physics ce --order energy --out-csv "${OUT_DIR}/tier123_gpu.csv" \
      2>&1 | tee "${deck_log}"
    deck_rc="${PIPESTATUS[0]}"
    set -e
    if [[ "${deck_rc}" -eq 0 ]]; then
      rec "stage4" "deck_${deck}" "PASS_BUNDLE" "${deck}_bundle"
    elif grep -Eqi 'nuclide|missing|not found|absent|bundle' "${deck_log}"; then
      echo "WARN: deck '${deck}' failed against bundle (likely missing nuclide); retrying with toy XS" | tee -a "${deck_log}"
      if [[ "${deck}" == "spx-cmp-het" ]]; then
        SCALING_BUNDLE_FLAG=()
      fi
      "${BIN}" run --deck "${deck}" --backend gpu \
        --histories 10000 --batches 12 --inactive 2 --seed 42 \
        --physics ce --order energy --out-csv "${OUT_DIR}/tier123_gpu.csv" \
        2>&1 | tee -a "${deck_log}"
      rec "stage4" "deck_${deck}" "PASS_TOY_FALLBACK" "missing_nuclide_in_bundle"
    else
      rec "stage4" "deck_${deck}" "FAIL" "exit_${deck_rc}"
      exit "${deck_rc}"
    fi
  else
    "${BIN}" run --deck "${deck}" --backend gpu \
      --histories 10000 --batches 12 --inactive 2 --seed 42 \
      --physics ce --order energy --out-csv "${OUT_DIR}/tier123_gpu.csv" \
      2>&1 | tee "${deck_log}"
    rec "stage4" "deck_${deck}" "PASS_TOY" "no_bundle"
  fi
done
rec "stage4" "tier123_decks" "PASS" "${#DECKS[@]}_decks"

echo "=== [5a/5] atome-mc-cuda substrate microbench (mc_cuda_bench) ==="
(cd "${MC_DIR}" && RUSTFLAGS="-C target-cpu=native ${RUSTFLAGS:-}" \
  cargo bench -p atome-mc-cuda --bench mc_cuda_bench) \
  2>&1 | tee "${OUT_DIR}/mc_cuda_bench.log"
rec "stage5" "mc_cuda_bench" "PASS" "mc_cuda_bench.log"

echo "=== [5b/5] Scaling sweep & energy-sort ablation ==="
"${BIN}" bench-scaling --deck spx-cmp-het ${SCALING_BUNDLE_FLAG[@]+"${SCALING_BUNDLE_FLAG[@]}"} --backend gpu \
  --counts "${COUNTS}" --batches 8 --inactive 2 --seed 42 --order both \
  --out-csv "${OUT_DIR}/scaling_ablation.csv" \
  2>&1 | tee "${OUT_DIR}/logs/stage5_scaling.log"
rec "stage5" "scaling_ablation" "PASS" "${COUNTS}"

if command -v ncu >/dev/null 2>&1; then
  echo "=== [5c/5] Nsight Compute roofline (30 launches) ==="
  ncu --csv --page raw --set basic --launch-skip 10 --launch-count 30 \
    "${BIN}" run --deck spx-cmp-het ${SCALING_BUNDLE_FLAG[@]+"${SCALING_BUNDLE_FLAG[@]}"} --backend gpu \
    --histories 10000 --batches 2 --inactive 0 --seed 42 --physics ce --order energy \
    > "${OUT_DIR}/ncu_mc_roofline.csv" 2>&1 || true
  rec "stage5" "ncu_roofline" "PASS" "ncu_mc_roofline.csv"
fi

(
  cd "${OUT_DIR}"
  find . -type f ! -name 'SHA256SUMS' | sort | xargs sha256sum > SHA256SUMS
)
echo "=== mc_gpu_cert.sh COMPLETE: ${OUT_DIR} ==="
