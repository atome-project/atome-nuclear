#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs `Print Assumptions` on every headline Layer 1 theorem compiled by Dune
# under rocq/_build/default/theories/ and fails closed if any assumption
# appears outside standard Rocq/Flocq/Interval classical-reals axioms or if
# the exact audited theorem count drifts from EXPECTED_THEOREMS.
# Never writes temporary files into rocq/ or rocq/theories/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_THEORIES="${ROOT_DIR}/rocq/_build/default/theories"
ROCQ_SWITCH="${ROCQ_SWITCH:-atome-rocq}"
EXPECTED_THEOREMS="${EXPECTED_THEOREMS:-73}"

if [[ ! -d "${BUILD_THEORIES}" ]]; then
  echo "error: Dune build output not found at '${BUILD_THEORIES}' — run 'make rocq' first." >&2
  exit 1
fi

ROCQ_ASSUMPTIONS_TIMEOUT="${ROCQ_ASSUMPTIONS_TIMEOUT:-300}"

run_rocq_compile() {
  local vfile="$1"
  local outfile="$2"
  python3 - "${BUILD_THEORIES}" "${ROCQ_SWITCH}" "${vfile}" "${outfile}" "${ROCQ_ASSUMPTIONS_TIMEOUT}" <<'PY'
import os, shutil, subprocess, sys

build_theories, rocq_switch, vfile, outfile, timeout_s = sys.argv[1:6]
timeout = int(timeout_s)

if shutil.which("rocq"):
    cmd = ["rocq", "compile", "-Q", build_theories, "AtomeNuclear", vfile]
elif shutil.which("coqc"):
    cmd = ["coqc", "-Q", build_theories, "AtomeNuclear", vfile]
elif shutil.which("opam"):
    switches = subprocess.run(
        ["opam", "switch", "list", "--color=never", "--short"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    if rocq_switch not in switches:
        print(f"error: opam switch '{rocq_switch}' not found.", file=sys.stderr)
        sys.exit(1)
    cmd = [
        "opam", "exec", f"--switch={rocq_switch}", "--", "sh", "-c",
        "if command -v rocq >/dev/null 2>&1; then rocq compile -Q \"$1\" AtomeNuclear \"$2\"; else coqc -Q \"$1\" AtomeNuclear \"$2\"; fi",
        "_", build_theories, vfile,
    ]
else:
    print(f"error: neither 'rocq'/'coqc' nor opam switch '{rocq_switch}' found.", file=sys.stderr)
    sys.exit(1)

try:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
except subprocess.TimeoutExpired as exc:
    partial = exc.stdout or ""
    if isinstance(partial, bytes):
        partial = partial.decode("utf-8", errors="replace")
    with open(outfile, "w", encoding="utf-8") as f:
        f.write(partial)
    print(f"error: Rocq assumptions probe timed out after {timeout}s (override with ROCQ_ASSUMPTIONS_TIMEOUT).", file=sys.stderr)
    sys.exit(124)

with open(outfile, "w", encoding="utf-8") as f:
    f.write(proc.stdout)
if proc.returncode != 0:
    sys.stderr.write(proc.stdout)
    sys.exit(proc.returncode)
PY
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

PROBE_FILE="${TMP_DIR}/_assumption_probe.v"
cat > "${PROBE_FILE}" <<'EOF'
From AtomeNuclear Require Import
  MoxKCoeffs
  L1_1a_ChebyshevBase
  L1_1b_ChebyshevBounds
  L1_2_ZaiCodec
  L1_3_Bateman
  L1_4_CramCtrl
  L1_5_Damping
  L1_6_Stall
  L1_7_PcqmCtrl
  L1_8_Axial
  L1_9_WaterSaltEos
  L1_10_MocBurnup
  L1_12_SelfShielding
  OpgraphFlocqAst.

Print Assumptions mox_k_coeffs_panel_count.
Print Assumptions mox_k_coeffs_all_len10.
Print Assumptions clenshaw_deg9_eq_chebyshev_sum.
Print Assumptions eval_panel_horner_eq_clenshaw.
Print Assumptions chebyshev_mox_k_f64_eval_error.
Print Assumptions mox_k_all_panels_sum_abs_le_10.
Print Assumptions mox_k_analytic_lower_bound.
Print Assumptions chebyshev_mox_k_approx_error_1e12.
Print Assumptions chebyshev_mox_k_total_within_1e8K.
Print Assumptions chebyshev_mox_k_end_to_end_within_1e8K.
Print Assumptions cheb_T_lipschitz_deg9.
Print Assumptions chebyshev_mox_k_end_to_end_with_u_err_within_1e8K.

Print Assumptions zai_encode_bounds.
Print Assumptions zai_encode_valid_physical.
Print Assumptions zai_decode_encode_roundtrip.
Print Assumptions zai_encode_decode_roundtrip.
Print Assumptions zai_encode_injective.
Print Assumptions zai_physical_lfp_disjoint.

Print Assumptions clamp_nonneg_ge_zero.
Print Assumptions clamp_loss_ge_zero.
Print Assumptions clamp_exact_accounting.
Print Assumptions clamp_idempotent.
Print Assumptions clamp_list_all_nonneg.
Print Assumptions clamp_list_exact_conservation.
Print Assumptions clamp_list_sum_monotone_bound.
Print Assumptions clamp_nonneg_f64_exact.

Print Assumptions cram_half_order_spec.
Print Assumptions cram_total_solves_pos.
Print Assumptions cram_substep_pos.
Print Assumptions cram_substep_reconstruct.

Print Assumptions damping_level_next_bounds.
Print Assumptions damping_calm_3_restores_zero.
Print Assumptions damping_omega_step_exact.
Print Assumptions damping_omega_b64_exact.

Print Assumptions progress_best_cycle_le.
Print Assumptions no_progress_latency_exact.
Print Assumptions picard_stop_below_sound.
Print Assumptions picard_round_off_floor_nonneg.

Print Assumptions pcqm_eta_denom_pos.
Print Assumptions pcqm_accept_next_dt_in_bounds.
Print Assumptions pcqm_halve_strictly_decreases.
Print Assumptions pcqm_halve_terminates_below_min.
Print Assumptions bdf2_coeffs_consistency_and_signs.
Print Assumptions bdf2_exact_on_quadratics.

Print Assumptions axial_zone_layers_exact_sum.
Print Assumptions axial_zone_layers_all_pos_and_sym.
Print Assumptions axial_zone_layers_proportional_bounds.
Print Assumptions axial_zone_layers_uniform_mult20.

Print Assumptions water_subcooled_density_pos.
Print Assumptions water_enthalpy_strictly_increasing.
Print Assumptions helium_ideal_density_pos.
Print Assumptions salt_flibe_density_pos_and_decreasing.
Print Assumptions salt_nafzrf4_density_pos_and_decreasing.
Print Assumptions salt_arrhenius_viscosity_pos.
Print Assumptions lead_density_pos_and_decreasing.
Print Assumptions adf_ratio_bounds_and_identity.
Print Assumptions boron_bracket_midpoint_preserves.
Print Assumptions boron_bracket_halving_terminates.

Print Assumptions moc_cyclic_spacing_pos_and_le.
Print Assumptions moc_attenuation_factor_bounds.
Print Assumptions moc_flux_update_nonneg.
Print Assumptions shuffle_map_bijection_count_eq.
Print Assumptions cooling_decay_nucleon_conservation.

Print Assumptions carlvik_sigma_e_bounds.
Print Assumptions subgroup_eff_2_bounds.
Print Assumptions subgroup_eff_2_monotone_s0.
Print Assumptions sph_clamp_bounds_pos.

Print Assumptions opgraph_flocq_ast_count.
Print Assumptions opgraph_all_consts_binary64_format.
Print Assumptions opgraph_sp3_axpy_real_eq.
Print Assumptions opgraph_clad_k_real_pos.
Print Assumptions opgraph_sp3_axpy_rnd_format.
Print Assumptions opgraph_clad_k_rnd_format.
EOF

OUT_FILE="${TMP_DIR}/assumptions.out"
run_rocq_compile "${PROBE_FILE}" "${OUT_FILE}"

python3 - "${OUT_FILE}" "${EXPECTED_THEOREMS}" <<'PY'
import pathlib
import re
import sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
expected_count = int(sys.argv[2])

ALLOWED_STDLIB_PREFIXES = (
    "ClassicalDedekindReals.",
    "Classical_Prop.",
    "Classical_Pred_Type.",
    "FunctionalExtensionality.",
    "IndefiniteDescription.",
    "ProofIrrelevance.",
    "Choice.",
    "Epsilon.",
    "RelationalChoice.",
    "Logic.",
    "Stdlib.Reals.",
    "Coq.Reals.",
    "Stdlib.Logic.",
    "Coq.Logic.",
)

ALLOWED_PRIM_PREFIXES = (
    "PrimFloat.",
    "FloatAxioms.",
    "PrimInt63.",
    "Uint63Axioms.",
    "Sint63Axioms.",
    "PrimArray.",
)

ALLOWED_EXACT = {
    "classic",
    "functional_extensionality_dep",
    "constructive_indefinite_description",
    "sig_forall_dec",
    "sig_not_dec",
    "dependent_unique_choice",
    "proof_irrelevance",
}

def classify(name: str) -> str:
    if name.startswith("AtomeNuclear."):
        return "FORBIDDEN"
    if name in ALLOWED_EXACT or name.startswith(ALLOWED_STDLIB_PREFIXES):
        return "OK-STDLIB"
    if name.startswith(ALLOWED_PRIM_PREFIXES):
        return "OK-PRIM"
    if any(tok in name for tok in (
        "ClassicalDedekindReals",
        "functional_extensionality",
        "constructive_indefinite_description",
        "sig_forall_dec",
        "sig_not_dec",
        "proof_irrelevance",
    )):
        return "OK-STDLIB"
    return "FORBIDDEN"

lines = text.splitlines()
stdlib_axioms = set()
prim_prefix_counts = {}
disallowed = []
closed_count = 0
stdlib_only_count = 0
prim_count = 0
in_axioms = False
cur_uses_prim = False

def finish_block():
    global stdlib_only_count, prim_count, in_axioms, cur_uses_prim
    if in_axioms:
        if cur_uses_prim:
            prim_count += 1
        else:
            stdlib_only_count += 1
    in_axioms = False
    cur_uses_prim = False

for line in lines:
    stripped = line.strip()
    if stripped == "Closed under the global context":
        finish_block()
        closed_count += 1
        continue
    if stripped == "Axioms:":
        finish_block()
        in_axioms = True
        cur_uses_prim = False
        continue
    if in_axioms:
        if not stripped:
            finish_block()
            continue
        m = re.match(r"^([A-Za-z0-9_'.]+)\s*:", stripped)
        if m:
            ax = m.group(1)
            cat = classify(ax)
            if cat == "OK-STDLIB":
                stdlib_axioms.add(ax)
            elif cat == "OK-PRIM":
                cur_uses_prim = True
                prefix = ax.split(".", 1)[0] + ".*"
                prim_prefix_counts.setdefault(prefix, set()).add(ax)
            else:
                disallowed.append(ax)

finish_block()
total_checked = closed_count + stdlib_only_count + prim_count
print(
    f"checked {total_checked} headline theorems "
    f"({closed_count} closed, {stdlib_only_count} stdlib-classical, {prim_count} stdlib-classical+kernel-prim)"
)
if stdlib_axioms:
    print("stdlib classical-reals axioms:")
    for ax in sorted(stdlib_axioms):
        print(f"  [OK-STDLIB] {ax}")
if prim_prefix_counts:
    print("kernel machine primitives (coq-interval reflection):")
    for prefix in sorted(prim_prefix_counts):
        print(f"  [OK-PRIM]   {prefix} ({len(prim_prefix_counts[prefix])} symbols)")
if disallowed:
    print("disallowed axioms:")
    for ax in sorted(set(disallowed)):
        print(f"  [FORBIDDEN] {ax}")

if disallowed:
    print(f"FAIL: {len(disallowed)} disallowed axiom(s)", file=sys.stderr)
    sys.exit(1)
if total_checked != expected_count:
    print(
        f"FAIL: expected exactly {expected_count} audited headline theorems, found {total_checked}",
        file=sys.stderr,
    )
    sys.exit(1)

print("PASS: zero custom or unapproved axioms, exact theorem count verified.")
PY
