#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Verifies that the installed opam packages in ROCQ_SWITCH (or active opam switch)
# match the exact versions pinned in rocq/atome-rocq.opam.switch.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCK_FILE="${ROOT_DIR}/rocq/atome-rocq.opam.switch"
ROCQ_SWITCH="${ROCQ_SWITCH:-atome-rocq}"
REQUIRE_ROCQ="${ATOME_REQUIRE_ROCQ:-0}"

if [[ ! -f "${LOCK_FILE}" ]]; then
  echo "error: switch lock file not found: ${LOCK_FILE}" >&2
  exit 1
fi

if ! command -v opam >/dev/null 2>&1; then
  if [[ "${REQUIRE_ROCQ}" == "1" ]]; then
    echo "error: opam not found (ATOME_REQUIRE_ROCQ=1)" >&2
    exit 1
  fi
  echo "note: opam not found; skipping Rocq switch check (see rocq/README.md)"
  exit 0
fi

SWITCH_ARGS=()
OPAM_SWITCHES="$(opam switch list --color=never --short 2>/dev/null || true)"
if grep -qx "${ROCQ_SWITCH}" <<< "${OPAM_SWITCHES}"; then
  SWITCH_ARGS=(--switch="${ROCQ_SWITCH}")
elif [[ "${REQUIRE_ROCQ}" == "1" ]]; then
  echo "error: opam switch '${ROCQ_SWITCH}' not found (ATOME_REQUIRE_ROCQ=1)" >&2
  exit 1
fi

INSTALLED_OUT="$(opam list "${SWITCH_ARGS[@]}" --color=never --installed --short --columns=name,version)"

python3 - "${LOCK_FILE}" "${INSTALLED_OUT}" <<'PY'
import pathlib
import re
import sys

lock_text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
installed_lines = sys.argv[2].splitlines()

tracked = [
    "rocq-core",
    "rocq-runtime",
    "rocq-prover",
    "rocq-stdlib",
    "coq-flocq",
    "coq-interval",
    "coq-coquelicot",
    "rocq-mathcomp-ssreflect",
    "rocq-bignums",
    "dune",
]

# Extract installed section entries from opam switch export
m_inst = re.search(r"installed:\s*\[(.*?)\]", lock_text, flags=re.DOTALL)
if not m_inst:
    print("error: could not find 'installed:' section in switch lock", file=sys.stderr)
    sys.exit(1)

locked = {}
for tok in re.findall(r'"([^"]+)"', m_inst.group(1)):
    if "." in tok:
        name, ver = tok.split(".", 1)
        if name in tracked:
            locked[name] = ver

installed = {}
for line in installed_lines:
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    parts = line.split()
    if len(parts) >= 2 and parts[0] in tracked:
        installed[parts[0]] = parts[1]

errors = []
for pkg in tracked:
    want = locked.get(pkg)
    got = installed.get(pkg)
    if want is None:
        errors.append(f"{pkg}: missing from rocq/atome-rocq.opam.switch")
    elif got != want:
        errors.append(f"{pkg}: lock={want}, installed={got!r}")
    else:
        print(f"PASS  {pkg:<26} {got}")

if errors:
    for err in errors:
        print(f"FAIL  {err}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: all {len(tracked)} tracked opam packages match rocq/atome-rocq.opam.switch")
PY
