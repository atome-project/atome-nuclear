#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Fail-closed scanner checking Rocq files under rocq/theories/ for uncommented
# Admitted, admit., Axiom, Parameter, or Conjecture declarations.
# Handles UTF-8 Unicode notation (`∀`, `∃`, `→`, `↔`, `∧`, `∨`, `¬`, `≤`, `≥`, `≠`, `λ`, `×`).
#
# Usage:
#   ./scripts/check_rocq_axioms.sh           # Allow comment-only scaffolds (0 Admitted)
#   ./scripts/check_rocq_axioms.sh --strict  # Also require >= 1 'Qed.' in every *.v file

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
THEORIES_DIR="${ROOT_DIR}/rocq/theories"
STRICT=0

for arg in "$@"; do
  case "${arg}" in
    --strict) STRICT=1 ;;
    -h|--help)
      echo "usage: $0 [--strict]"
      exit 0
      ;;
    *)
      echo "error: unknown option '${arg}'" >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${THEORIES_DIR}" ]]; then
  echo "error: rocq theories directory not found: ${THEORIES_DIR}" >&2
  exit 1
fi

python3 - "${THEORIES_DIR}" "${STRICT}" <<'PY'
import pathlib
import re
import sys

theories_dir = pathlib.Path(sys.argv[1])
strict = sys.argv[2] == "1"
files = sorted(theories_dir.glob("*.v"))

if not files:
    print(f"error: no .v files found in {theories_dir}", file=sys.stderr)
    sys.exit(1)

def strip_coq_comments(src: str) -> str:
    """Strip nested Coq/Rocq (* ... *) comments while preserving line numbers."""
    out = []
    depth = 0
    i = 0
    n = len(src)
    while i < n:
        if src[i:i+2] == "(*":
            depth += 1
            i += 2
        elif depth > 0 and src[i:i+2] == "*)":
            depth -= 1
            i += 2
        else:
            ch = src[i]
            if depth == 0:
                out.append(ch)
            elif ch == "\n":
                out.append("\n")
            i += 1
    if depth != 0:
        raise ValueError("unterminated (* ... *) comment")
    return "".join(out)

forbidden_re = re.compile(
    r"(^|[\s;.(])(Admitted\s*\.|admit\s*\.|Abort\s*\.|Axiom\b|Axioms\b|Parameter\b|Parameters\b|Conjecture\b)"
)
qed_re = re.compile(r"\bQed\s*\.")

errors = 0
total_qed = 0
scaffold_files = 0

for path in files:
    raw = path.read_text(encoding="utf-8")
    try:
        code = strip_coq_comments(raw)
    except ValueError as exc:
        print(f"ERROR {path.name}: {exc}", file=sys.stderr)
        errors += 1
        continue

    bad_hits = []
    for lineno, line in enumerate(code.splitlines(), start=1):
        m = forbidden_re.search(line)
        if m:
            bad_hits.append((lineno, m.group(2).strip()))

    qed_count = len(qed_re.findall(code))
    total_qed += qed_count
    is_scaffold = len(code.strip()) == 0 and qed_count == 0
    if is_scaffold:
        scaffold_files += 1

    if bad_hits:
        errors += 1
        for lineno, tok in bad_hits:
            print(f"FAIL  {path.name}:{lineno}: forbidden '{tok}'", file=sys.stderr)
    elif strict and qed_count == 0:
        errors += 1
        print(f"FAIL  {path.name}: strict mode requires >= 1 'Qed.' proof (found 0)", file=sys.stderr)
    else:
        status = "scaffold (0 Admitted)" if is_scaffold else f"ok ({qed_count} Qed.)"
        print(f"PASS  {path.name}: {status}")

print(
    f"summary: {len(files)} file(s), {total_qed} Qed., "
    f"{scaffold_files} scaffold(s), {errors} error(s)"
)
sys.exit(1 if errors else 0)
PY
