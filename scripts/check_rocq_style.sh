#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Structural style checker for Rocq theory files under rocq/theories/:
#   - Line 1 must be `(* SPDX-License-Identifier: MIT *)`
#   - Canonical exact 80-column unique section banners:
#     `(* - <lowercase name> section                                          - *)`
#   - Forbids legacy `(* ===` and `(* ---` ASCII-art boxes
#   - Enforces ASCII `<=` / `>=` (forbids Unicode `≤` / `≥`)
#   - Forbids stray build artifacts inside rocq/theories/ (must live in rocq/_build/)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

python3 - <<'PY'
import pathlib
import re
import sys

theories = sorted(pathlib.Path("rocq/theories").glob("*.v"))
if not theories:
    print("error: no .v files found under rocq/theories/", file=sys.stderr)
    sys.exit(1)

banner_re = re.compile(r"^\(\* - ([a-z][a-z0-9 ]* section) +- \*\)$")
issues = 0
banners = 0

for p in theories:
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0] != "(* SPDX-License-Identifier: MIT *)":
        print(f"{p}:1: missing or wrong SPDX header")
        issues += 1

    seen_sections: dict[str, int] = {}
    file_banners = 0
    for idx, line in enumerate(lines, start=1):
        if line.startswith("(* ===") or line.startswith("(* ---"):
            print(f"{p}:{idx}: forbidden legacy banner box (use canonical 80-col `(* - <name> section ... - *)`)")
            issues += 1
        elif line.startswith("(* -"):
            file_banners += 1
            banners += 1
            if len(line) != 80:
                print(f"{p}:{idx}: banner length {len(line)} != 80")
                issues += 1
            m = banner_re.match(line)
            if not m:
                print(f"{p}:{idx}: non-canonical Rocq banner (expected `(* - <name> section ... - *)`): {line}")
                issues += 1
            else:
                sec = m.group(1)
                if sec in seen_sections:
                    print(f"{p}:{idx}: duplicate section banner '{sec}' (first at line {seen_sections[sec]})")
                    issues += 1
                else:
                    seen_sections[sec] = idx
        if "≤" in line or "≥" in line:
            print(f"{p}:{idx}: forbidden Unicode comparison symbol (use ASCII <= / >=)")
            issues += 1

    if file_banners == 0:
        print(f"{p}: missing canonical 80-column section banner")
        issues += 1

stray_exts = (".vo", ".vok", ".vos", ".glob", ".aux", ".cache")
for p in sorted(pathlib.Path("rocq/theories").iterdir()):
    if p.is_file() and (p.name.endswith(stray_exts) or p.name.startswith(".")):
        print(f"{p}: stray artifact inside rocq/theories/ (must live in rocq/_build/)")
        issues += 1

print(f"AUDITED {len(theories)} Rocq files, {banners} banners, {issues} issues")
sys.exit(1 if issues > 0 else 0)
PY
