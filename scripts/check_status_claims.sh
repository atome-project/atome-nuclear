#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Drift detector for hand-maintained status claims in atome-nuclear docs.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(".")
issues = 0

def strip_coq_comments(src: str) -> str:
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
            if depth == 0:
                out.append(src[i])
            elif src[i] == "\n":
                out.append("\n")
            i += 1
    return "".join(out)

qed_re = re.compile(r"\bQed\s*\.")
qed = sum(len(qed_re.findall(strip_coq_comments(p.read_text(encoding="utf-8"))))
          for p in sorted((root / "rocq/theories").glob("*.v")))

assump = (root / "scripts/check_rocq_assumptions.sh").read_text(encoding="utf-8")
theorems = len(re.findall(r"^Print Assumptions\s+", assump, flags=re.MULTILINE))

kani_crates = 0
for p in sorted((root / "crates").rglob("*.rs")):
    if "target" in p.parts:
        continue
    kani_crates += len(re.findall(r"#\[kani::proof\]", p.read_text(encoding="utf-8")))

kani_layer2 = 0
for p in sorted((root / "layer2_rust").rglob("*.rs")):
    if "target" in p.parts:
        continue
    kani_layer2 += len(re.findall(r"#\[kani::proof\]", p.read_text(encoding="utf-8")))

kani_total = kani_crates + kani_layer2
coma_kernel = sum(1 for p in (root / "verif").rglob("*.coma"))
coma_layer2 = sum(1 for p in (root / "layer2_rust").rglob("*.coma") if "target" not in p.parts)
cu_core = len(list((root / "crates/atome-cuda/kernels").glob("*.cu")))
cu_cmc = len(list((root / "crates/atome-continuous-mc/kernels").glob("*.cu")))
cu_rt = len(list((root / "crates/atome-reactor-rt/kernels").glob("*.cu")))

cwarn_txt = (root / "scripts/check_creusot_warnings.sh").read_text(encoding="utf-8")
m_cw = re.search(r"^EXPECTED_TOTAL=(\d+)", cwarn_txt, flags=re.MULTILINE)
cwarn = int(m_cw.group(1)) if m_cw else -1

readme = (root / "README.md").read_text(encoding="utf-8")
bridge = (root / "doc/BRIDGE-MAP.md").read_text(encoding="utf-8")

checks = [
    (f"{qed}` total `Qed.`" in readme or f"{qed} Qed." in readme, f"README.md missing live Qed. total ({qed})"),
    (f"{theorems}/{theorems}" in readme, f"README.md missing '{theorems}/{theorems}' theorems"),
    (f"{theorems}/{theorems}" in bridge, f"doc/BRIDGE-MAP.md missing '{theorems}/{theorems}' theorems"),
    (f"`{coma_kernel}`" in readme, f"README.md missing atome-nuclear-kernel .coma count ({coma_kernel})"),
    (f"`{coma_layer2}`" in readme, f"README.md missing layer2 .coma count ({coma_layer2})"),
    (f"`{kani_total}`" in readme, f"README.md missing total Kani count ({kani_total})"),
    (cwarn >= 0, "scripts/check_creusot_warnings.sh missing EXPECTED_TOTAL"),
    (cu_core == 6, f"expected 6 core .cu files in atome-cuda/kernels, found {cu_core}"),
]
for ok, msg in checks:
    if not ok:
        print(f"check_status_claims: {msg}", file=sys.stderr)
        issues += 1

if issues:
    print(f"check_status_claims: {issues} drifted claim(s)", file=sys.stderr)
    sys.exit(1)

print(
    f"check_status_claims: OK "
    f"(qed={qed} theorems={theorems} kani={kani_crates}+{kani_layer2}={kani_total} "
    f"coma={coma_kernel}+{coma_layer2} cwarn={cwarn} cu={cu_core}+{cu_cmc}+{cu_rt})"
)
PY
