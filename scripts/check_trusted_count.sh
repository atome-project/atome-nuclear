#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Enforces zero #[trusted] Creusot bypass attributes across crates/ and layer2_rust/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# Match attribute tokens (#[trusted] or #[creusot::trusted]), ignoring prose/doc lines.
hits="$(grep -rnE '^[[:space:]]*#\[[[:space:]]*(creusot_contracts::|creusot_std::|creusot::)?trusted[[:space:]]*\]' \
    --include='*.rs' crates layer2_rust || true)"

if [[ -n "${hits}" ]]; then
    echo "FAIL: disallowed #[trusted] attribute(s) found:" >&2
    echo "${hits}" >&2
    exit 1
fi

echo "PASS: 0 #[trusted] attributes across crates/ and layer2_rust/"
