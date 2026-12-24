#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Structural and formatting style checker for opgraph C++20 files (79-col BDE layout).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

awk_prog='
BEGIN {
    issues = 0
    banners = 0
    files = 0
    file_banners = 0
}
FNR == 1 {
    if (files > 0 && file_banners == 0) {
        printf "%s: missing 79-column section banner\n", prev_file
        issues++
    }
    prev_file = FILENAME
    files++
    file_banners = 0
    delete seen_banner

    line1 = $0
    sub(/\r$/, "", line1)
    if (line1 != "// SPDX-License-Identifier: MIT") {
        printf "%s:1: missing or wrong SPDX header\n", FILENAME
        issues++
    }
    next
}
{
    line = $0
    sub(/\r$/, "", line)

    # Exact 79-column canonical single-line section banners (no dashed dividers)
    if (line ~ /^\/\/ -+ \/\/$/) {
        printf "%s:%d: forbidden dashed divider in C++20 file (use single-line `// - <name> section ... - //`)\n", FILENAME, FNR
        issues++
        next
    }
    if (line ~ /^\/\/ - .* - \/\/$/) {
        banners++
        file_banners++
        if (length(line) != 79) {
            printf "%s:%d: banner length %d != 79\n", FILENAME, FNR, length(line)
            issues++
        }
        if (line !~ /^\/\/ - [a-z][a-z ]* section +- \/\/$/) {
            printf "%s:%d: non-canonical C++20 banner (expected `// - <name> section ... - //`): %s\n", FILENAME, FNR, line
            issues++
        } else {
            key = line
            sub(/^\/\/ - /, "", key)
            sub(/ +- \/\/$/, "", key)
            if (key in seen_banner) {
                printf "%s:%d: duplicate C++20 section banner `%s` (first at line %d)\n", FILENAME, FNR, key, seen_banner[key]
                issues++
            } else {
                seen_banner[key] = FNR
            }
        }
        next
    }
}
END {
    if (files > 0 && file_banners == 0) {
        printf "%s: missing 79-column section banner\n", prev_file
        issues++
    }
    printf "AUDITED %d C++20 files, %d banners, %d issues\n", files, banners, issues
    exit (issues > 0 ? 1 : 0)
}
'

cpp_files=(
    "opgraph/cpp/expr_dag.h"
    "opgraph/cpp/opgraph_harness.cpp"
)

awk "$awk_prog" "${cpp_files[@]}"

REQUIRED_CLANG_FORMAT_MAJOR="${ATOME_CLANG_FORMAT_MAJOR:-23}"
CLANG_FORMAT_BIN="${CLANG_FORMAT:-}"
if [[ -z "$CLANG_FORMAT_BIN" ]]; then
    if command -v "clang-format-${REQUIRED_CLANG_FORMAT_MAJOR}" >/dev/null 2>&1; then
        CLANG_FORMAT_BIN="clang-format-${REQUIRED_CLANG_FORMAT_MAJOR}"
    elif command -v clang-format >/dev/null 2>&1; then
        CLANG_FORMAT_BIN="clang-format"
    fi
fi

if [[ -n "$CLANG_FORMAT_BIN" ]]; then
    cf_ver="$("$CLANG_FORMAT_BIN" --version 2>/dev/null || true)"
    cf_major=""
    if [[ "$cf_ver" =~ version[[:space:]]+([0-9]+)\. ]]; then
        cf_major="${BASH_REMATCH[1]}"
    fi
    if [[ "$cf_major" == "$REQUIRED_CLANG_FORMAT_MAJOR" ]]; then
        "$CLANG_FORMAT_BIN" --style=file --dry-run --Werror "${cpp_files[@]}"
    elif [[ "${ATOME_REQUIRE_CLANG_FORMAT:-0}" == "1" ]]; then
        echo "error: ${CLANG_FORMAT_BIN} major '${cf_major:-unknown}' != required ${REQUIRED_CLANG_FORMAT_MAJOR} (${cf_ver})" >&2
        exit 1
    else
        echo "note: ${CLANG_FORMAT_BIN} (${cf_ver:-unknown}) != pinned major ${REQUIRED_CLANG_FORMAT_MAJOR}; skipping clang-format check"
    fi
elif [[ "${ATOME_REQUIRE_CLANG_FORMAT:-0}" == "1" ]]; then
    echo "error: clang-format ${REQUIRED_CLANG_FORMAT_MAJOR} not found and ATOME_REQUIRE_CLANG_FORMAT=1" >&2
    exit 1
else
    echo "note: clang-format not found on PATH; skipping clang-format check"
fi
