#!/usr/bin/env bash
# Lightweight smoke test (synthetic only; a few minutes; no FDH data; no network).
#   1. identity of the frozen code and package files, and the runtime versions;
#   2. known-answer test of the frozen statistic (exact enumeration vs analytic vs Monte Carlo);
#   3. the exact frozen training/evaluation program end to end on an 800-row synthetic fixture
#      (28 fitted models, 30 RQ2 pairs, RQ3 - tiny replicate counts; NOT a paper result);
#   4. the comparison script on the bundled expected record against itself (must be bitwise).
# Usage: bash repro/smoke_test.sh [python]
set -euo pipefail
PY="${1:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export PYTHONDONTWRITEBYTECODE=1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "== 1/4 identity"; "$PY" -B repro/verify_identity.py > "$TMP/identity.json" || { cat "$TMP/identity.json"; exit 2; }
grep -q '"IDENTITY_VERIFIED"' "$TMP/identity.json" && echo "IDENTITY_VERIFIED"
echo "== 2/4 known-answer test"; "$PY" -B repro/known_answer_test.py | grep '"status"'
echo "== 3/4 frozen program on synthetic fixture"; "$PY" -B tools/run_frozen_synthetic_demo.py | grep -E '"status"|total_fitted'
echo "== 4/4 comparison self-check"; "$PY" -B repro/compare_to_published.py --reproduced expected/results.json --out "$TMP/self.json" | grep '"verdict"'
echo "SMOKE_TEST_PASS"
