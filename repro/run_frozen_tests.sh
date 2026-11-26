#!/usr/bin/env bash
# Run the frozen research repository's own test suite (93 tests) from this package.
# Three tests are deselected because they need environment the public package cannot provide.
# They test provenance gates, not the statistics:
#   test_provenance_serialization_records_runtime_configs_and_input_hash  - needs a git checkout of the research repo
#   test_valid_hash_and_mismatch_hard_failure                              - needs the embargoed preregistration file
#   test_v4_blind_audit_rejects_the_post_outcome_working_tree              - needs the embargoed preregistration file
# Expected on the author's machine: 90 passed, 3 deselected.
set -euo pipefail
PY="${1:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cd "$HERE/frozen_repo"
PYTHONDONTWRITEBYTECODE=1 "$PY" -B -m pytest -p no:cacheprovider -q --basetemp="$TMP/t" tests \
  --deselect tests/test_confirmation_runner.py::test_provenance_serialization_records_runtime_configs_and_input_hash \
  --deselect tests/test_preregistration_hash.py::test_valid_hash_and_mismatch_hard_failure \
  --deselect tests/test_v4_audit.py::test_v4_blind_audit_rejects_the_post_outcome_working_tree
