#!/usr/bin/env python3
"""Run the label-blind Phase 1E-B execution-readiness audit."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fp_persistence.config import load_manifest  # noqa: E402
from fp_persistence.execution_audit import (  # noqa: E402
    audit_fdh,
    audit_ibm,
    audit_sparkov,
    verify_code_architecture,
    verify_runtime,
)


def main() -> int:
    manifest = load_manifest(ROOT / "configs" / "implementation_manifest.yaml")
    sparkov = manifest["datasets"]["sparkov"]
    ibm = manifest["datasets"]["ibm"]
    fdh = manifest["datasets"]["fraud_detection_handbook"]
    report = {
        "runtime": {"status": "PASS", "interpreter": sys.executable, "versions": verify_runtime()},
        "code_architecture": verify_code_architecture(ROOT, manifest),
        "environments": {
            "sparkov": audit_sparkov(
                (ROOT / "data/raw/sparkov/fraudTrain.csv", ROOT / "data/raw/sparkov/fraudTest.csv"),
                tuple(item["sha256"] for item in sparkov["source_artifacts"]),
            ),
            "ibm": audit_ibm(
                ROOT / ibm["source_artifacts"]["extracted_csv"]["path"],
                ROOT / ibm["source_artifacts"]["archive"]["path"],
                ibm["source_artifacts"]["extracted_csv"]["sha256"],
                ibm["source_artifacts"]["archive"]["sha256"],
            ),
            "fraud_detection_handbook": audit_fdh(
                ROOT / fdh["generator"]["generated_data_path"],
                ROOT / fdh["generator"]["generated_metadata_path"],
                fdh["generator"]["generated_data_hash"],
            ),
        },
        "outcome_analysis_started": manifest["access_provenance"]["outcome_analysis_started"],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
