#!/usr/bin/env python3
"""Guarded deterministic v4 confirmation runner."""

import argparse
from datetime import datetime, timezone
import json
import traceback
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fp_persistence.config import ConfigurationError, load_manifest  # noqa: E402
from fp_persistence.confirmation import execute_real_confirmation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=("sparkov", "fraud_detection_handbook", "ibm"), required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(ROOT / "configs" / "implementation_manifest.yaml")
    v4 = load_manifest(ROOT / "configs" / "v4_cross_family.yaml")
    if v4.get("amendment", {}).get("only_scientific_extension") != "bounded_cross_family_rq1_robustness":
        raise SystemExit("Frozen v4 amendment is absent or invalid")
    if v4.get("rq1_cross_family", {}).get("families") != ["LogisticRegression", "RandomForest", "LGBM-Base"]:
        raise SystemExit("Frozen v4 family registry mismatch")
    if v4.get("rq2", {}).get("total_pairs") != 30 or v4.get("rq2", {}).get("cross_family_models_prohibited") is not True:
        raise SystemExit("Frozen LightGBM-only RQ2 configuration mismatch")
    try:
        execute_real_confirmation(
            ROOT,
            environment=args.environment,
            input_paths=args.data,
            output_dir=args.output_dir,
            manifest=manifest,
        )
    except Exception as error:
        phase2_root = (ROOT / "results" / "phase2").resolve()
        resolved_output = args.output_dir.resolve()
        safe_error_path = resolved_output != phase2_root and resolved_output.is_relative_to(phase2_root)
        if safe_error_path and not args.output_dir.exists():
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / "execution_error.json").write_text(
                json.dumps(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                        "scientific_specification_changed": False,
                        "real_outcome_may_have_been_accessed": bool(
                            manifest.get("access_provenance", {}).get("outcome_analysis_started")
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                ) + "\n",
                encoding="utf-8",
            )
        raise SystemExit(str(error)) from error
    print(f"Confirmation complete: {args.environment} -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
