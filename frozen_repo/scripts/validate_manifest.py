#!/usr/bin/env python3
"""Print frozen-constant validity and per-environment readiness."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fp_persistence.config import load_manifest  # noqa: E402
from fp_persistence.validation import validate_manifest  # noqa: E402


if __name__ == "__main__":
    result = validate_manifest(load_manifest(ROOT / "configs" / "implementation_manifest.yaml"))
    print(f"Frozen scientific constants: {'VALID' if result.constants_valid else 'INVALID'}")
    for environment, ready in result.readiness.items():
        print(f"{environment}: {'READY' if ready else 'NOT READY'}")
    for error in result.errors:
        print(f"ERROR: {error}")
    for path in result.unresolved:
        print(f"UNSET: {path}")
    raise SystemExit(0 if result.constants_valid else 1)

