#!/usr/bin/env python3
"""Run the outcome-blind v4 implementation audit."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fp_persistence.v4_audit import audit_v4_readiness  # noqa: E402


if __name__ == "__main__":
    print(json.dumps(audit_v4_readiness(ROOT), indent=2, sort_keys=True))
