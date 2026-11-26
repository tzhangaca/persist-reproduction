#!/usr/bin/env python3
"""Verify the immutable preregistration artifact."""

import hashlib
from pathlib import Path

EXPECTED = "63038e6e41cb26ecbdd831f1e720ced1426c075f6c6dd5dfe0c7d7e300a25c71"
TARGET = Path(__file__).resolve().parents[1] / "preregistration" / "analysis_spec_frozen_v3.md"


def verify(path: Path = TARGET) -> str:
    """Hard-fail on a digest mismatch."""
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != EXPECTED:
        raise SystemExit(f"FATAL preregistration SHA256 mismatch: {actual}")
    return actual


if __name__ == "__main__":
    print(f"OK SHA256={verify()}")

