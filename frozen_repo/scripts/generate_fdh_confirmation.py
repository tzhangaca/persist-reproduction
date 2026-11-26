#!/usr/bin/env python3
"""Generate the frozen FDH confirmation artifact exactly once."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fp_persistence.fdh_generation import generate_fdh_confirmation  # noqa: E402


if __name__ == "__main__":
    metadata = generate_fdh_confirmation(
        preregistration_path=ROOT / "preregistration" / "analysis_spec_frozen_v3.md",
        repository_path=ROOT / "data" / "raw" / "fdh" / "fraud-detection-handbook",
        notebook_path=ROOT / "data" / "raw" / "fdh" / "fraud-detection-handbook" / "Chapter_3_GettingStarted" / "SimulatedDataset.ipynb",
        manifest_path=ROOT / "configs" / "implementation_manifest.yaml",
        output_path=ROOT / "data" / "generated" / "fdh" / "fdh_confirmation.csv",
        metadata_path=ROOT / "data" / "generated" / "fdh" / "fdh_confirmation_metadata.json",
    )
    print("FDH artifact generated and hashed.")
    print(f"Output: data/generated/fdh/{metadata['output_filename']}")
    print(f"SHA256: {metadata['output_sha256']}")
    print("Metadata: data/generated/fdh/fdh_confirmation_metadata.json")
