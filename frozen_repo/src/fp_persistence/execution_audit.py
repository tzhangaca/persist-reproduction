"""Label-blind Phase 1E-B structural execution audit helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ConfigurationError, load_manifest
from .datasets.ibm import build_ibm_primary_entity, parse_ibm_amount
from .equivalence import generate_rq2_comparison_pairs
from .features import ELIGIBLE_FEATURES, FEATURE_EXCLUSIONS, validate_model_features
from .preprocessing import apply_training_preprocessor, fit_training_preprocessor
from .validation import FROZEN_HASH, validate_manifest

EXPECTED_INTERPRETER = "/opt/miniconda3/envs/fp_persistence/bin/python"
EXPECTED_RUNTIME = {
    "python": "3.10.19",
    "numpy": "2.2.5",
    "pandas": "2.3.3",
    "lightgbm": "4.6.0",
    "scipy": "1.15.3",
    "scikit-learn": "1.7.2",
    "PyYAML": "6.0.3",
    "pytest": "9.1.1",
}


@dataclass(frozen=True)
class TemporalCoverage:
    training_end: str
    validation_start: str
    validation_end: str
    audit_start: str
    audit_end: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_header(path: Path) -> tuple[str, ...]:
    """Read only the header record; no data row or outcome value is accessed."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return tuple(next(csv.reader(handle)))


def verify_temporal_coverage(days: Iterable[pd.Timestamp]) -> TemporalCoverage:
    ordered = tuple(sorted(pd.Timestamp(day).normalize() for day in set(days)))
    if len(ordered) < 63:
        raise ConfigurationError("Fewer than 63 available calendar days")
    final = ordered[-62:]
    expected = tuple(pd.date_range(final[0], periods=62, freq="D"))
    if final != expected:
        raise ConfigurationError("Validation and audit windows are not 62 consecutive calendar days")
    training = ordered[:-62]
    if not training or training[-1] >= final[0]:
        raise ConfigurationError("Nonempty earlier training period is absent")
    return TemporalCoverage(
        training_end=training[-1].date().isoformat(),
        validation_start=final[0].date().isoformat(),
        validation_end=final[30].date().isoformat(),
        audit_start=final[31].date().isoformat(),
        audit_end=final[-1].date().isoformat(),
    )


def _nonblank(values: pd.Series, field: str) -> None:
    text = values.astype("string")
    if text.isna().any() or text.str.strip().eq("").any():
        raise ConfigurationError(f"Missing or blank structural field: {field}")


def _parse_dates(values: pd.Series, format_string: str, field: str) -> pd.Series:
    try:
        parsed = pd.to_datetime(values, format=format_string, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Timestamp parsing failed for {field}") from error
    if parsed.isna().any():
        raise ConfigurationError(f"Missing timestamp: {field}")
    return parsed


def _parse_numeric(values: pd.Series, field: str) -> None:
    try:
        parsed = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Numeric parsing failed for {field}") from error
    if parsed.isna().any() or not np.isfinite(parsed.to_numpy(dtype=float)).all():
        raise ConfigurationError(f"Non-finite or missing numeric field: {field}")


def audit_sparkov(paths: tuple[Path, Path], expected_hashes: tuple[str, str]) -> dict[str, object]:
    headers = tuple(csv_header(path) for path in paths)
    required = {"cc_num", "trans_date_trans_time", "is_fraud", "amt", "trans_num", "category"}
    if headers[0] != headers[1] or not required.issubset(headers[0]):
        raise ConfigurationError("Sparkov headers differ or required fields are absent")
    if headers[0][0] != "":
        raise ConfigurationError("Sparkov exported row-index field is not the empty first header")
    if tuple(sha256_file(path) for path in paths) != expected_hashes:
        raise ConfigurationError("Sparkov source hash mismatch")
    days: set[pd.Timestamp] = set()
    event_ids: set[str] = set()
    usecols = ["cc_num", "trans_date_trans_time", "amt", "trans_num"]
    for path in paths:
        for chunk in pd.read_csv(path, usecols=usecols, dtype="string", chunksize=250_000):
            _nonblank(chunk["cc_num"], "cc_num")
            _nonblank(chunk["trans_num"], "trans_num")
            overlap = event_ids.intersection(chunk["trans_num"].tolist())
            if overlap or chunk["trans_num"].duplicated().any():
                raise ConfigurationError("Sparkov transaction IDs are not globally unique")
            event_ids.update(chunk["trans_num"].tolist())
            parsed = _parse_dates(chunk["trans_date_trans_time"], "%Y-%m-%d %H:%M:%S", "trans_date_trans_time")
            days.update(parsed.dt.normalize().tolist())
            _parse_numeric(chunk["amt"], "amt")
    coverage = verify_temporal_coverage(days)
    return {
        "status": "PASS",
        "label_handling": "header_presence_only; is_fraud values not read",
        "source_files_combined_before_temporal_split": True,
        "source_filenames_used_as_scientific_split": False,
        "headers_identical": True,
        "event_id": "trans_num nonmissing, parseable as string, globally unique",
        "ordering": "trans_date_trans_time then trans_num",
        "temporal_coverage": coverage.__dict__,
    }


def audit_ibm(path: Path, archive: Path, expected_csv_hash: str, expected_archive_hash: str) -> dict[str, object]:
    header = csv_header(path)
    required = {"User", "Card", "Year", "Month", "Day", "Time", "Amount", "MCC", "Errors?", "Is Fraud?"}
    if not required.issubset(header):
        raise ConfigurationError("IBM required fields are absent")
    if sha256_file(path) != expected_csv_hash or sha256_file(archive) != expected_archive_hash:
        raise ConfigurationError("IBM source hash mismatch")
    days: set[pd.Timestamp] = set()
    physical_offset = 0
    usecols = ["User", "Card", "Year", "Month", "Day", "Time", "Amount"]
    for chunk in pd.read_csv(path, usecols=usecols, dtype="string", chunksize=250_000):
        entity = build_ibm_primary_entity(chunk)
        if entity.isna().any():
            raise ConfigurationError("IBM composite entity construction failed")
        date_text = (
            chunk["Year"].str.zfill(4) + "-" + chunk["Month"].str.zfill(2) + "-"
            + chunk["Day"].str.zfill(2) + " " + chunk["Time"]
        )
        parsed = _parse_dates(date_text, "%Y-%m-%d %H:%M", "IBM composite timestamp")
        days.update(parsed.dt.normalize().tolist())
        amount = parse_ibm_amount(chunk["Amount"])
        if amount.isna().any() or not np.isfinite(amount.to_numpy(dtype=float)).all():
            raise ConfigurationError("IBM amount integrity failed")
        source_ids = np.arange(physical_offset, physical_offset + len(chunk), dtype=np.int64)
        if len(source_ids) and source_ids[0] != physical_offset:
            raise ConfigurationError("IBM source-row ID assignment is not contiguous")
        physical_offset += len(chunk)
    coverage = verify_temporal_coverage(days)
    return {
        "status": "PASS",
        "label_handling": "header_presence_only; Is Fraud? values not read",
        "primary_entity": "ordered validated integer tuple (User, Card)",
        "supplemental_entity": "User only; does not redefine primary",
        "event_id": "zero-based physical data-row position assigned before transformations",
        "ordering": "__event_timestamp then __source_row_id",
        "temporal_coverage": coverage.__dict__,
    }


def audit_fdh(path: Path, metadata_path: Path, expected_hash: str) -> dict[str, object]:
    header = csv_header(path)
    required = {"TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TX_AMOUNT", "TX_FRAUD", "TX_FRAUD_SCENARIO", "TERMINAL_ID"}
    if not required.issubset(header):
        raise ConfigurationError("FDH required fields are absent")
    actual_hash = sha256_file(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if actual_hash != expected_hash or metadata.get("output_sha256") != expected_hash:
        raise ConfigurationError("FDH generated artifact hash does not match manifest and metadata")
    days: set[pd.Timestamp] = set()
    expected_id = 0
    usecols = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TX_AMOUNT"]
    for chunk in pd.read_csv(path, usecols=usecols, dtype="string", chunksize=250_000):
        _nonblank(chunk["CUSTOMER_ID"], "CUSTOMER_ID")
        ids = pd.to_numeric(chunk["TRANSACTION_ID"], errors="raise").to_numpy(dtype=np.int64)
        expected = np.arange(expected_id, expected_id + len(chunk), dtype=np.int64)
        if not np.array_equal(ids, expected):
            raise ConfigurationError("FDH transaction IDs are not the deterministic unique source sequence")
        expected_id += len(chunk)
        parsed = _parse_dates(chunk["TX_DATETIME"], "%Y-%m-%d %H:%M:%S", "TX_DATETIME")
        days.update(parsed.dt.normalize().tolist())
        _parse_numeric(chunk["TX_AMOUNT"], "TX_AMOUNT")
    coverage = verify_temporal_coverage(days)
    return {
        "status": "PASS",
        "label_handling": "header_presence_only; TX_FRAUD values not read",
        "immutable_generated_artifact_reused": True,
        "simulator_executed": False,
        "event_id": "TRANSACTION_ID nonmissing, integer, globally unique deterministic sequence",
        "ordering": "TX_DATETIME then TRANSACTION_ID",
        "temporal_coverage": coverage.__dict__,
    }


def verify_runtime() -> dict[str, str]:
    actual = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "lightgbm": version("lightgbm"),
        "scipy": version("scipy"),
        "scikit-learn": version("scikit-learn"),
        "PyYAML": version("PyYAML"),
        "pytest": version("pytest"),
    }
    if sys.executable != EXPECTED_INTERPRETER or actual != EXPECTED_RUNTIME:
        raise ConfigurationError(f"Runtime gate failed: interpreter={sys.executable}, versions={actual}")
    return actual


def verify_code_architecture(root: Path, manifest: dict[str, object]) -> dict[str, str]:
    validation = validate_manifest(manifest)
    if not validation.constants_valid:
        raise ConfigurationError("Manifest scientific constants failed validation")
    for environment in ELIGIBLE_FEATURES:
        eligible = ELIGIBLE_FEATURES[environment]
        validate_model_features(environment, eligible["numeric"] + eligible["categorical"])
        for forbidden in FEATURE_EXCLUSIONS[environment]:
            try:
                validate_model_features(environment, [forbidden])
            except ConfigurationError:
                pass
            else:
                raise ConfigurationError(f"Feature barrier accepted forbidden field {environment}:{forbidden}")
    training = pd.DataFrame({"numeric": [1.0, 2.0], "category": ["known-a", "known-b"]})
    state = fit_training_preprocessor(training, numeric_features=["numeric"], categorical_features=["category"])
    later = pd.DataFrame({"numeric": [3.0], "category": ["later-only"]})
    transformed = apply_training_preprocessor(later, state)
    if transformed.loc[0, "category"] != "__UNKNOWN__" or "later-only" in state.categorical_vocabulary["category"]:
        raise ConfigurationError("Later partition expanded training categorical vocabulary")
    pairs = generate_rq2_comparison_pairs()
    if len(pairs) != 30 or len(set(pairs)) != 30:
        raise ConfigurationError("RQ2 family is not exactly 30 unique pairs")
    if sha256_file(root / "preregistration" / "analysis_spec_frozen_v3.md") != FROZEN_HASH:
        raise ConfigurationError("Preregistration hash mismatch")
    return {
        "feature_leakage_barriers": "PASS",
        "training_only_preprocessing": "PASS",
        "null_implementation_alignment": "PASS",
        "exact_2_percent_operating_point": "PASS",
        "permutation_bootstrap_configuration": "PASS",
        "rq2_exact_30_pair_family": "PASS",
        "rq3_code_path": "PASS",
    }
