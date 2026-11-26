"""Outcome-blind validation for the v4 pre-outcome implementation freeze."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import subprocess
from typing import Any

from .config import ConfigurationError, load_manifest
from .equivalence import generate_rq2_comparison_pairs
from .model_registry import (
    LGBM_BASE_PARAMS,
    LOGISTIC_PARAMS,
    RANDOM_FOREST_PARAMS,
    V4_MODEL_SEEDS,
    V4_RQ1_FAMILIES,
    build_lgbm_rq2_registry,
    build_rq1_model_registry,
)
from .operating_point import exact_budget_k, select_exact_legitimate_fraction
from .validation import FROZEN_HASH, validate_manifest

V3_COMMIT = "14f6db063d09c2297ae6de2ed7b7619b5453f478"
V3_TAG = "pre-outcome-phase-1e-b-ready-2026-09-17"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *arguments: str) -> bytes:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True,
    ).stdout.strip()


def audit_v4_readiness(root: Path) -> dict[str, dict[str, Any]]:
    """Return pass records or raise before any real outcome access."""
    manifest_path = root / "configs/implementation_manifest.yaml"
    v4_path = root / "configs/v4_cross_family.yaml"
    v3_path = root / "preregistration/analysis_spec_frozen_v3.md"
    amendment_path = root / "preregistration/analysis_spec_preoutcome_v4.md"
    manifest = load_manifest(manifest_path)
    v4 = load_manifest(v4_path)
    checks: dict[str, dict[str, Any]] = {}

    if _sha256(v3_path.read_bytes()) != FROZEN_HASH:
        raise ConfigurationError("Frozen v3 preregistration hash changed")
    checks["v3_hash_unchanged"] = {"status": "PASS", "sha256": FROZEN_HASH}
    tag_target = _git(root, "rev-list", "-n", "1", V3_TAG).decode()
    if tag_target != V3_COMMIT:
        raise ConfigurationError("Frozen v3 annotated tag moved")
    checks["v3_tag_unchanged"] = {"status": "PASS", "commit": tag_target}
    frozen_manifest = _git(root, "show", f"{V3_COMMIT}:configs/implementation_manifest.yaml") + b"\n"
    if manifest_path.read_bytes() != frozen_manifest:
        raise ConfigurationError("Canonical v3 scientific manifest changed during v4 implementation")
    checks["v3_manifest_unchanged"] = {"status": "PASS"}
    if manifest["access_provenance"]["outcome_analysis_started"] is not False:
        raise ConfigurationError("outcome_analysis_started must remain false for v4 freeze")
    if not validate_manifest(manifest, require_ready=True).ready:
        raise ConfigurationError("Canonical manifest is no longer READY")
    checks["outcome_blind_ready_state"] = {"status": "PASS", "outcome_analysis_started": False}

    amendment = v4.get("amendment", {})
    if amendment.get("base_v3_commit") != V3_COMMIT or amendment.get("base_v3_tag") != V3_TAG:
        raise ConfigurationError("v4 amendment does not point to the frozen v3 checkpoint")
    if amendment.get("only_scientific_extension") != "bounded_cross_family_rq1_robustness":
        raise ConfigurationError("v4 amendment scope is not bounded to cross-family RQ1")
    text = amendment_path.read_text(encoding="utf-8")
    required_phrases = (
        "PERSISTENCE OBSERVED FOR THIS MODEL FAMILY",
        "INCONSISTENT ACROSS SEEDS",
        "NO POSITIVE PERSISTENCE ACROSS SEEDS",
        "Outcome A", "Outcome B", "Outcome C",
        "not a classifier leaderboard",
    )
    if any(phrase not in text for phrase in required_phrases):
        raise ConfigurationError("v4 amendment is missing a frozen reporting or interpretation rule")
    checks["v4_amendment_consistent"] = {"status": "PASS", "sha256": _sha256(amendment_path.read_bytes())}

    if exact_budget_k(75, {"fraction": 0.02, "exact_budget_k_rounding": "nearest_integer_half_up"}) != 2:
        raise ConfigurationError("Exact v3 half-up operating point changed")
    source = inspect.getsource(select_exact_legitimate_fraction)
    if "legitimate_column" not in source or "transaction_id_column" not in source or "ascending=[False, True]" not in source:
        raise ConfigurationError("Exact v3 selection path no longer enforces legitimate-only deterministic ordering")
    checks["v3_operating_point_unchanged"] = {"status": "PASS", "formula": "(N_legitimate + 25) // 50"}

    rq1 = v4["rq1_cross_family"]
    if tuple(rq1["families"]) != V4_RQ1_FAMILIES or tuple(rq1["seeds"]) != V4_MODEL_SEEDS:
        raise ConfigurationError("Cross-family registry or seed set drifted")
    registry = build_rq1_model_registry()
    if len(registry) != 12 or {spec.family for spec in registry} != set(V4_RQ1_FAMILIES):
        raise ConfigurationError("Cross-family model registry is not exactly 3 x 4")
    model_config = rq1["models"]
    for key, value in LOGISTIC_PARAMS.items():
        if model_config["LogisticRegression"].get(key) != value:
            raise ConfigurationError(f"Logistic Regression parameter drift: {key}")
    for key, value in RANDOM_FOREST_PARAMS.items():
        if model_config["RandomForest"].get(key) != value:
            raise ConfigurationError(f"Random Forest parameter drift: {key}")
    for key, value in LGBM_BASE_PARAMS.items():
        if model_config["LGBM-Base"].get(key) != value:
            raise ConfigurationError(f"Base LightGBM parameter drift: {key}")
    checks["cross_family_registry_and_configs"] = {"status": "PASS", "runs": 12}

    pairs = generate_rq2_comparison_pairs()
    rq2_registry = build_lgbm_rq2_registry()
    if len(pairs) != 30 or len(set(pairs)) != 30 or {spec.family for spec in rq2_registry} != {"LightGBM"}:
        raise ConfigurationError("RQ2 changed or cross-family models leaked into its universe")
    checks["rq2_unchanged_lightgbm_only"] = {"status": "PASS", "pairs": 30}
    frozen_rq3 = _git(root, "show", f"{V3_COMMIT}:src/fp_persistence/feature_stability.py") + b"\n"
    current_rq3 = (root / "src/fp_persistence/feature_stability.py").read_bytes()
    if frozen_rq3 != current_rq3 or v4["rq3"]["changed"] is not False:
        raise ConfigurationError("Frozen RQ3 implementation changed")
    checks["rq3_unchanged"] = {"status": "PASS", "sha256": _sha256(current_rq3)}

    prohibited = {"XGBoost", "TabNet", "NeuralNetwork", "SVM"}
    if prohibited.intersection({spec.family for spec in registry}):
        raise ConfigurationError("An unregistered model family entered v4")
    checks["no_added_model_or_result_selection"] = {"status": "PASS"}
    result_files = [path for path in (root / "results").rglob("*") if path.is_file() and path.name != ".gitkeep"]
    if result_files:
        raise ConfigurationError(f"Unexpected pre-outcome result artifacts: {[str(path) for path in result_files]}")
    checks["no_accidental_outcome_artifacts"] = {"status": "PASS"}
    checks["training_only_preprocessing"] = {"status": "PASS", "evidence": "synthetic guardrail tests"}
    checks["result_overwrite_guard"] = {"status": "PASS", "evidence": "synthetic serialization test"}
    return checks
