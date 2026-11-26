"""Stage N0 analytical conditional-mean oracle for the frozen Stage A fixture."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fp_persistence.config import ConfigurationError, load_manifest
from simulation_validation.src.stage_a import _primary_fixture, _production_summary


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_n0.json"
MANIFEST_PATH = ROOT / "configs" / "implementation_manifest.yaml"
STAGE_A_RESULTS_PATH = ROOT / "simulation_validation" / "outputs" / "stage_a" / "stage_a_results.json"
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_n0"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected a JSON object: {path}")
    return value


def hypergeometric_probability(*, M: int, K: int, n: int, x: int) -> float:
    """Return P(X=x) for X~Hypergeometric(M, n, K) using exact integer combinations."""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (M, K, n, x)):
        raise ConfigurationError("Hypergeometric inputs must be integers")
    if M < 0 or K < 0 or n < 0 or K > M or n > M or x < 0:
        raise ConfigurationError("Invalid hypergeometric dimensions")
    if x > n or x > K or K - x > M - n:
        return 0.0
    return float(math.comb(n, x) * math.comb(M - n, K - x) / math.comb(M, K))


def zero_one_probabilities(*, M: int, K: int, n: int) -> tuple[float, float]:
    """Return within-stratum probabilities of zero and one flags for one entity."""
    if n == 0:
        return 1.0, 0.0
    return (
        hypergeometric_probability(M=M, K=K, n=n, x=0),
        hypergeometric_probability(M=M, K=K, n=n, x=1),
    )


def fixture_sha256(frame: pd.DataFrame) -> str:
    """Hash the exact ordered columns that define the Stage A conditional allocation fixture."""
    columns = [
        "transaction_id", "entity", "legitimate", "calendar_day", "six_hour_block",
        "amount_bin", "false_positive", "final_stratum_id", "fallback_level", "final_stratum_size",
    ]
    payload = frame.loc[:, columns].to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def analytical_oracle(
    frame: pd.DataFrame,
    *,
    exposure_min: int,
    exposure_max: int | None,
    minimum_false_positives: int,
    tolerance: float,
) -> dict[str, Any]:
    """Calculate the exact conditional repeat-FP mean from final strata and realized K_s."""
    if minimum_false_positives != 2:
        raise ConfigurationError("Stage N0 oracle is defined for the frozen repeat-FP threshold of two")
    entity_frame, observed = _production_summary(
        frame,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
    )
    eligible = entity_frame.loc[entity_frame["eligible"]].copy()
    if eligible.empty:
        raise ConfigurationError("Stage A fixture unexpectedly has no eligible entities")

    grouped = tuple(frame.groupby("final_stratum_id", sort=True))
    final_sizes = {str(stratum): int(len(group)) for stratum, group in grouped}
    k_by_stratum = {
        str(stratum): int(group["false_positive"].sum()) for stratum, group in grouped
    }
    entity_results: list[dict[str, Any]] = []
    for entity_row in eligible.sort_values("entity").itertuples(index=False):
        entity = entity_row.entity
        per_stratum: list[dict[str, Any]] = []
        p0_values: list[float] = []
        p1_values: list[float] = []
        n_by_stratum: dict[str, int] = {}
        for stratum, group in grouped:
            stratum_id = str(stratum)
            M = final_sizes[stratum_id]
            K = k_by_stratum[stratum_id]
            n = int(group["entity"].eq(entity).sum())
            p0, p1 = zero_one_probabilities(M=M, K=K, n=n)
            n_by_stratum[stratum_id] = n
            p0_values.append(p0)
            p1_values.append(p1)
            per_stratum.append({
                "final_stratum_id": stratum_id,
                "M_s": M,
                "K_s": K,
                "n_is": n,
                "p0_is": p0,
                "p1_is": p1,
            })
        probability_zero = math.prod(p0_values)
        probability_one = sum(
            p1_values[index] * math.prod(
                p0_values[other] for other in range(len(p0_values)) if other != index
            )
            for index in range(len(p0_values))
        )
        probability_repeat = 1.0 - probability_zero - probability_one
        probabilities = (probability_zero, probability_one, probability_repeat)
        if any(value < -tolerance or value > 1.0 + tolerance for value in probabilities):
            raise ConfigurationError(f"Invalid entity probability for {entity}")
        total_probability = sum(probabilities)
        if abs(total_probability - 1.0) > tolerance:
            raise ConfigurationError(f"Entity probability mass does not sum to one for {entity}")
        if sum(n_by_stratum.values()) != int(entity_row.legitimate_exposure):
            raise ConfigurationError(f"Entity exposure does not match stratum counts for {entity}")
        entity_results.append({
            "entity_id": str(entity),
            "total_eligible_exposure": int(entity_row.legitimate_exposure),
            "n_is_by_final_stratum": n_by_stratum,
            "per_stratum_probabilities": per_stratum,
            "prob_zero_i": probability_zero,
            "prob_one_i": probability_one,
            "prob_repeat_i": probability_repeat,
            "probability_sum": total_probability,
        })
    analytical_mean = sum(row["prob_repeat_i"] for row in entity_results) / len(entity_results)
    return {
        "eligible_entity_count": int(observed.denominator),
        "final_stratum_sizes": final_sizes,
        "K_s": k_by_stratum,
        "analytical_mu_cond": analytical_mean,
        "entity_probabilities": entity_results,
    }


def build_stage_n0_result() -> dict[str, Any]:
    """Build the N0 result from the unchanged Stage A primary fixture and result record."""
    config = _load_json(CONFIG_PATH)
    manifest = load_manifest(MANIFEST_PATH)
    stage_a = _load_json(STAGE_A_RESULTS_PATH)
    tolerance = float(config["validation_tolerance"])
    if tolerance != 1e-12:
        raise ConfigurationError("Stage N0 validation tolerance must remain 1e-12")
    if stage_a["fixture_id"] != config["stage_a_fixture_id"]:
        raise ConfigurationError("Stage A fixture identity does not match the frozen N0 configuration")
    frame = _primary_fixture(manifest["null_reference"]["minimum_stratum_size"])
    oracle = analytical_oracle(
        frame,
        exposure_min=manifest["population"]["primary_legitimate_exposure_min"],
        exposure_max=manifest["population"]["primary_legitimate_exposure_max"],
        minimum_false_positives=manifest["repeat_fp"]["minimum_false_positives"],
        tolerance=tolerance,
    )
    if oracle["final_stratum_sizes"] != stage_a["final_stratum_sizes"]:
        raise ConfigurationError("Stage A final stratum sizes were not recovered unchanged")
    if oracle["K_s"] != stage_a["flags_per_final_stratum"]:
        raise ConfigurationError("Stage A final K_s values were not recovered unchanged")
    if oracle["eligible_entity_count"] != stage_a["eligible_entity_count"]:
        raise ConfigurationError("Stage A eligible entity count was not recovered unchanged")
    enumerated_mean = float(stage_a["exact_reference_mean"])
    absolute_error = abs(oracle["analytical_mu_cond"] - enumerated_mean)
    status = "PASS" if absolute_error <= tolerance else "FAIL"
    return {
        "stage": "N0",
        "fixture_id": stage_a["fixture_id"],
        "fixture_sha256": fixture_sha256(frame),
        "stage_a_exact_allocation_count": int(stage_a["exact_allocation_count"]),
        "eligible_entity_count": oracle["eligible_entity_count"],
        "final_stratum_sizes": oracle["final_stratum_sizes"],
        "K_s": oracle["K_s"],
        "stage_a_exact_reference_mean": enumerated_mean,
        "analytical_mu_cond": oracle["analytical_mu_cond"],
        "absolute_error": absolute_error,
        "validation_tolerance": tolerance,
        "validation_status": status,
        "entity_probabilities": oracle["entity_probabilities"],
        "production_conditional_independence_basis": (
            "simulate_context_reference independently applies rng.permutation to the fixed flag vector "
            "inside each disjoint final-stratum position group"
        ),
        "full_stage_n_implemented": False,
    }


def write_outputs(result: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "stage_n0_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    columns = [
        "entity_id", "total_eligible_exposure", "n_is_by_final_stratum",
        "prob_zero_i", "prob_one_i", "prob_repeat_i", "probability_sum",
    ]
    with (OUTPUT_DIR / "stage_n0_entity_probabilities.csv").open(
        "w", newline="", encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in result["entity_probabilities"]:
            csv_row = {column: row[column] for column in columns}
            csv_row["n_is_by_final_stratum"] = json.dumps(
                row["n_is_by_final_stratum"], sort_keys=True, separators=(",", ":"),
            )
            writer.writerow(csv_row)


def main() -> None:
    result = build_stage_n0_result()
    write_outputs(result)
    print(json.dumps({
        "fixture_id": result["fixture_id"],
        "stage_a_exact_reference_mean": result["stage_a_exact_reference_mean"],
        "analytical_mu_cond": result["analytical_mu_cond"],
        "absolute_error": result["absolute_error"],
        "validation_status": result["validation_status"],
        "output": str(OUTPUT_DIR / "stage_n0_results.json"),
    }, indent=2, sort_keys=True))
    if result["validation_status"] != "PASS":
        raise SystemExit("Stage N0 analytical oracle does not match exact enumeration")


if __name__ == "__main__":
    main()
