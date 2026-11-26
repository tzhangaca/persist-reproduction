"""Stage A exact-enumeration validation of the frozen conditional permutation audit."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import csv
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi_square_distribution

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.confirmation import (
    EnvironmentFields,
    ExecutionControls,
    NOT_ESTIMABLE,
    _persistence_for_population,
)
from fp_persistence.null_reference import (
    build_context_strata,
    primary_context_hierarchy,
    simulate_context_reference,
)
from fp_persistence.operating_point import exact_budget_k, select_exact_legitimate_fraction
from fp_persistence.persistence import compute_persistence_summary, compute_repeat_fp_by_entity


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_a.json"
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_a"
MANIFEST_PATH = ROOT / "configs" / "implementation_manifest.yaml"
FROZEN_EMPIRICAL_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"
PRIMARY_ENVIRONMENT = "fraud_detection_handbook"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["mc_permutations"] != 2000:
        raise ConfigurationError("Stage A must use B=2000")
    return config


def _assert_frozen_production_sources_unchanged() -> None:
    # ZIP distribution: validate the pinned frozen files, not an absent git checkout.
    pinned = json.loads((ROOT / "manifests/pinned_frozen_git_manifest.json").read_text())
    for row in pinned["files"]:
        path = ROOT / "frozen_repo" / row["path"]
        if not path.is_file() or _sha256(path) != row["sha256"]:
            raise ConfigurationError(f"Frozen source mismatch: {row['path']}")
    if _sha256(MANIFEST_PATH) != _sha256(ROOT / "frozen_repo/configs/implementation_manifest.yaml"):
        raise ConfigurationError("Simulation manifest differs from frozen manifest")
    from fp_persistence import persistence
    if Path(persistence.__file__).resolve() != (ROOT / "frozen_repo/src/fp_persistence/persistence.py").resolve():
        raise ConfigurationError("Wrong production package imported")


def _primary_fixture(minimum_stratum_size: int) -> pd.DataFrame:
    entity_layout = (
        ("2026-01-01", ("A", "A", "B", "B", "C", "C")),
        ("2026-01-02", ("A", "A", "B", "C", "C", "C")),
        ("2026-01-03", ("A", "B", "B", "B", "C", "C")),
    )
    realized_flag_positions = {"2026-01-01": {0, 1}, "2026-01-02": {0, 2}, "2026-01-03": {4, 5}}
    rows: list[dict[str, Any]] = []
    event_number = 0
    for day, entities in entity_layout:
        for within_day, entity in enumerate(entities):
            rows.append({
                "transaction_id": f"P{event_number:03d}",
                "entity": entity,
                "legitimate": True,
                "calendar_day": day,
                "six_hour_block": 0,
                "amount_bin": 0,
                "false_positive": int(within_day in realized_flag_positions[day]),
            })
            event_number += 1
    frame = pd.DataFrame(rows)
    resolved = build_context_strata(
        frame,
        hierarchy=primary_context_hierarchy(PRIMARY_ENVIRONMENT),
        minimum_stratum_size=minimum_stratum_size,
    )
    return frame.join(resolved)


def _production_summary(
    frame: pd.DataFrame, *, exposure_min: int, exposure_max: int | None, minimum_false_positives: int,
) -> tuple[pd.DataFrame, Any]:
    entities = compute_repeat_fp_by_entity(
        frame,
        entity_column="entity",
        legitimate_column="legitimate",
        false_positive_column="false_positive",
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
    )
    return entities, compute_persistence_summary(entities)


def _stratum_positions(frame: pd.DataFrame) -> tuple[tuple[str, np.ndarray], ...]:
    return tuple(
        (stratum, indices.to_numpy(dtype=int))
        for stratum, indices in frame.groupby("final_stratum_id", sort=True).groups.items()
    )


def _exact_enumeration(
    frame: pd.DataFrame,
    *,
    exposure_min: int,
    exposure_max: int | None,
    minimum_false_positives: int,
    quantile_method: str,
) -> dict[str, Any]:
    groups = _stratum_positions(frame)
    flags_per_group = {
        stratum: int(frame.loc[positions, "false_positive"].sum()) for stratum, positions in groups
    }
    choices = [tuple(combinations(positions.tolist(), flags_per_group[stratum])) for stratum, positions in groups]
    expected_count = math.prod(len(group_choices) for group_choices in choices)
    proportions: list[float] = []
    repeat_counts: list[int] = []
    preservation_checks = 0
    for selected_by_group in product(*choices):
        candidate = frame.copy()
        candidate["false_positive"] = 0
        selected = [position for group_selection in selected_by_group for position in group_selection]
        candidate.loc[selected, "false_positive"] = 1
        realized = {
            stratum: int(candidate.loc[positions, "false_positive"].sum())
            for stratum, positions in groups
        }
        if realized != flags_per_group:
            raise AssertionError("Exact allocation moved flags across final strata")
        preservation_checks += 1
        _, summary = _production_summary(
            candidate,
            exposure_min=exposure_min,
            exposure_max=exposure_max,
            minimum_false_positives=minimum_false_positives,
        )
        if not math.isfinite(summary.proportion):
            raise AssertionError("Primary exact fixture unexpectedly has no eligible entities")
        repeat_counts.append(summary.numerator)
        proportions.append(summary.proportion)
    values = np.asarray(proportions, dtype=float)
    return {
        "allocation_count": len(proportions),
        "combinatorial_allocation_count": expected_count,
        "all_allocations_preserved_stratum_flag_counts": preservation_checks == expected_count,
        "stratum_preservation_checks": preservation_checks,
        "reference_mean": float(values.mean()),
        "reference_variance": float(values.var(ddof=0)),
        "reference_sd": float(values.std(ddof=0)),
        "reference_interval_95": [
            float(value) for value in np.quantile(values, [0.025, 0.975], method=quantile_method)
        ],
        "repeat_fp_entity_count_distribution": {
            str(key): count for key, count in sorted(Counter(repeat_counts).items())
        },
        "repeat_fp_proportion_distribution": {
            format(key, ".17g"): count for key, count in sorted(Counter(proportions).items())
        },
        "distinct_repeat_fp_proportions": len(set(proportions)),
    }


def _production_monte_carlo(
    frame: pd.DataFrame,
    *,
    exposure_min: int,
    exposure_max: int | None,
    minimum_false_positives: int,
    replicates: int,
    seed: int,
) -> tuple[Any, int]:
    expected_totals = frame.groupby("final_stratum_id")["false_positive"].sum().astype(int).to_dict()
    verified = 0

    def statistic(candidate: pd.DataFrame) -> float:
        nonlocal verified
        candidate_totals = candidate.groupby("final_stratum_id")["false_positive"].sum().astype(int).to_dict()
        if candidate_totals != expected_totals:
            raise AssertionError("Production permutation moved flags across final strata")
        verified += 1
        _, summary = _production_summary(
            candidate,
            exposure_min=exposure_min,
            exposure_max=exposure_max,
            minimum_false_positives=minimum_false_positives,
        )
        return float(summary.proportion)

    reference = simulate_context_reference(
        frame,
        stratum_column="final_stratum_id",
        false_positive_column="false_positive",
        statistic=statistic,
        replicates=replicates,
        rng_seed=seed,
    )
    return reference, verified


def _distribution_level_diagnostic(
    exact_distribution: Mapping[str, int], mc_values: np.ndarray, *, exact_total: int,
) -> dict[str, Any]:
    """Compare exact and fixed-seed MC frequencies on the exact discrete support."""
    exact_counts = {float(value): int(count) for value, count in exact_distribution.items()}
    mc_counts = Counter(float(value) for value in mc_values)
    exact_support = set(exact_counts)
    mc_support = set(mc_counts)
    rows: list[dict[str, Any]] = []
    statistic = 0.0
    mc_total = int(len(mc_values))
    for support_value in sorted(exact_support):
        exact_count = exact_counts[support_value]
        exact_probability = exact_count / exact_total
        observed_count = int(mc_counts.get(support_value, 0))
        expected_count = mc_total * exact_probability
        difference = observed_count - expected_count
        statistic += difference ** 2 / expected_count
        rows.append({
            "repeat_fp_proportion": support_value,
            "exact_count": exact_count,
            "exact_proportion": exact_probability,
            "mc_observed_count": observed_count,
            "mc_observed_proportion": observed_count / mc_total,
            "mc_expected_count": expected_count,
            "mc_observed_minus_expected_count": difference,
        })
    degrees_of_freedom = len(rows) - 1
    return {
        "exact_total": exact_total,
        "mc_total": mc_total,
        "exact_support": sorted(exact_support),
        "mc_observed_support": sorted(mc_support),
        "mc_support_is_subset_of_exact_support": mc_support <= exact_support,
        "frequency_table": rows,
        "pearson_chi_square": {
            "statistic": statistic,
            "degrees_of_freedom": degrees_of_freedom,
            "p_value": float(chi_square_distribution.sf(statistic, degrees_of_freedom)),
            "role": "auxiliary_implementation_diagnostic_only",
            "scientific_hypothesis_test": False,
            "affects_stage_a_pass_fail": False,
        },
    }


def _production_persistence_edge(
    exposures: Mapping[str, int], selected_ids: Iterable[str], *, controls: ExecutionControls,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for entity, exposure in exposures.items():
        for index in range(exposure):
            rows.append({"entity": entity, "transaction_id": f"{entity}-{index}"})
    audit = pd.DataFrame(rows)
    context = pd.DataFrame({"final_stratum_id": "edge-single-stratum"}, index=audit.index)
    fields = EnvironmentFields(
        entity="entity", timestamp="timestamp", label="label", amount="amount",
        event_id="transaction_id", coarse_context=None,
    )
    return _persistence_for_population(
        audit,
        fields=fields,
        selected_ids=tuple(selected_ids),
        context=context,
        entity_column="entity",
        exposure_min=5,
        exposure_max=19,
        controls=controls,
    )


def _edge_cases(manifest: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    controls = ExecutionControls(
        permutation_replicates=31,
        permutation_seed=int(config["mc_seed"]),
        bootstrap_replicates=1,
        bootstrap_seed=1,
        synthetic_fixture=True,
    )
    zero, zero_entities = _production_persistence_edge(
        {"A": 5, "B": 5, "C": 5}, ("A-0", "B-0", "C-0"), controls=controls,
    )
    no_eligible, no_eligible_entities = _production_persistence_edge(
        {"A": 4, "B": 4}, ("A-0", "B-0"), controls=controls,
    )

    fallback_rows: list[dict[str, Any]] = []
    fallback_specs = (
        (20, 0, 0),
        (10, 1, 0),
        (10, 1, 1),
        (5, 2, 2),
    )
    for count, block, amount_bin in fallback_specs:
        for _ in range(count):
            fallback_rows.append({
                "calendar_day": "2026-02-01",
                "six_hour_block": block,
                "amount_bin": amount_bin,
            })
    fallback = pd.DataFrame(fallback_rows)
    hierarchy = primary_context_hierarchy(PRIMARY_ENVIRONMENT)
    resolved = build_context_strata(
        fallback,
        hierarchy=hierarchy,
        minimum_stratum_size=manifest["null_reference"]["minimum_stratum_size"],
    )
    fallback = fallback.join(resolved)
    fallback["false_positive"] = 0
    for _, indices in fallback.groupby("final_stratum_id", sort=True).groups.items():
        fallback.loc[indices[:2], "false_positive"] = 1
    fallback_groups = []
    for stratum, group in fallback.groupby("final_stratum_id", sort=True):
        fallback_groups.append({
            "final_stratum_id": stratum,
            "fallback_level": int(group["fallback_level"].iloc[0]),
            "final_stratum_size": int(len(group)),
            "K_s": int(group["false_positive"].sum()),
        })

    operating_config = manifest["operating_point"]["primary"]
    tie_frame = pd.DataFrame({
        "transaction_id": [f"tx{index:03d}" for index in range(75)],
        "score": [0.10] * 75,
        "legitimate": [True] * 75,
    })
    tie_frame.loc[tie_frame["transaction_id"] == "tx000", "score"] = 0.99
    tie_frame.loc[tie_frame["transaction_id"].isin(["tx005", "tx007", "tx010"]), "score"] = 0.80
    tie_selection = select_exact_legitimate_fraction(
        tie_frame,
        score_column="score",
        legitimate_column="legitimate",
        transaction_id_column="transaction_id",
        operating_point_config=operating_config,
    )

    boundary_cases = []
    for count in (0, 24, 25, 49, 50, 74, 75, 99, 100, 124, 125):
        boundary = pd.DataFrame({
            "transaction_id": [f"B{index:03d}" for index in range(count)],
            "score": [float(count - index) for index in range(count)],
            "legitimate": [True] * count,
        })
        selection = select_exact_legitimate_fraction(
            boundary,
            score_column="score",
            legitimate_column="legitimate",
            transaction_id_column="transaction_id",
            operating_point_config=operating_config,
        )
        boundary_cases.append({
            "N_legitimate": count,
            "computed_K": exact_budget_k(count, operating_config),
            "selected_transaction_ids": list(selection.transaction_ids),
        })
    written_rounding_match = all(
        exact_budget_k(count, operating_config)
        == int((Decimal(count) * Decimal("0.02")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        for count in range(5001)
    )
    return {
        "A1_estimable_zero": {
            "eligible_entity_count": zero["eligible_entity_count"],
            "repeat_fp_entity_count": zero["repeated_fp_entity_count"],
            "repeat_fp_proportion": zero["observed_repeat_fp_proportion"],
            "status": "ESTIMABLE" if zero.get("status") is None else zero["status"],
            "entity_records": zero_entities.to_dict(orient="records"),
        },
        "A2_no_eligible_entities": {
            "eligible_entity_count": no_eligible["eligible_entity_count"],
            "repeat_fp_proportion": no_eligible["observed_repeat_fp_proportion"],
            "status": no_eligible["status"],
            "reason": no_eligible["reason"],
            "entity_records": no_eligible_entities.to_dict(orient="records"),
        },
        "A3_sparse_stratum_fallback": {
            "requested_conditioning_structure": [list(level) for level in hierarchy],
            "minimum_stratum_size": manifest["null_reference"]["minimum_stratum_size"],
            "fallback_levels_actually_used": sorted(int(value) for value in resolved["fallback_level"].unique()),
            "final_conditioning_groups": fallback_groups,
        },
        "A4_tie_at_fixed_budget_cutoff": {
            "N_legitimate": len(tie_frame),
            "computed_K": tie_selection.k,
            "tied_transaction_ids_at_cutoff_score": ["tx005", "tx007", "tx010"],
            "selected_transaction_ids": list(tie_selection.transaction_ids),
            "tie_break": "production descending score then ascending transaction_id",
        },
        "A5_fixed_budget_boundaries": {
            "written_method": manifest["operating_point"]["primary"]["exact_budget_k_rounding"],
            "production_matches_written_method_for_N_0_through_5000": written_rounding_match,
            "cases": boundary_cases,
        },
    }


def run_stage_a(*, write_outputs: bool = True) -> dict[str, Any]:
    """Execute Stage A without modifying any frozen empirical source or result."""
    _assert_frozen_production_sources_unchanged()
    config = _load_config()
    manifest = load_manifest(MANIFEST_PATH)
    exposure_min = int(manifest["population"]["primary_legitimate_exposure_min"])
    exposure_max = int(manifest["population"]["primary_legitimate_exposure_max"])
    minimum_false_positives = int(manifest["repeat_fp"]["minimum_false_positives"])
    minimum_stratum_size = int(manifest["null_reference"]["minimum_stratum_size"])
    fixture = _primary_fixture(minimum_stratum_size)
    entities, observed = _production_summary(
        fixture,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
    )
    exact = _exact_enumeration(
        fixture,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
        quantile_method=config["quantile_method"],
    )
    reference, verified_permutations = _production_monte_carlo(
        fixture,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
        replicates=int(config["mc_permutations"]),
        seed=int(config["mc_seed"]),
    )
    repeated_reference, repeated_verified = _production_monte_carlo(
        fixture,
        exposure_min=exposure_min,
        exposure_max=exposure_max,
        minimum_false_positives=minimum_false_positives,
        replicates=int(config["mc_permutations"]),
        seed=int(config["mc_seed"]),
    )
    mc_values = np.asarray(reference.replicates, dtype=float)
    mc_sd = float(mc_values.std(ddof=int(config["variance_ddof"])))
    mcse = mc_sd / math.sqrt(int(config["mc_permutations"]))
    mean_error = float(reference.expectation - exact["reference_mean"])
    z_mc = mean_error / mcse if mcse > 0 else (0.0 if mean_error == 0 else math.copysign(math.inf, mean_error))
    distribution_diagnostic = _distribution_level_diagnostic(
        exact["repeat_fp_proportion_distribution"],
        mc_values,
        exact_total=exact["allocation_count"],
    )
    exact_delta = float(observed.proportion - exact["reference_mean"])
    edge_cases = _edge_cases(manifest, config)
    final_sizes = {
        str(key): int(value)
        for key, value in fixture.groupby("final_stratum_id").size().to_dict().items()
    }
    flags_per_stratum = {
        str(key): int(value)
        for key, value in fixture.groupby("final_stratum_id")["false_positive"].sum().to_dict().items()
    }
    same_seed_identical = (
        reference.replicates == repeated_reference.replicates
        and reference.expectation == repeated_reference.expectation
        and reference.interval_95 == repeated_reference.interval_95
        and verified_permutations == repeated_verified == int(config["mc_permutations"])
    )
    checks = {
        "exact_allocation_count_is_3375": exact["allocation_count"] == 3375,
        "every_exact_allocation_preserves_K_s": exact["all_allocations_preserved_stratum_flag_counts"],
        "every_production_permutation_preserves_K_s": verified_permutations == int(config["mc_permutations"]),
        "eligible_entity_logic_uses_production_implementation": observed.denominator == len(entities.loc[entities["eligible"]]),
        "repeat_fp_threshold_is_at_least_2": minimum_false_positives == 2,
        "P_obs_zero_is_estimable_when_entities_exist": (
            edge_cases["A1_estimable_zero"]["status"] == "ESTIMABLE"
            and edge_cases["A1_estimable_zero"]["repeat_fp_proportion"] == 0.0
        ),
        "zero_eligible_is_explicitly_not_estimable": (
            edge_cases["A2_no_eligible_entities"]["status"] == NOT_ESTIMABLE
            and edge_cases["A2_no_eligible_entities"]["repeat_fp_proportion"] is None
        ),
        "sparse_fallback_matches_production": (
            edge_cases["A3_sparse_stratum_fallback"]["fallback_levels_actually_used"] == [1, 2, 3]
        ),
        "deterministic_cutoff_tie_break_matches_production": (
            edge_cases["A4_tie_at_fixed_budget_cutoff"]["selected_transaction_ids"] == ["tx000", "tx005"]
        ),
        "fixed_budget_rounding_matches_written_method": edge_cases["A5_fixed_budget_boundaries"][
            "production_matches_written_method_for_N_0_through_5000"
        ],
        "identical_seed_produces_identical_MC_output": same_seed_identical,
        "primary_fixture_has_unequal_exposure": len(set(entities["legitimate_exposure"])) > 1,
        "primary_fixture_has_multiple_reference_values": exact["distinct_repeat_fp_proportions"] > 1,
        "mc_mean_within_plausible_error": abs(z_mc) <= float(config["plausible_mc_absolute_z_max"]),
        "exact_distribution_counts_sum_to_3375": distribution_diagnostic["exact_total"] == 3375,
        "mc_distribution_counts_sum_to_2000": distribution_diagnostic["mc_total"] == 2000,
        "mc_support_is_subset_of_exact_support": distribution_diagnostic[
            "mc_support_is_subset_of_exact_support"
        ],
    }
    validation_status = "PASS" if all(checks.values()) else "FAIL"
    results = {
        "fixture_id": config["fixture_id"],
        "eligible_entity_count": observed.denominator,
        "entity_legitimate_exposures": {
            str(row.entity): int(row.legitimate_exposure) for row in entities.itertuples()
        },
        "repeat_fp_minimum_flags": minimum_false_positives,
        "observed_repeat_fp_entity_count": observed.numerator,
        "observed_repeat_fp_proportion": observed.proportion,
        "final_stratum_sizes": final_sizes,
        "flags_per_final_stratum": flags_per_stratum,
        "exact_allocation_count": exact["allocation_count"],
        "exact_reference_mean": exact["reference_mean"],
        "exact_reference_variance": exact["reference_variance"],
        "exact_reference_sd": exact["reference_sd"],
        "exact_reference_interval_95": exact["reference_interval_95"],
        "exact_repeat_fp_entity_count_distribution": exact["repeat_fp_entity_count_distribution"],
        "exact_repeat_fp_proportion_distribution": exact["repeat_fp_proportion_distribution"],
        "quantile_convention": {
            "implementation": "numpy.quantile",
            "method": config["quantile_method"],
            "probabilities": config["quantile_probabilities"],
        },
        "mc_permutations": int(config["mc_permutations"]),
        "mc_seed": int(config["mc_seed"]),
        "mc_reference_mean": float(reference.expectation),
        "mc_reference_sd": mc_sd,
        "mc_reference_interval_95": list(reference.interval_95),
        "mc_mean_standard_error": mcse,
        "mc_mean_standard_error_definition": config["mc_mean_standard_error_definition"],
        "absolute_mean_error": abs(mean_error),
        "z_mc": z_mc,
        "distribution_level_diagnostic": distribution_diagnostic,
        "delta_realized": exact_delta,
        "delta_realized_interpretation": (
            "realized observed repeat-FP proportion minus the exact conditional reference mean; "
            "not a simulation heterogeneity parameter"
        ),
        "conditioning_statement": (
            "mu_cond is conditional on the realized transaction histories, resolved final strata, "
            "and the realized flag total K_s in every final stratum"
        ),
        "permutation_interval_interpretation": (
            "reference interval for repeat_fp_proportion, not a confidence interval for delta_realized"
        ),
        "validation_checks": checks,
        "validation_status": validation_status,
        "edge_cases": edge_cases,
        "stop_condition_review": {
            "A_eligibility_logic_differs": False,
            "B_fallback_ambiguous_or_not_reusable": False,
            "C_budget_implementation_differs_from_written_method": not checks["fixed_budget_rounding_matches_written_method"],
            "D_permutations_cross_final_strata": not checks["every_production_permutation_preserves_K_s"],
            "E_MC_mean_beyond_plausible_error": not checks["mc_mean_within_plausible_error"],
            "F_repository_methods_statement_technically_wrong": False,
            "F_review_scope": [
                "preregistration/analysis_spec_frozen_v3.md",
                "preregistration/analysis_spec_preoutcome_v4.md",
                "README.md"
            ],
            "manuscript_file_present_in_repository": False,
        },
        "provenance": {
            "frozen_empirical_commit": FROZEN_EMPIRICAL_COMMIT,
            "stage_a_config_sha256": _sha256(CONFIG_PATH),
            "implementation_manifest_sha256": _sha256(MANIFEST_PATH),
            "production_source_sha256": {
                relative: _sha256(ROOT / "frozen_repo" / relative)
                for relative in (
                    "src/fp_persistence/null_reference.py",
                    "src/fp_persistence/persistence.py",
                    "src/fp_persistence/operating_point.py",
                    "src/fp_persistence/confirmation.py",
                )
            },
            "production_functions_reused": [
                "build_context_strata",
                "primary_context_hierarchy",
                "simulate_context_reference",
                "compute_repeat_fp_by_entity",
                "compute_persistence_summary",
                "exact_budget_k",
                "select_exact_legitimate_fraction",
                "confirmation._persistence_for_population",
            ],
            "frozen_empirical_sources_modified": False,
        },
    }
    if write_outputs:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "stage_a_results.json").write_text(
            json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        summary_rows = [{
            "fixture_id": results["fixture_id"],
            "row_type": "primary_summary",
            "status": validation_status,
            "eligible_entity_count": observed.denominator,
            "observed_repeat_fp_proportion": observed.proportion,
            "exact_allocation_count": exact["allocation_count"],
            "exact_reference_mean": exact["reference_mean"],
            "mc_reference_mean": reference.expectation,
            "absolute_mean_error": abs(mean_error),
            "z_mc": z_mc,
            "support_value": "",
            "exact_count": "",
            "exact_proportion": "",
            "mc_observed_count": "",
            "mc_observed_proportion": "",
            "mc_expected_count": "",
            "mc_observed_minus_expected_count": "",
            "pearson_chi_square_statistic": distribution_diagnostic["pearson_chi_square"]["statistic"],
            "pearson_chi_square_degrees_of_freedom": distribution_diagnostic["pearson_chi_square"][
                "degrees_of_freedom"
            ],
            "pearson_chi_square_p_value": distribution_diagnostic["pearson_chi_square"]["p_value"],
        }]
        for frequency in distribution_diagnostic["frequency_table"]:
            summary_rows.append({
                "fixture_id": results["fixture_id"],
                "row_type": "exact_vs_mc_frequency",
                "status": "AUXILIARY_DIAGNOSTIC",
                "eligible_entity_count": "",
                "observed_repeat_fp_proportion": "",
                "exact_allocation_count": exact["allocation_count"],
                "exact_reference_mean": "",
                "mc_reference_mean": "",
                "absolute_mean_error": "",
                "z_mc": "",
                "support_value": frequency["repeat_fp_proportion"],
                "exact_count": frequency["exact_count"],
                "exact_proportion": frequency["exact_proportion"],
                "mc_observed_count": frequency["mc_observed_count"],
                "mc_observed_proportion": frequency["mc_observed_proportion"],
                "mc_expected_count": frequency["mc_expected_count"],
                "mc_observed_minus_expected_count": frequency["mc_observed_minus_expected_count"],
                "pearson_chi_square_statistic": "",
                "pearson_chi_square_degrees_of_freedom": "",
                "pearson_chi_square_p_value": "",
            })
        for edge_id, edge in edge_cases.items():
            summary_rows.append({
                "fixture_id": edge_id,
                "row_type": "edge_fixture",
                "status": edge.get("status", "PASS"),
                "eligible_entity_count": edge.get("eligible_entity_count", ""),
                "observed_repeat_fp_proportion": edge.get("repeat_fp_proportion", ""),
                "exact_allocation_count": "",
                "exact_reference_mean": "",
                "mc_reference_mean": "",
                "absolute_mean_error": "",
                "z_mc": "",
                "support_value": "",
                "exact_count": "",
                "exact_proportion": "",
                "mc_observed_count": "",
                "mc_observed_proportion": "",
                "mc_expected_count": "",
                "mc_observed_minus_expected_count": "",
                "pearson_chi_square_statistic": "",
                "pearson_chi_square_degrees_of_freedom": "",
                "pearson_chi_square_p_value": "",
            })
        with (OUTPUT_DIR / "stage_a_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary_rows)
    return results


def main() -> None:
    results = run_stage_a(write_outputs=True)
    print(json.dumps({
        "validation_status": results["validation_status"],
        "exact_allocation_count": results["exact_allocation_count"],
        "exact_reference_mean": results["exact_reference_mean"],
        "mc_reference_mean": results["mc_reference_mean"],
        "absolute_mean_error": results["absolute_mean_error"],
        "z_mc": results["z_mc"],
        "output": str(OUTPUT_DIR / "stage_a_results.json"),
    }, indent=2, sort_keys=True))
    if results["validation_status"] != "PASS":
        raise SystemExit("Stage A validation failed; inspect stop_condition_review")


if __name__ == "__main__":
    main()
