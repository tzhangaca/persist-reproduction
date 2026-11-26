"""Stage C direct entity-propensity control with conditioning-granularity scan."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fp_persistence.config import ConfigurationError, load_manifest
from fp_persistence.null_reference import build_context_strata, primary_context_hierarchy
from fp_persistence.operating_point import exact_budget_k
from simulation_validation.src.stage_a import _production_summary
from simulation_validation.src.stage_h import (
    FROZEN_EMPIRICAL_COMMIT,
    MANIFEST_PATH,
    ROOT,
    _hash_float_vector,
    _hash_strings,
    assign_calibration_quantile_bins,
    dataset_seed as stage_h_dataset_seed,
    generate_dataset as generate_stage_h_dataset,
)
from simulation_validation.src.stage_h_amended import (
    FEASIBILITY_PATH,
    REPLICATES_PATH as STAGE_H_REPLICATES_PATH,
    RESULTS_PATH as STAGE_H_RESULTS_PATH,
    SUMMARY_PATH as STAGE_H_SUMMARY_PATH,
    CONTRASTS_PATH as STAGE_H_CONTRASTS_PATH,
    SLOPES_PATH as STAGE_H_SLOPES_PATH,
    _initial_support,
    load_feasibility_lookup,
)
from simulation_validation.src.stage_n0 import analytical_oracle


CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_c.json"
STAGE_H_CONFIG_PATH = ROOT / "simulation_validation" / "config" / "stage_h_amended.json"
STAGE_H_HASH_MANIFEST_PATH = (
    ROOT / "simulation_validation" / "outputs" / "stage_h_amended" / "artifact_hashes.json"
)
OUTPUT_DIR = ROOT / "simulation_validation" / "outputs" / "stage_c"
CHECKPOINT_PATH = OUTPUT_DIR / "stage_c_checkpoint.jsonl"
RESULTS_PATH = OUTPUT_DIR / "stage_c_results.json"
REPLICATES_PATH = OUTPUT_DIR / "stage_c_replicates.csv"
PAIRED_PATH = OUTPUT_DIR / "stage_c_paired_replicates.csv"
DIAGNOSTICS_PATH = OUTPUT_DIR / "stage_c_entity_diagnostics.csv"
SUMMARY_PATH = OUTPUT_DIR / "stage_c_summary.csv"
CONTRASTS_PATH = OUTPUT_DIR / "stage_c_paired_contrasts.csv"
SLOPES_PATH = OUTPUT_DIR / "stage_c_granularity_slopes.csv"
COMMON_GRID_PATH = OUTPUT_DIR / "stage_c_common_grid_comparison.csv"
COMPARISON_PATH = OUTPUT_DIR / "stage_c_vs_stage_h_comparison.csv"
HASHES_PATH = OUTPUT_DIR / "artifact_hashes.json"
TEST_OUTPUT_PATH = OUTPUT_DIR / "test_output.txt"

STARTING_COMMIT = "46fffc23eed0c194adc43073f19cfde88360bf29"
EXPECTED_ENTITY_COUNTS = (250, 627)
EXPECTED_GRIDS = {250: (5, 10, 20), 627: (5, 10, 20, 50)}
COMMON_GRID = (5, 10, 20)
EXPECTED_SIGMAS = (0.0, 0.5, 1.0)
FORMAL_REPLICATES = 200
EXPECTED_AUDIT_ROWS = 4200
EXPECTED_PAIRED_ROWS = 1200
EXPECTED_DIAGNOSTIC_ROWS = 1200

STRUCTURAL_FIELDS = (
    "actual_initial_stratum_count", "minimum_initial_stratum_size",
    "p05_initial_stratum_size", "median_initial_stratum_size",
    "mean_initial_stratum_size", "maximum_initial_stratum_size", "fallback_used",
)

REPLICATE_FIELDS = (
    "replicate_id", "stage_h_context_seed", "stage_c_seed", "stage_c_stream_provenance",
    "N_e", "sigma_weight", "G", "N_legitimate", "global_K",
    "actual_initial_stratum_count", "minimum_initial_stratum_size",
    "p05_initial_stratum_size", "median_initial_stratum_size",
    "mean_initial_stratum_size", "maximum_initial_stratum_size", "fallback_used",
    "final_stratum_count", "K_s", "P_obs", "exact_mu_cond", "delta",
    "context_fixture_sha256", "allocation_uniform_sha256", "entity_latent_z_sha256",
    "observed_flag_ids_sha256",
)

PAIRED_FIELDS = (
    "replicate_id", "stage_h_context_seed", "stage_c_seed", "N_e", "sigma_weight",
    "N_legitimate", "global_K", "P_obs", "context_fixture_sha256",
    "allocation_uniform_sha256", "entity_latent_z_sha256", "observed_flag_ids_sha256",
    "delta_5", "delta_10", "delta_20", "delta_50",
    "delta_5_minus_delta_10", "delta_10_minus_delta_20",
    "delta_20_minus_delta_50", "delta_5_minus_delta_20", "delta_5_minus_delta_50",
    "granularity_slope", "monotone_nonincreasing",
)

DIAGNOSTIC_FIELDS = (
    "replicate_id", "stage_h_context_seed", "stage_c_seed", "N_e", "sigma_weight",
    "N_legitimate", "global_K", "mean_weight", "sd_weight",
    "coefficient_of_variation_weight", "minimum_weight", "maximum_weight",
    "proportion_entities_flag_count_0", "proportion_entities_flag_count_1",
    "proportion_entities_flag_count_ge_2", "proportion_entities_flag_count_ge_3",
    "maximum_entity_flag_count", "corr_z_flag_count",
    "corr_z_entity_mean_audit_context", "corr_z_entity_mean_calibration_context",
    "corr_z_entity_exposure", "entity_latent_z_sha256", "allocation_uniform_sha256",
    "observed_flag_ids_sha256",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_prior_stages_unchanged() -> None:
    protected = [
        "src/fp_persistence", "configs/implementation_manifest.yaml", "preregistration",
        "simulation_validation/config/stage_a.json", "simulation_validation/config/stage_e.json",
        "simulation_validation/config/stage_n0.json", "simulation_validation/config/stage_n.json",
        "simulation_validation/config/stage_h.json",
        "simulation_validation/config/stage_h_amended.json",
        "simulation_validation/src/stage_a.py", "simulation_validation/src/stage_e.py",
        "simulation_validation/src/stage_n0.py", "simulation_validation/src/stage_n.py",
        "simulation_validation/src/stage_n_replay.py", "simulation_validation/src/stage_h.py",
        "simulation_validation/src/stage_h_diagnostic.py",
        "simulation_validation/src/stage_h_feasibility.py",
        "simulation_validation/src/stage_h_amended.py",
        "simulation_validation/outputs/stage_a", "simulation_validation/outputs/stage_e",
        "simulation_validation/outputs/stage_n0", "simulation_validation/outputs/stage_n",
        "simulation_validation/outputs/stage_h", "simulation_validation/outputs/stage_h_diagnostic",
        "simulation_validation/outputs/stage_h_feasibility",
        "simulation_validation/outputs/stage_h_amended",
    ]
    changed = subprocess.run(
        ["git", "diff", "--name-only", STARTING_COMMIT, "--", *protected],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()
    if changed:
        raise ConfigurationError(f"Prior frozen stage files changed: {changed}")


def load_stage_c_config() -> dict[str, Any]:
    config = _load_json(CONFIG_PATH)
    if tuple(config["entity_counts"]) != EXPECTED_ENTITY_COUNTS:
        raise ConfigurationError("Stage C N_e grid changed")
    grids = {int(key): tuple(value) for key, value in config["granularities_by_N_e"].items()}
    if grids != EXPECTED_GRIDS:
        raise ConfigurationError("Stage C G grid changed")
    if tuple(config["common_cross_scale_grid"]) != COMMON_GRID:
        raise ConfigurationError("Stage C common grid changed")
    if tuple(float(value) for value in config["sigma_weights"]) != EXPECTED_SIGMAS:
        raise ConfigurationError("Stage C sigma grid changed")
    if int(config["formal_replicates_per_N_e"]) != FORMAL_REPLICATES:
        raise ConfigurationError("Stage C formal replicate count changed")
    if int(config["stage_c_base_seed"]) != 2026092801:
        raise ConfigurationError("Stage C base seed changed")
    if int(config["minimum_final_stratum_size"]) != 20:
        raise ConfigurationError("Stage C minimum stratum size changed")
    codes = tuple(int(value) for value in config["component_stream_codes"].values())
    if len(codes) != len(set(codes)):
        raise ConfigurationError("Stage C stream codes are not distinct")
    if _sha256(STAGE_H_HASH_MANIFEST_PATH) != config["frozen_stage_h_artifact_manifest_sha256"]:
        raise ConfigurationError("Frozen Stage H artifact manifest changed")
    if _sha256(FEASIBILITY_PATH) != config["frozen_stage_h_feasibility_sha256"]:
        raise ConfigurationError("Frozen Stage H feasibility artifact changed")
    if _sha256(STAGE_H_CONFIG_PATH) != config["frozen_stage_h_amended_config_sha256"]:
        raise ConfigurationError("Frozen Stage H amended config changed")
    return config


def stage_c_seed(config: Mapping[str, Any], n_entities: int, replicate_id: int) -> int:
    return int(config["stage_c_base_seed"]) + int(n_entities) * 1000 + int(replicate_id)


def stage_c_stream_provenance(
    config: Mapping[str, Any], n_entities: int, replicate_id: int,
) -> dict[str, list[int]]:
    return {
        name: [
            int(config["stage_c_base_seed"]), int(n_entities), int(replicate_id), int(code),
        ]
        for name, code in config["component_stream_codes"].items()
    }


def _component_rng(parts: Sequence[int]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(value) for value in parts]))


def generate_stage_c_randomness(
    *, config: Mapping[str, Any], n_entities: int, replicate_id: int, transaction_count: int,
) -> dict[str, Any]:
    provenance = stage_c_stream_provenance(config, n_entities, replicate_id)
    z = _component_rng(provenance["entity_latent_z"]).normal(0.0, 1.0, size=n_entities)
    uniforms = _component_rng(provenance["allocation_uniform"]).uniform(
        0.0, 1.0, size=transaction_count,
    )
    if np.any(uniforms <= 0.0) or np.any(uniforms >= 1.0):
        raise ConfigurationError("Stage C allocation uniform fell outside open interval (0,1)")
    return {
        "stage_c_seed": stage_c_seed(config, n_entities, replicate_id),
        "stage_c_stream_provenance": provenance,
        "entity_latent_z": z,
        "allocation_uniform": uniforms,
        "entity_latent_z_sha256": _hash_float_vector(z),
        "allocation_uniform_sha256": _hash_float_vector(uniforms),
    }


def entity_weights(entity_latent_z: np.ndarray, sigma_weight: float) -> np.ndarray:
    """Apply only the frozen direct-entity weight transformation."""
    sigma = float(sigma_weight)
    weights = np.exp(sigma * np.asarray(entity_latent_z, dtype=float) - 0.5 * sigma * sigma)
    if sigma == 0.0 and not np.array_equal(weights, np.ones_like(weights)):
        raise ConfigurationError("Stage C sigma=0 weights are not exactly one")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ConfigurationError("Stage C entity weights must be positive and finite")
    return weights


def allocate_exact_k_weighted(
    *, transaction_ids: np.ndarray, transaction_entity_indices: np.ndarray,
    entity_weight: np.ndarray, allocation_uniform: np.ndarray, K: int,
) -> dict[str, Any]:
    """Select exactly K flags from priority=-log(U)/weight with ID tie breaking."""
    transaction_ids = np.asarray(transaction_ids, dtype=str)
    entity_indices = np.asarray(transaction_entity_indices, dtype=int)
    uniform = np.asarray(allocation_uniform, dtype=float)
    weights = np.asarray(entity_weight, dtype=float)
    if len(transaction_ids) != len(entity_indices) or len(transaction_ids) != len(uniform):
        raise ConfigurationError("Stage C allocation vectors have different lengths")
    if K < 0 or K > len(transaction_ids):
        raise ConfigurationError("Stage C K is outside transaction-count bounds")
    priority = -np.log(uniform) / weights[entity_indices]
    order = np.lexsort((transaction_ids, priority))
    selected_positions = order[:K]
    flags = np.zeros(len(transaction_ids), dtype=int)
    flags[selected_positions] = 1
    if int(flags.sum()) != K:
        raise ConfigurationError("Stage C weighted allocator did not select exactly K")
    selected_ids = tuple(sorted(transaction_ids[selected_positions].tolist()))
    return {"priority": priority, "flags": flags, "selected_ids": selected_ids}


def _context_fixture_sha256(calibration: pd.DataFrame, audit: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for frame, columns in (
        (calibration, ["entity", "context_latent", "amount"]),
        (audit, ["transaction_id", "entity", "context_latent", "amount"]),
    ):
        digest.update(frame.loc[:, columns].to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return digest.hexdigest()


def generate_base_fixture(
    *, config: Mapping[str, Any], stage_h_config: Mapping[str, Any],
    n_entities: int, replicate_id: int,
) -> dict[str, Any]:
    """Reuse the exact frozen Stage H H0 transaction/context generator."""
    dataset = generate_stage_h_dataset(
        n_entities=n_entities, mechanism="H0_CONTROL", replicate_id=replicate_id,
        config=stage_h_config,
    )
    expected_h_seed = stage_h_dataset_seed(stage_h_config, "H0_CONTROL", n_entities, replicate_id)
    if int(dataset["seed"]) != expected_h_seed:
        raise ConfigurationError("Stage H H0 context seed changed")
    manifest = load_manifest(MANIFEST_PATH)
    production_k = exact_budget_k(
        len(dataset["audit"]), manifest["operating_point"]["primary"],
    )
    if int(dataset["global_K"]) != production_k:
        raise ConfigurationError("Stage C global K differs from frozen production budget")
    random = generate_stage_c_randomness(
        config=config, n_entities=n_entities, replicate_id=replicate_id,
        transaction_count=len(dataset["audit"]),
    )
    entity_names = np.asarray([f"E{index:04d}" for index in range(n_entities)], dtype=str)
    entity_index = {entity: index for index, entity in enumerate(entity_names)}
    transaction_entity_indices = np.asarray(
        [entity_index[str(value)] for value in dataset["audit"]["entity"]], dtype=int,
    )
    return {
        **dataset,
        **random,
        "stage_h_context_seed": expected_h_seed,
        "context_fixture_sha256": _context_fixture_sha256(
            dataset["calibration"], dataset["audit"],
        ),
        "entity_names": entity_names,
        "transaction_entity_indices": transaction_entity_indices,
    }


def load_stage_h_h0_structural_lookup() -> dict[tuple[int, int, int, int], dict[str, Any]]:
    lookup: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    with STAGE_H_REPLICATES_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["mechanism"] != "H0_CONTROL":
                continue
            key = int(row["N_e"]), int(row["replicate_id"]), int(row["seed"]), int(row["G"])
            lookup[key] = {
                "actual_initial_stratum_count": int(row["actual_initial_stratum_count"]),
                "minimum_initial_stratum_size": int(row["minimum_initial_stratum_size"]),
                "p05_initial_stratum_size": float(row["p05_initial_stratum_size"]),
                "median_initial_stratum_size": float(row["median_initial_stratum_size"]),
                "mean_initial_stratum_size": float(row["mean_initial_stratum_size"]),
                "maximum_initial_stratum_size": int(row["maximum_initial_stratum_size"]),
                "fallback_used": row["fallback_used"] == "True",
            }
    if len(lookup) != 1400:
        raise ConfigurationError("Frozen amended Stage H H0 structural rows are incomplete")
    return lookup


def prepare_granularity_frames(
    *, base: Mapping[str, Any], stage_h_config: Mapping[str, Any],
    n_entities: int, replicate_id: int,
    feasibility: Mapping[tuple[str, int, int, int, int], Mapping[str, Any]],
    amended_h0: Mapping[tuple[int, int, int, int], Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    prepared: dict[int, dict[str, Any]] = {}
    seed = int(base["stage_h_context_seed"])
    for G in EXPECTED_GRIDS[n_entities]:
        _, labels = assign_calibration_quantile_bins(
            base["calibration"]["amount"], base["audit"]["amount"],
            G=G, config=stage_h_config,
        )
        frame = base["audit"].drop(columns=["false_positive"]).copy()
        frame["amount_bin"] = labels
        support = _initial_support(frame)
        resolved = build_context_strata(
            frame, hierarchy=primary_context_hierarchy("sparkov"), minimum_stratum_size=20,
        )
        frame = frame.join(resolved)
        support["fallback_used"] = bool((frame["fallback_level"] != 1).any())
        feasibility_expected = feasibility[("H0_CONTROL", n_entities, replicate_id, seed, G)]
        amended_expected = amended_h0[(n_entities, replicate_id, seed, G)]
        for field in STRUCTURAL_FIELDS:
            if support[field] != feasibility_expected[field]:
                raise ConfigurationError(f"Stage C differs from H feasibility: {(n_entities, replicate_id, G, field)}")
            if support[field] != amended_expected[field]:
                raise ConfigurationError(f"Stage C differs from amended H H0: {(n_entities, replicate_id, G, field)}")
        if support["fallback_used"] or support["minimum_initial_stratum_size"] < 20:
            raise ConfigurationError(f"Stage C structural support failed: {(n_entities, replicate_id, G)}")
        if int(frame["final_stratum_id"].nunique()) != G:
            raise ConfigurationError("Stage C final stratum count differs from G")
        prepared[G] = {"frame": frame, "support": support}
    return prepared


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.std(ddof=0) == 0 or right.std(ddof=0) == 0:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    if not math.isfinite(value):
        raise ConfigurationError("Stage C descriptive correlation is non-finite")
    return value


def _entity_diagnostics(
    *, base: Mapping[str, Any], sigma_weight: float, weights: np.ndarray,
    flags: np.ndarray, selected_ids: Sequence[str], config: Mapping[str, Any],
) -> dict[str, Any]:
    audit = base["audit"].copy()
    audit["false_positive"] = flags
    entity_names = np.asarray(base["entity_names"], dtype=str)
    counts = (
        audit.groupby("entity", sort=True)["false_positive"].sum()
        .reindex(entity_names, fill_value=0).to_numpy(dtype=int)
    )
    calibration_means = (
        base["calibration"].groupby("entity", sort=True)["context_latent"].mean()
        .reindex(entity_names).to_numpy(dtype=float)
    )
    audit_means = (
        audit.groupby("entity", sort=True)["context_latent"].mean()
        .reindex(entity_names).to_numpy(dtype=float)
    )
    exposures = (
        audit.groupby("entity", sort=True).size().reindex(entity_names).to_numpy(dtype=float)
    )
    z = np.asarray(base["entity_latent_z"], dtype=float)
    mean_weight = float(weights.mean())
    sd_weight = float(weights.std(ddof=int(config["weight_sd_ddof"])))
    result = {
        "replicate_id": int(base["replicate_id"]),
        "stage_h_context_seed": int(base["stage_h_context_seed"]),
        "stage_c_seed": int(base["stage_c_seed"]),
        "N_e": len(entity_names), "sigma_weight": float(sigma_weight),
        "N_legitimate": len(audit), "global_K": int(base["global_K"]),
        "mean_weight": mean_weight, "sd_weight": sd_weight,
        "coefficient_of_variation_weight": sd_weight / mean_weight,
        "minimum_weight": float(weights.min()), "maximum_weight": float(weights.max()),
        "proportion_entities_flag_count_0": float(np.mean(counts == 0)),
        "proportion_entities_flag_count_1": float(np.mean(counts == 1)),
        "proportion_entities_flag_count_ge_2": float(np.mean(counts >= 2)),
        "proportion_entities_flag_count_ge_3": float(np.mean(counts >= 3)),
        "maximum_entity_flag_count": int(counts.max()),
        "corr_z_flag_count": _safe_correlation(z, counts),
        "corr_z_entity_mean_audit_context": _safe_correlation(z, audit_means),
        "corr_z_entity_mean_calibration_context": _safe_correlation(z, calibration_means),
        "corr_z_entity_exposure": _safe_correlation(z, exposures),
        "entity_latent_z_sha256": base["entity_latent_z_sha256"],
        "allocation_uniform_sha256": base["allocation_uniform_sha256"],
        "observed_flag_ids_sha256": _hash_strings(selected_ids),
    }
    if result["proportion_entities_flag_count_ge_2"] != float(np.mean(counts >= 2)):
        raise ConfigurationError("Stage C P_obs diagnostic identity failed")
    if sigma_weight == 0.0 and not (
        result["mean_weight"] == 1.0 and result["sd_weight"] == 0.0
        and result["minimum_weight"] == 1.0 and result["maximum_weight"] == 1.0
    ):
        raise ConfigurationError("Stage C sigma=0 weight diagnostics failed")
    return result


def evaluate_strength(
    *, base: Mapping[str, Any], prepared: Mapping[int, Mapping[str, Any]],
    sigma_weight: float, config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    n_entities = len(base["entity_names"])
    weights = entity_weights(base["entity_latent_z"], sigma_weight)
    allocation = allocate_exact_k_weighted(
        transaction_ids=base["audit"]["transaction_id"].to_numpy(dtype=str),
        transaction_entity_indices=base["transaction_entity_indices"],
        entity_weight=weights, allocation_uniform=base["allocation_uniform"],
        K=int(base["global_K"]),
    )
    diagnostic = _entity_diagnostics(
        base=base, sigma_weight=sigma_weight, weights=weights,
        flags=allocation["flags"], selected_ids=allocation["selected_ids"], config=config,
    )
    P_obs = float(diagnostic["proportion_entities_flag_count_ge_2"])
    manifest = load_manifest(MANIFEST_PATH)
    rows: list[dict[str, Any]] = []
    for G in EXPECTED_GRIDS[n_entities]:
        prepared_G = prepared[G]
        frame = prepared_G["frame"].copy()
        frame["false_positive"] = allocation["flags"]
        k_s = {
            str(key): int(value)
            for key, value in frame.groupby("final_stratum_id", sort=True)["false_positive"].sum().items()
        }
        if sum(k_s.values()) != int(base["global_K"]):
            raise ConfigurationError("Stage C K_s does not sum to global K")
        oracle = analytical_oracle(
            frame,
            exposure_min=int(manifest["population"]["primary_legitimate_exposure_min"]),
            exposure_max=int(manifest["population"]["primary_legitimate_exposure_max"]),
            minimum_false_positives=int(manifest["repeat_fp"]["minimum_false_positives"]),
            tolerance=1e-12,
        )
        if oracle["K_s"] != k_s or oracle["eligible_entity_count"] != n_entities:
            raise ConfigurationError("Stage C analytical oracle fixture mismatch")
        exact_mu = float(oracle["analytical_mu_cond"])
        rows.append({
            "replicate_id": int(base["replicate_id"]),
            "stage_h_context_seed": int(base["stage_h_context_seed"]),
            "stage_c_seed": int(base["stage_c_seed"]),
            "stage_c_stream_provenance": base["stage_c_stream_provenance"],
            "N_e": n_entities, "sigma_weight": float(sigma_weight), "G": G,
            "N_legitimate": len(frame), "global_K": int(base["global_K"]),
            **prepared_G["support"], "final_stratum_count": G, "K_s": k_s,
            "P_obs": P_obs, "exact_mu_cond": exact_mu, "delta": P_obs - exact_mu,
            "context_fixture_sha256": base["context_fixture_sha256"],
            "allocation_uniform_sha256": base["allocation_uniform_sha256"],
            "entity_latent_z_sha256": base["entity_latent_z_sha256"],
            "observed_flag_ids_sha256": diagnostic["observed_flag_ids_sha256"],
        })
    if len({row["P_obs"] for row in rows}) != 1:
        raise ConfigurationError("Stage C P_obs changed across G")
    if len({row["observed_flag_ids_sha256"] for row in rows}) != 1:
        raise ConfigurationError("Stage C observed flags changed across G")
    deltas = {int(row["G"]): float(row["delta"]) for row in rows}
    grids = EXPECTED_GRIDS[n_entities]
    x = np.asarray([math.log2(G / 5) for G in grids], dtype=float)
    y = np.asarray([deltas[G] for G in grids], dtype=float)
    centered = x - x.mean()
    paired: dict[str, Any] = {
        "replicate_id": int(base["replicate_id"]),
        "stage_h_context_seed": int(base["stage_h_context_seed"]),
        "stage_c_seed": int(base["stage_c_seed"]), "N_e": n_entities,
        "sigma_weight": float(sigma_weight), "N_legitimate": len(base["audit"]),
        "global_K": int(base["global_K"]), "P_obs": P_obs,
        "context_fixture_sha256": base["context_fixture_sha256"],
        "allocation_uniform_sha256": base["allocation_uniform_sha256"],
        "entity_latent_z_sha256": base["entity_latent_z_sha256"],
        "observed_flag_ids_sha256": diagnostic["observed_flag_ids_sha256"],
        **{f"delta_{G}": deltas[G] for G in grids},
        "delta_5_minus_delta_10": deltas[5] - deltas[10],
        "delta_10_minus_delta_20": deltas[10] - deltas[20],
        "delta_5_minus_delta_20": deltas[5] - deltas[20],
        "granularity_slope": float(np.sum(centered * (y - y.mean())) / np.sum(centered**2)),
        "monotone_nonincreasing": all(
            deltas[left] >= deltas[right] for left, right in zip(grids, grids[1:])
        ),
    }
    if n_entities == 627:
        paired.update({
            "delta_20_minus_delta_50": deltas[20] - deltas[50],
            "delta_5_minus_delta_50": deltas[5] - deltas[50],
        })
    if paired["P_obs"] != diagnostic["proportion_entities_flag_count_ge_2"]:
        raise ConfigurationError("Stage C P_obs and entity diagnostic differ")
    return rows, paired, diagnostic


def _sigma_key(sigma: float) -> str:
    return f"{float(sigma):.1f}"


def _checkpoint_key(paired: Mapping[str, Any]) -> tuple[int, int, str]:
    return int(paired["N_e"]), int(paired["replicate_id"]), _sigma_key(float(paired["sigma_weight"]))


def load_checkpoints(config_hash: str) -> dict[tuple[int, int, str], dict[str, Any]]:
    if not CHECKPOINT_PATH.exists():
        return {}
    records: dict[tuple[int, int, str], dict[str, Any]] = {}
    with CHECKPOINT_PATH.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("stage_c_config_sha256") != config_hash:
                raise ConfigurationError(f"Stage C checkpoint config mismatch at line {line_number}")
            paired = record["paired"]
            if len(record["rows"]) != len(EXPECTED_GRIDS[int(paired["N_e"])]):
                raise ConfigurationError(f"Incomplete Stage C checkpoint at line {line_number}")
            key = _checkpoint_key(paired)
            if key in records:
                raise ConfigurationError(f"Duplicate Stage C checkpoint: {key}")
            records[key] = record
    return records


def append_checkpoint(record: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _distribution_summary(values: Sequence[float], config: Mapping[str, Any]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if len(array) != FORMAL_REPLICATES or not np.isfinite(array).all():
        raise ConfigurationError("Stage C summary input is incomplete or non-finite")
    mean = float(array.mean())
    sd = float(array.std(ddof=int(config["summary_variance_ddof"])))
    se = sd / math.sqrt(len(array))
    quantiles = np.quantile(array, [0.025, 0.975], method="linear")
    multiplier = float(config["normal_interval_multiplier"])
    return {
        "mean": mean, "median": float(np.median(array)), "sd": sd, "se": se,
        "normal_95_lower": mean - multiplier * se,
        "normal_95_upper": mean + multiplier * se,
        "empirical_2_5_percentile": float(quantiles[0]),
        "empirical_97_5_percentile": float(quantiles[1]),
        "proportion_greater_than_zero": float(np.mean(array > 0)),
    }


def build_summaries(
    rows: Sequence[Mapping[str, Any]], paired_rows: Sequence[Mapping[str, Any]],
    diagnostics: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    frame, paired, diagnostic = pd.DataFrame(rows), pd.DataFrame(paired_rows), pd.DataFrame(diagnostics)
    summary: list[dict[str, Any]] = []
    for (sigma, n_entities, G), group in frame.groupby(["sigma_weight", "N_e", "G"], sort=True):
        stats = _distribution_summary(group["delta"], config)
        summary.append({
            "sigma_weight": float(sigma), "N_e": int(n_entities), "G": int(G),
            "replicate_count": len(group), "mean_P_obs": float(group["P_obs"].mean()),
            "mean_exact_mu_cond": float(group["exact_mu_cond"].mean()),
            "mean_delta": stats["mean"], "median_delta": stats["median"],
            "sd_delta": stats["sd"], "SE_mean_delta": stats["se"],
            "normal_95_mean_lower": stats["normal_95_lower"],
            "normal_95_mean_upper": stats["normal_95_upper"],
            "empirical_2_5_percentile_delta": stats["empirical_2_5_percentile"],
            "empirical_97_5_percentile_delta": stats["empirical_97_5_percentile"],
        })
    contrasts: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    monotonicity: list[dict[str, Any]] = []
    common: list[dict[str, Any]] = []
    for (sigma, n_entities), group in paired.groupby(["sigma_weight", "N_e"], sort=True):
        n_entities = int(n_entities)
        contrast_fields = ["delta_5_minus_delta_10", "delta_10_minus_delta_20"]
        contrast_fields += (["delta_20_minus_delta_50", "delta_5_minus_delta_50"]
                            if n_entities == 627 else ["delta_5_minus_delta_20"])
        for field in contrast_fields:
            contrasts.append({
                "sigma_weight": float(sigma), "N_e": n_entities, "contrast": field,
                "replicate_count": len(group), **_distribution_summary(group[field], config),
            })
        slope_stats = _distribution_summary(group["granularity_slope"], config)
        slopes.append({
            "sigma_weight": float(sigma), "N_e": n_entities, "replicate_count": len(group),
            "mean_granularity_slope": slope_stats["mean"],
            "median_granularity_slope": slope_stats["median"],
            "sd_granularity_slope": slope_stats["sd"],
            "SE_mean_granularity_slope": slope_stats["se"],
            "normal_95_mean_lower": slope_stats["normal_95_lower"],
            "normal_95_mean_upper": slope_stats["normal_95_upper"],
            "proportion_granularity_slope_below_zero": float(
                np.mean(group["granularity_slope"].to_numpy(dtype=float) < 0)
            ),
        })
        monotonicity.append({
            "sigma_weight": float(sigma), "N_e": n_entities,
            "replicate_count": len(group),
            "proportion_monotone_nonincreasing": float(
                group["monotone_nonincreasing"].astype(bool).mean()
            ),
        })
        stats = _distribution_summary(group["delta_5_minus_delta_20"], config)
        common.append({
            "sigma_weight": float(sigma), "N_e": n_entities, "common_grid": "5,10,20",
            "replicate_count": len(group), "mean_delta_5": float(group["delta_5"].mean()),
            "mean_delta_10": float(group["delta_10"].mean()),
            "mean_delta_20": float(group["delta_20"].mean()),
            "contrast": "delta_5_minus_delta_20", "mean": stats["mean"],
            "median": stats["median"], "sd": stats["sd"], "se": stats["se"],
            "normal_95_lower": stats["normal_95_lower"],
            "normal_95_upper": stats["normal_95_upper"],
            "proportion_greater_than_zero": stats["proportion_greater_than_zero"],
        })
    flag_summary: list[dict[str, Any]] = []
    weight_summary: list[dict[str, Any]] = []
    orthogonality: list[dict[str, Any]] = []
    flag_fields = (
        "proportion_entities_flag_count_0", "proportion_entities_flag_count_1",
        "proportion_entities_flag_count_ge_2", "proportion_entities_flag_count_ge_3",
        "maximum_entity_flag_count", "corr_z_flag_count",
    )
    weight_fields = (
        "mean_weight", "sd_weight", "coefficient_of_variation_weight",
        "minimum_weight", "maximum_weight",
    )
    corr_fields = (
        "corr_z_entity_mean_audit_context", "corr_z_entity_mean_calibration_context",
        "corr_z_entity_exposure",
    )
    for (sigma, n_entities), group in diagnostic.groupby(["sigma_weight", "N_e"], sort=True):
        flag_summary.append({
            "sigma_weight": float(sigma), "N_e": int(n_entities), "replicate_count": len(group),
            **{f"mean_{field}": float(group[field].mean()) for field in flag_fields},
        })
        weight_summary.append({
            "sigma_weight": float(sigma), "N_e": int(n_entities), "replicate_count": len(group),
            **{f"mean_{field}": float(group[field].mean()) for field in weight_fields},
        })
        corr_row: dict[str, Any] = {
            "sigma_weight": float(sigma), "N_e": int(n_entities), "replicate_count": len(group),
        }
        for field in corr_fields:
            values = group[field].to_numpy(dtype=float)
            q = np.quantile(values, [0.025, 0.975], method="linear")
            corr_row.update({
                f"{field}_mean": float(values.mean()), f"{field}_median": float(np.median(values)),
                f"{field}_sd": float(values.std(ddof=1)),
                f"{field}_empirical_2_5": float(q[0]), f"{field}_empirical_97_5": float(q[1]),
            })
        orthogonality.append(corr_row)
    return {
        "summary": summary, "contrasts": contrasts, "slopes": slopes,
        "monotonicity": monotonicity, "common": common,
        "flag_summary": flag_summary, "weight_summary": weight_summary,
        "orthogonality": orthogonality,
    }


def build_cross_stage_comparison(summaries: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    h_summary = pd.read_csv(STAGE_H_SUMMARY_PATH)
    h_slopes = pd.read_csv(STAGE_H_SLOPES_PATH)
    h_results = _load_json(STAGE_H_RESULTS_PATH)
    c_summary = pd.DataFrame(summaries["summary"])
    c_slopes = pd.DataFrame(summaries["slopes"])
    c_monotonicity = pd.DataFrame(summaries["monotonicity"])
    h_monotonicity = pd.DataFrame(h_results["monotonicity_summaries"])
    rows: list[dict[str, Any]] = []
    sources = [
        ("Stage_H_H0_CONTROL", "H", "H0_CONTROL"),
        ("Stage_H_H1_OMITTED_CONTEXT", "H", "H1_OMITTED_CONTEXT"),
        ("Stage_C_sigma_0.0", "C", 0.0),
        ("Stage_C_sigma_0.5", "C", 0.5),
        ("Stage_C_sigma_1.0", "C", 1.0),
    ]
    for source, stage, selector in sources:
        for n_entities in EXPECTED_ENTITY_COUNTS:
            if stage == "H":
                group = h_summary[(h_summary.mechanism == selector) & (h_summary.N_e == n_entities)]
                slopes = h_slopes[(h_slopes.mechanism == selector) & (h_slopes.N_e == n_entities)]
                mono = h_monotonicity[
                    (h_monotonicity.mechanism == selector) & (h_monotonicity.N_e == n_entities)
                ]
            else:
                group = c_summary[(c_summary.sigma_weight == selector) & (c_summary.N_e == n_entities)]
                slopes = c_slopes[(c_slopes.sigma_weight == selector) & (c_slopes.N_e == n_entities)]
                mono = c_monotonicity[
                    (c_monotonicity.sigma_weight == selector) & (c_monotonicity.N_e == n_entities)
                ]
            mean_by_G = {int(row.G): float(row.mean_delta) for row in group.itertuples()}
            rows.append({
                "source": source, "N_e": n_entities, "comparison_scope": (
                    "full_5_10_20_50" if n_entities == 627 else "common_5_10_20"
                ),
                "mean_delta_5": mean_by_G[5], "mean_delta_10": mean_by_G[10],
                "mean_delta_20": mean_by_G[20], "mean_delta_50": mean_by_G.get(50, ""),
                "mean_delta_5_minus_delta_20": mean_by_G[5] - mean_by_G[20],
                "mean_delta_5_minus_delta_50": (
                    mean_by_G[5] - mean_by_G[50] if n_entities == 627 else ""
                ),
                "mean_granularity_slope": float(slopes.iloc[0]["mean_granularity_slope"]),
                "monotonicity_proportion": float(mono.iloc[0]["proportion_monotone_nonincreasing"]),
                "formal_mechanism_classification_test": False,
            })
    return rows


def _csv_value(value: Any) -> Any:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) if isinstance(value, dict) else value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in fields})


def _ordered_checkpoints(
    checkpoints: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        checkpoints[(n_entities, replicate_id, _sigma_key(sigma))]
        for n_entities in EXPECTED_ENTITY_COUNTS
        for replicate_id in range(1, FORMAL_REPLICATES + 1)
        for sigma in EXPECTED_SIGMAS
    ]


def refresh_artifact_hashes(*, include_test_output: bool) -> dict[str, Any]:
    paths = [
        RESULTS_PATH, CHECKPOINT_PATH, REPLICATES_PATH, PAIRED_PATH, DIAGNOSTICS_PATH,
        SUMMARY_PATH, CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH, COMPARISON_PATH,
    ]
    if include_test_output:
        if not TEST_OUTPUT_PATH.exists():
            raise ConfigurationError("Stage C test output is missing")
        paths.append(TEST_OUTPUT_PATH)
    manifest = {
        "sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in paths},
        "test_output_included": include_test_output,
    }
    HASHES_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def finalize_outputs(
    checkpoints: Mapping[tuple[int, int, str], Mapping[str, Any]],
    config: Mapping[str, Any], *, runtime_seconds: float,
) -> dict[str, Any]:
    if len(checkpoints) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Stage C checkpoint count is not 1200")
    ordered = _ordered_checkpoints(checkpoints)
    rows = [row for record in ordered for row in record["rows"]]
    paired = [record["paired"] for record in ordered]
    diagnostics = [record["diagnostic"] for record in ordered]
    if (len(rows), len(paired), len(diagnostics)) != (
        EXPECTED_AUDIT_ROWS, EXPECTED_PAIRED_ROWS, EXPECTED_DIAGNOSTIC_ROWS,
    ):
        raise ConfigurationError("Stage C formal row-count invariant failed")
    summaries = build_summaries(rows, paired, diagnostics, config)
    comparison = build_cross_stage_comparison(summaries)
    write_csv(REPLICATES_PATH, rows, REPLICATE_FIELDS)
    write_csv(PAIRED_PATH, paired, PAIRED_FIELDS)
    write_csv(DIAGNOSTICS_PATH, diagnostics, DIAGNOSTIC_FIELDS)
    write_csv(SUMMARY_PATH, summaries["summary"], tuple(summaries["summary"][0]))
    write_csv(CONTRASTS_PATH, summaries["contrasts"], tuple(summaries["contrasts"][0]))
    write_csv(SLOPES_PATH, summaries["slopes"], tuple(summaries["slopes"][0]))
    write_csv(COMMON_GRID_PATH, summaries["common"], tuple(summaries["common"][0]))
    write_csv(COMPARISON_PATH, comparison, tuple(comparison[0]))
    invariants = {
        "H0_context_fixtures_reused": all(record["fixture_reuse_verified"] for record in ordered),
        "structural_metrics_reproduced_H0": all(record["structural_reuse_verified"] for record in ordered),
        "no_fallback": all(not row["fallback_used"] for row in rows),
        "minimum_support_at_least_20": all(row["minimum_initial_stratum_size"] >= 20 for row in rows),
        "independent_deterministic_stage_c_streams": True,
        "sigma_0_weights_exactly_one": all(
            diagnostic["mean_weight"] == 1.0 and diagnostic["sd_weight"] == 0.0
            for diagnostic in diagnostics if diagnostic["sigma_weight"] == 0.0
        ),
        "production_global_K_used": True,
        "exactly_K_flags_selected": all(
            sum(row["K_s"].values()) == row["global_K"] for row in rows
        ),
        "same_flag_vector_reused_across_G": all(
            len({row["observed_flag_ids_sha256"] for row in record["rows"]}) == 1
            for record in ordered
        ),
        "P_obs_identical_across_G": all(
            len({row["P_obs"] for row in record["rows"]}) == 1 for record in ordered
        ),
        "sum_K_s_equals_K": all(sum(row["K_s"].values()) == row["global_K"] for row in rows),
        "Stage_N0_analytical_oracle_used": True,
        "priority_function_has_no_context_argument": set(inspect.signature(allocate_exact_k_weighted).parameters) == {
            "transaction_ids", "transaction_entity_indices", "entity_weight", "allocation_uniform", "K",
        },
        "audit_level_row_count_is_4200": len(rows) == EXPECTED_AUDIT_ROWS,
        "paired_row_count_is_1200": len(paired) == EXPECTED_PAIRED_ROWS,
        "diagnostic_row_count_is_1200": len(diagnostics) == EXPECTED_DIAGNOSTIC_ROWS,
        "no_delta_ratio_output": all("ratio" not in field.lower() for field in PAIRED_FIELDS),
    }
    if not all(invariants.values()):
        raise ConfigurationError("Stage C implementation invariant failed")
    primary = next(
        row for row in summaries["contrasts"]
        if row["sigma_weight"] == 1.0 and row["N_e"] == 627
        and row["contrast"] == "delta_5_minus_delta_50"
    )
    moderate = next(
        row for row in summaries["contrasts"]
        if row["sigma_weight"] == 0.5 and row["N_e"] == 627
        and row["contrast"] == "delta_5_minus_delta_50"
    )
    result = {
        "stage": "C", "validation_status": "PASS",
        "pass_definition": "frozen Stage C design executed and implementation invariants passed",
        "scientific_expectation_used_for_pass_fail": False,
        "formal_base_dataset_count": 400, "audit_level_row_count": len(rows),
        "paired_row_count": len(paired), "diagnostic_row_count": len(diagnostics),
        "total_formal_runtime_seconds": runtime_seconds,
        "primary_scientific_contrast": primary,
        "moderate_strength_contrast": moderate,
        "summary_by_sigma_N_e_G": summaries["summary"],
        "paired_contrast_summaries": summaries["contrasts"],
        "granularity_slope_summaries": summaries["slopes"],
        "monotonicity_summaries": summaries["monotonicity"],
        "common_grid_comparison": summaries["common"],
        "entity_flag_concentration_summaries": summaries["flag_summary"],
        "entity_weight_dispersion_summaries": summaries["weight_summary"],
        "context_orthogonality_summaries": summaries["orthogonality"],
        "cross_stage_comparison": comparison,
        "implementation_invariants": invariants,
        "interpretation": {
            "post_confirmatory_simulation_validation": True,
            "mechanism_identification_test": False,
            "causal_identification": False,
            "entity_propensity_independent_of_transaction_context_by_construction": True,
        },
        "provenance": {
            "starting_commit": STARTING_COMMIT,
            "frozen_empirical_commit": FROZEN_EMPIRICAL_COMMIT,
            "stage_c_config_sha256": _sha256(CONFIG_PATH),
            "frozen_stage_h_artifact_manifest_sha256": _sha256(STAGE_H_HASH_MANIFEST_PATH),
            "frozen_stage_h_feasibility_sha256": _sha256(FEASIBILITY_PATH),
            "analytical_oracle": "simulation_validation.src.stage_n0.analytical_oracle",
            "global_budget_function": "fp_persistence.operating_point.exact_budget_k",
            "allocation": "exact_K_exponential_race_without_replacement",
        },
        "unimplemented": ["RQ2 resolution", "new empirical datasets", "new fraud models"],
    }
    RESULTS_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    refresh_artifact_hashes(include_test_output=False)
    return result


def verify_completed_outputs(
    checkpoints: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> dict[str, Any]:
    if len(checkpoints) != EXPECTED_PAIRED_ROWS:
        raise ConfigurationError("Completed Stage C checkpoint count is not 1200")
    manifest = _load_json(HASHES_PATH)
    for relative, expected in manifest.get("sha256", {}).items():
        path = ROOT / relative
        if not path.exists() or _sha256(path) != expected:
            raise ConfigurationError(f"Completed Stage C artifact hash mismatch: {relative}")
    result = _load_json(RESULTS_PATH)
    if result.get("validation_status") != "PASS" or not all(result["implementation_invariants"].values()):
        raise ConfigurationError("Completed Stage C result is not valid PASS")
    return result


def run_stage_c() -> dict[str, Any]:
    _assert_prior_stages_unchanged()
    config = load_stage_c_config()
    stage_h_config = _load_json(STAGE_H_CONFIG_PATH)
    config_hash = _sha256(CONFIG_PATH)
    checkpoints = load_checkpoints(config_hash)
    completed_paths = (
        RESULTS_PATH, REPLICATES_PATH, PAIRED_PATH, DIAGNOSTICS_PATH, SUMMARY_PATH,
        CONTRASTS_PATH, SLOPES_PATH, COMMON_GRID_PATH, COMPARISON_PATH, HASHES_PATH,
        TEST_OUTPUT_PATH,
    )
    if len(checkpoints) == EXPECTED_PAIRED_ROWS and all(path.exists() for path in completed_paths):
        return verify_completed_outputs(checkpoints)
    feasibility = load_feasibility_lookup()
    amended_h0 = load_stage_h_h0_structural_lookup()
    start = time.perf_counter()
    for n_entities in EXPECTED_ENTITY_COUNTS:
        for replicate_id in range(1, FORMAL_REPLICATES + 1):
            missing = [
                sigma for sigma in EXPECTED_SIGMAS
                if (n_entities, replicate_id, _sigma_key(sigma)) not in checkpoints
            ]
            if not missing:
                continue
            base = generate_base_fixture(
                config=config, stage_h_config=stage_h_config,
                n_entities=n_entities, replicate_id=replicate_id,
            )
            base["replicate_id"] = replicate_id
            prepared = prepare_granularity_frames(
                base=base, stage_h_config=stage_h_config, n_entities=n_entities,
                replicate_id=replicate_id, feasibility=feasibility, amended_h0=amended_h0,
            )
            for sigma in missing:
                rows, paired, diagnostic = evaluate_strength(
                    base=base, prepared=prepared, sigma_weight=sigma, config=config,
                )
                record = {
                    "stage_c_config_sha256": config_hash,
                    "fixture_reuse_verified": True, "structural_reuse_verified": True,
                    "rows": rows, "paired": paired, "diagnostic": diagnostic,
                }
                append_checkpoint(record)
                checkpoints[_checkpoint_key(paired)] = record
    elapsed = time.perf_counter() - start
    return finalize_outputs(checkpoints, config, runtime_seconds=elapsed)


def main() -> None:
    result = run_stage_c()
    print(json.dumps({
        "audit_level_row_count": result["audit_level_row_count"],
        "diagnostic_row_count": result["diagnostic_row_count"],
        "output": str(RESULTS_PATH), "paired_row_count": result["paired_row_count"],
        "total_formal_runtime_seconds": result["total_formal_runtime_seconds"],
        "validation_status": result["validation_status"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
