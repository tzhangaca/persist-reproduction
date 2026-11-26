"""Prespecified RQ2 practical-equivalence comparison family."""

from dataclasses import dataclass
from itertools import combinations

MODEL_CONFIGURATIONS = ("LGBM-Base", "LGBM-Small", "LGBM-Large")
MODEL_SEEDS = (20260916, 101, 202, 303)


@dataclass(frozen=True, order=True)
class ModelRun:
    configuration: str
    seed: int


@dataclass(frozen=True)
class EquivalenceComparison:
    left: ModelRun
    right: ModelRun
    comparison_type: str


def generate_rq2_comparison_pairs() -> tuple[EquivalenceComparison, ...]:
    """Return all 30 frozen pairs without accepting performance-based inputs."""
    within = tuple(
        EquivalenceComparison(
            ModelRun(configuration, left_seed),
            ModelRun(configuration, right_seed),
            "within_configuration_seed",
        )
        for configuration in MODEL_CONFIGURATIONS
        for left_seed, right_seed in combinations(MODEL_SEEDS, 2)
    )
    between = tuple(
        EquivalenceComparison(
            ModelRun(left_configuration, seed),
            ModelRun(right_configuration, seed),
            "between_configuration_same_seed",
        )
        for left_configuration, right_configuration in combinations(MODEL_CONFIGURATIONS, 2)
        for seed in MODEL_SEEDS
    )
    return within + between
