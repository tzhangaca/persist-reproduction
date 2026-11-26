import pandas as pd
import pytest

from fp_persistence.operating_point import exact_budget_k, select_exact_legitimate_fraction

CONFIG = {"fraction": 0.02, "exact_budget_k_rounding": "nearest_integer_half_up"}


@pytest.mark.parametrize(("n", "k"), [(0, 0), (24, 0), (49, 1), (50, 1), (74, 1), (75, 2), (100, 2), (125, 3)])
def test_frozen_integer_rounding(n, k):
    assert exact_budget_k(n, CONFIG) == k


def test_deterministic_ties_return_exact_k():
    frame = pd.DataFrame({"id": range(100, 0, -1), "score": [0.7] * 100, "legitimate": [True] * 100})
    first = select_exact_legitimate_fraction(frame, score_column="score", legitimate_column="legitimate", transaction_id_column="id", operating_point_config=CONFIG)
    second = select_exact_legitimate_fraction(frame.sample(frac=1, random_state=9), score_column="score", legitimate_column="legitimate", transaction_id_column="id", operating_point_config=CONFIG)
    assert first.k == 2
    assert first.transaction_ids == second.transaction_ids == (1, 2)


def test_exact_budget_denominator_is_legitimate_only():
    legitimate = pd.DataFrame({
        "id": range(100),
        "score": [0.1] * 100,
        "legitimate": [True] * 100,
    })
    fraud = pd.DataFrame({
        "id": range(100, 1000),
        "score": [1.0] * 900,
        "legitimate": [False] * 900,
    })
    selection = select_exact_legitimate_fraction(
        pd.concat([legitimate, fraud], ignore_index=True),
        score_column="score",
        legitimate_column="legitimate",
        transaction_id_column="id",
        operating_point_config=CONFIG,
    )
    assert selection.k == 2
    assert selection.transaction_ids == (0, 1)
