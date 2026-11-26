from __future__ import annotations

import numpy as np
import pandas as pd

from adapters.banksim_day import (
    build_day_context,
    exact_budget_select,
    permutation_reference,
    population_summary,
)


def fixture_frame() -> pd.DataFrame:
    rows = []
    event_id = 0
    for day in (149, 150):
        for entity, count in (("A", 5), ("B", 5), ("C", 3), ("D", 20)):
            for index in range(count):
                rows.append({
                    "source_event_id": event_id,
                    "step": day,
                    "customer": entity,
                    "amount": float(index + 1),
                    "category": "cat-a" if index % 2 == 0 else "cat-b",
                    "fraud": 0,
                })
                event_id += 1
    return pd.DataFrame(rows)


def naive_draws(frame, context, selected_ids, lower, upper, replicates, seed):
    working = frame[["customer", "source_event_id"]].copy().reset_index(drop=True)
    working["final_stratum_id"] = context["final_stratum_id"].to_numpy()
    working["false_positive"] = working["source_event_id"].isin(set(selected_ids)).astype("int8")
    groups = [index.to_numpy() for index in working.groupby("final_stratum_id").groups.values()]
    original = working["false_positive"].to_numpy(copy=True)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        reassigned = original.copy()
        for group in groups:
            reassigned[group] = rng.permutation(original[group])
        candidate = working.copy()
        candidate["false_positive"] = reassigned
        entity = candidate.groupby("customer")["false_positive"].agg(exposure="size", fp="sum")
        eligible = entity.loc[(entity["exposure"] >= lower) & ((entity["exposure"] <= upper) if upper else True)]
        values.append(float((eligible["fp"] >= 2).mean()))
    return np.asarray(values)


def test_day_context_has_no_fabricated_time_and_resolves_residual_hierarchy():
    frame = fixture_frame()
    context, diagnostics = build_day_context(frame, amount_cutpoints=(2.0, 4.0), minimum_stratum_size=20)
    assert "six_hour_block" not in context
    assert set(context["calendar_day"]) == {"149", "150"}
    assert context["final_stratum_id"].notna().all()
    assert [item["level"] for item in diagnostics] == [1, 2, 3]
    assert context.groupby("final_stratum_id").size().sum() == len(frame)


def test_exact_selection_is_row_order_independent_and_ties_use_event_id():
    frame = fixture_frame().iloc[:50].copy()
    scores = np.ones(len(frame))
    ids, k, threshold, ties = exact_budget_select(frame, scores)
    assert k == 1
    assert ids.tolist() == [0]
    assert threshold == 1.0
    assert ties == 50
    shuffled = frame.sample(frac=1, random_state=7)
    shuffled_scores = np.ones(len(shuffled))
    other_ids, other_k, _, _ = exact_budget_select(shuffled, shuffled_scores)
    assert other_k == k
    assert other_ids.tolist() == ids.tolist()


def test_optimized_reference_matches_naive_draw_by_draw_and_preserves_counts():
    frame = fixture_frame()
    context, _ = build_day_context(frame, amount_cutpoints=(2.0, 4.0), minimum_stratum_size=20)
    selected_ids = np.asarray([0, 1, 10, 11, 26, 27], dtype=np.int64)
    summaries, draws, diagnostics = permutation_reference(
        frame,
        context,
        selected_ids,
        population_bounds=((5, 19), (2, 4), (20, None)),
        replicates=100,
        rng_seed=2026091601,
    )
    expected = naive_draws(frame, context, selected_ids, 5, 19, 100, 2026091601)
    assert np.array_equal(draws["exposure_5_19"], expected)
    assert summaries["exposure_5_19"]["reference_expectation"] == float(expected.mean())
    assert diagnostics["total_false_positive_count"] == 6
    assert diagnostics["invariant_failures"] == 0


def test_population_zero_is_distinct_from_not_estimable():
    frame = fixture_frame()
    zero, _ = population_summary(frame, np.asarray([], dtype=np.int64), exposure_min=5, exposure_max=19)
    assert zero["status"] == "ESTIMABLE"
    assert zero["observed_repeat_fp_proportion"] == 0.0
    missing, _ = population_summary(frame, np.asarray([], dtype=np.int64), exposure_min=100, exposure_max=None)
    assert missing["status"] == "NOT_ESTIMABLE"
    assert missing["observed_repeat_fp_proportion"] is None
