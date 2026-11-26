import pandas as pd

from fp_persistence.persistence import compute_persistence_summary, compute_repeat_fp_by_entity


def test_legitimate_exposure_and_repeat_definition():
    frame = pd.DataFrame({
        "entity": ["a"] * 6 + ["b"] * 5 + ["c"] * 7,
        "legitimate": [True] * 5 + [False] + [True] * 5 + [True] * 4 + [False] * 3,
        "fp": [1, 1, 0, 0, 0, 0] + [1, 0, 0, 0, 0] + [1, 1, 1, 1, 0, 0, 0],
    })
    entities = compute_repeat_fp_by_entity(frame, entity_column="entity", legitimate_column="legitimate", false_positive_column="fp", exposure_min=5, exposure_max=19)
    indexed = entities.set_index("entity")
    assert indexed.loc["a", "repeat_fp"]
    assert not indexed.loc["b", "repeat_fp"]
    assert not indexed.loc["c", "eligible"]
    summary = compute_persistence_summary(entities)
    assert (summary.numerator, summary.denominator, summary.proportion) == (1, 2, 0.5)

