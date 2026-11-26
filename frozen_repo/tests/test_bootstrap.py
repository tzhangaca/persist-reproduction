import pandas as pd

from fp_persistence.bootstrap import paired_entity_bootstrap_difference


def test_paired_entity_draws_keep_transaction_blocks():
    left = pd.DataFrame({"entity": ["a", "a", "b", "b", "b"], "value": [2, 2, 5, 5, 5]})
    right = pd.DataFrame({"entity": ["a", "a", "b", "b", "b"], "value": [1, 1, 3, 3, 3]})
    block_sizes = []
    def statistic(frame):
        if "__sampled_entity_instance__" in frame:
            sizes = tuple(frame.groupby("__sampled_entity_instance__").size())
            assert set(sizes) <= {2, 3}
            block_sizes.append(sizes)
        return frame["value"].mean()
    result = paired_entity_bootstrap_difference(left, right, entity_column="entity", statistic=statistic, replicates=12, rng_seed=3)
    assert len(result.draws) == 12
    assert len(block_sizes) == 24


def test_paired_bootstrap_supports_structured_tuple_entities():
    left = pd.DataFrame({"entity": [(1, 1), (1, 1), (1, 2), (1, 2)], "value": [2, 2, 4, 4]})
    right = pd.DataFrame({"entity": [(1, 1), (1, 1), (1, 2), (1, 2)], "value": [1, 1, 3, 3]})
    result = paired_entity_bootstrap_difference(
        left, right, entity_column="entity", statistic=lambda frame: frame.value.mean(), replicates=4, rng_seed=1,
    )
    assert len(result.draws) == 4
