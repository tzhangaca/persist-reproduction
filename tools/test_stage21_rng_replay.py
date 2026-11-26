"""Stage 21: RNG replay helpers (sampling indices are never inferred)."""
from __future__ import annotations

import numpy as np
import pytest

from rng_replay import (draws_from_positions, frozen_entity_order, index_dtype, integer_form_observation,
                        position_map, replay_rq2_draw_stream)


def test_position_map_rejects_non_bijective_universe():
    collide = np.empty(2, dtype=object)
    collide[:] = [1, 1.0]  # equal under hash/eq -> cannot be a bijection
    with pytest.raises(ValueError, match='bijection'):
        position_map(collide)


def test_index_dtype_boundaries():
    assert index_dtype(65536) == np.uint16
    assert index_dtype(65537) == np.int32
    with pytest.raises(ValueError):
        index_dtype(0)


def test_frozen_entity_order_matches_frozen_construction():
    values = [5, 'b', 12, 'a', 5]
    entities = frozen_entity_order(values)
    assert entities.dtype == object
    assert entities.tolist() == sorted(set(values), key=str)


def test_replay_positions_rebuild_draws_and_states_are_recorded():
    stream = replay_rq2_draw_stream([3, 1, 2, 'x'], replicates=50, rng_seed=123)
    rng = np.random.default_rng(123)
    entities = frozen_entity_order([3, 1, 2, 'x'])
    expected = tuple(tuple(rng.choice(entities, len(entities), replace=True)) for _ in range(50))
    assert draws_from_positions(stream.entities, stream.positions) == expected
    assert len(stream.state_digests) == 50 and len(set(stream.state_digests)) == 50


def test_integer_form_is_only_a_recorded_observation():
    record = integer_form_observation(10, replicates=20, rng_seed=1)
    assert record['relied_upon_by_kernels'] is False
