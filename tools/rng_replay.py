"""Independent replay of the frozen RQ2 paired-bootstrap RNG stream.

Stage 21 correction 1: the frozen ``BootstrapResult.draws`` contains tuples of
ENTITY IDS (``rng.choice`` over an object array), not integer sampling
indices. Sampling indices are therefore never inferred from ``draws`` or from
any summary statistic. The only source of indices is this module, which
re-executes the exact frozen RNG calls:

    ordered  = sorted(set(left[entity_column]), key=str)
    entities = np.empty(len(ordered), dtype=object); entities[:] = ordered
    rng      = np.random.default_rng(rng_seed)
    for _ in range(replicates):
        draw = rng.choice(entities, len(entities), replace=True)

and maps each drawn object to its unique position in ``entities``. Because the
entities are unique (verified: the ID->position map must be a bijection), the
mapping is exact; equivalence with the frozen draws is then PROVEN in tests by
element-wise comparison and by comparing generator states.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable, Hashable, Iterable

import numpy as np


def frozen_entity_order(entity_values: Iterable[Hashable]) -> np.ndarray:
    """Construct the entity array exactly as frozen ``bootstrap.py`` lines 21-23."""
    ordered_entities = sorted(set(entity_values), key=str)
    entities = np.empty(len(ordered_entities), dtype=object)
    entities[:] = ordered_entities
    return entities


def position_map(entities: np.ndarray) -> dict[Hashable, int]:
    position = {entity: i for i, entity in enumerate(entities.tolist())}
    if len(position) != len(entities):
        raise ValueError('Entity IDs are not a bijection onto positions (hash/eq collision)')
    return position


def index_dtype(n_entities: int) -> np.dtype:
    if n_entities <= 0:
        raise ValueError('empty entity set')
    return np.dtype(np.uint16) if n_entities <= np.iinfo(np.uint16).max + 1 else np.dtype(np.int32)


def state_digest(rng: np.random.Generator) -> str:
    blob = json.dumps(rng.bit_generator.state, sort_keys=True, default=int).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def entities_digest(entities: np.ndarray) -> str:
    """Typed digest of the ordered entity universe (type name + repr per entry)."""
    digest = hashlib.sha256()
    for entity in entities.tolist():
        digest.update(f'{type(entity).__name__}:{entity!r}\n'.encode('utf-8'))
    return digest.hexdigest()


def matrix_digest(positions: np.ndarray) -> str:
    array = np.ascontiguousarray(positions)
    header = f'{array.dtype.str}|{array.shape}'.encode('utf-8')
    return hashlib.sha256(header + array.tobytes()).hexdigest()


@dataclass(frozen=True)
class ReplayedStream:
    entities: np.ndarray
    positions: np.ndarray            # shape (replicates, n_entities)
    state_digests: tuple[str, ...]   # generator state after each draw
    final_state_digest: str
    entities_sha256: str
    positions_sha256: str


def replay_rq2_draw_stream(
    entity_values: Iterable[Hashable], *, replicates: int, rng_seed: int,
    on_draw: Callable[[int, np.ndarray], None] | None = None,
) -> ReplayedStream:
    """Re-execute the frozen draw sequence; return exact positions and states."""
    if replicates <= 0:
        raise ValueError('replicates must be positive')
    entities = frozen_entity_order(entity_values)
    position = position_map(entities)
    n = len(entities)
    positions = np.empty((replicates, n), dtype=index_dtype(n))
    rng = np.random.default_rng(rng_seed)
    states: list[str] = []
    for b in range(replicates):
        draw = rng.choice(entities, len(entities), replace=True)
        positions[b] = np.fromiter((position[entry] for entry in draw), count=n, dtype=np.int64)
        states.append(state_digest(rng))
        if on_draw is not None:
            on_draw(b, draw)
    return ReplayedStream(entities, positions, tuple(states), states[-1],
                          entities_digest(entities), matrix_digest(positions))


def draws_from_positions(entities: np.ndarray, positions: np.ndarray) -> tuple[tuple[Hashable, ...], ...]:
    """Rebuild frozen-style ID draws from an exact position matrix."""
    return tuple(tuple(row) for row in (entities[r] for r in positions.astype(np.intp)))


def integer_form_observation(n_entities: int, *, replicates: int, rng_seed: int) -> dict[str, Any]:
    """RECORDED OBSERVATION ONLY: does rng.choice(n, n) equal the object-array form?

    No Stage 21 kernel relies on this; all kernels use the array form.
    """
    entities = np.empty(n_entities, dtype=object)
    entities[:] = list(range(n_entities))
    a = np.random.default_rng(rng_seed)
    b = np.random.default_rng(rng_seed)
    equal = True
    for _ in range(replicates):
        from_array = a.choice(entities, n_entities, replace=True).astype(np.int64)
        from_int = b.choice(n_entities, n_entities, replace=True)
        if not np.array_equal(from_array, from_int):
            equal = False
            break
    return {'n_entities': n_entities, 'replicates': replicates,
            'integer_form_equals_array_form': equal,
            'final_states_equal': state_digest(a) == state_digest(b),
            'relied_upon_by_kernels': False}


class RecordingGenerator:
    """Transparent Generator proxy recording the state digest after each call.

    Used only in tests to capture the RNG state sequence inside UNMODIFIED
    frozen functions (which call ``np.random.default_rng``) and inside the
    accelerated kernels, by temporarily patching ``numpy.random.default_rng``.
    """

    def __init__(self, generator: np.random.Generator, log: list[str]):
        self._generator = generator
        self._log = log

    def choice(self, *args: Any, **kwargs: Any) -> Any:
        out = self._generator.choice(*args, **kwargs)
        self._log.append(state_digest(self._generator))
        return out

    def permutation(self, *args: Any, **kwargs: Any) -> Any:
        out = self._generator.permutation(*args, **kwargs)
        self._log.append(state_digest(self._generator))
        return out

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f'RecordingGenerator does not proxy {name!r}; unexpected RNG use')


def recording_factory(log: list[str]) -> Callable[..., RecordingGenerator]:
    real = np.random.default_rng

    def factory(*args: Any, **kwargs: Any) -> RecordingGenerator:
        return RecordingGenerator(real(*args, **kwargs), log)

    factory.real_default_rng = real  # type: ignore[attr-defined]
    return factory
