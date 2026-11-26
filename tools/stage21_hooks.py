"""Stage 21 call-boundary hooks around UNMODIFIED frozen confirmation code.

RQ1: ``confirm._persistence_for_population`` is wrapped transparently (it still
runs, unchanged) only to expose its ``entity_column``/``exposure_min``/
``exposure_max`` to the replaced ``confirm.simulate_context_reference``, whose
frozen ``statistic`` closure hides them. ``minimum_false_positives=2`` is the
literal in frozen ``confirmation.py`` (``_persistence_for_population``).

RQ2: ``indexed_rq2`` runs either the frozen bootstrap (then independently
replays the RNG stream to obtain exact positions and PROVES they reproduce
``result.draws``), or the accelerated kernel.

Runtime guards (first K replicates against the frozen function) are
PROTECTIVE ONLY. Scientific evidence is the full-2000 parity receipt.
On any mismatch: ``ParityGuardFailure`` (hard stop; never a silent fallback).
"""
from __future__ import annotations

from contextlib import contextmanager
import contextvars
from typing import Any, Callable

import numpy as np

from accelerated_kernels import IndexedBootstrap, fast_frozen_null_reference, fast_frozen_rq2_bootstrap_indexed
from rng_replay import draws_from_positions, replay_rq2_draw_stream

FROZEN_MINIMUM_FALSE_POSITIVES = 2
FROZEN_LEGITIMATE_COLUMN = 'legitimate'

_population: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    'stage21_rq1_population', default=None)


class ParityGuardFailure(RuntimeError):
    """RUN_HALTED_PARITY_FAILURE: accelerated output differs from frozen."""


def _bits(values: Any) -> list[str]:
    return [float(x).hex() for x in values]


def bitwise_equal(a: Any, b: Any) -> bool:
    return _bits(a) == _bits(b)


@contextmanager
def accelerated_rq1(confirm: Any, *, guard_replicates: int = 3,
                    on_reference: Callable[[dict[str, Any], Any], None] | None = None):
    """Replace the frozen RQ1 context reference with the accelerated kernel."""
    original_population = confirm._persistence_for_population
    original_simulate = confirm.simulate_context_reference

    def population_wrapper(legitimate_audit: Any, **kwargs: Any) -> Any:
        token = _population.set({'entity_column': kwargs['entity_column'],
                                 'exposure_min': kwargs['exposure_min'],
                                 'exposure_max': kwargs['exposure_max']})
        try:
            return original_population(legitimate_audit, **kwargs)
        finally:
            _population.reset(token)

    def simulate_replacement(frame: Any, *, stratum_column: str, false_positive_column: str,
                             statistic: Callable[[Any], float], replicates: int, rng_seed: int) -> Any:
        population = _population.get()
        if population is None:
            raise ParityGuardFailure('simulate_context_reference called outside a hooked population')
        k = min(int(guard_replicates), int(replicates))
        guard = None
        if k > 0:
            guard = original_simulate(frame, stratum_column=stratum_column,
                                      false_positive_column=false_positive_column,
                                      statistic=statistic, replicates=k, rng_seed=rng_seed)
        fast = fast_frozen_null_reference(
            frame, stratum_column=stratum_column, false_positive_column=false_positive_column,
            entity_column=population['entity_column'], legitimate_column=FROZEN_LEGITIMATE_COLUMN,
            exposure_min=population['exposure_min'], exposure_max=population['exposure_max'],
            minimum_false_positives=FROZEN_MINIMUM_FALSE_POSITIVES,
            replicates=replicates, rng_seed=rng_seed)
        if guard is not None and not bitwise_equal(guard.replicates, fast.replicates[:k]):
            raise ParityGuardFailure(f'RQ1 guard mismatch on first {k} replicates for {population}')
        if on_reference is not None:
            on_reference(population, fast)
        return fast

    confirm._persistence_for_population = population_wrapper
    confirm.simulate_context_reference = simulate_replacement
    try:
        yield
    finally:
        confirm._persistence_for_population = original_population
        confirm.simulate_context_reference = original_simulate


def indexed_rq2(left: Any, right: Any, *, mode: str, original: Callable[..., Any],
                entity_column: str, statistic: Callable[[Any], float], replicates: int,
                rng_seed: int, ci_level: float, guard_replicates: int = 1,
                ) -> tuple[Any, IndexedBootstrap]:
    """Return (frozen-compatible BootstrapResult, IndexedBootstrap with positions)."""
    from fp_persistence.schema import BootstrapResult

    if mode == 'frozen':
        result = original(left, right, entity_column=entity_column, statistic=statistic,
                          replicates=replicates, rng_seed=rng_seed, ci_level=ci_level)
        replay = replay_rq2_draw_stream(left[entity_column], replicates=replicates, rng_seed=rng_seed)
        rebuilt = draws_from_positions(replay.entities, replay.positions)
        if len(rebuilt) != len(result.draws) or any(
                a != b or any(type(x) is not type(y) for x, y in zip(a, b))
                for a, b in zip(rebuilt, result.draws)):
            raise ParityGuardFailure('Independent RNG replay does not reproduce frozen draws')
        indexed = IndexedBootstrap(np.asarray(result.differences, dtype=np.float64), result.estimate,
                                   tuple(result.interval), replay.entities, replay.positions)
        return result, indexed
    if mode != 'accelerated':
        raise ValueError(f'unknown kernel mode {mode!r}')
    frozen_estimate = float(statistic(left) - statistic(right))
    k = min(int(guard_replicates), int(replicates))
    guard = None
    if k > 0:
        guard = original(left, right, entity_column=entity_column, statistic=statistic,
                         replicates=k, rng_seed=rng_seed, ci_level=ci_level)
    fast = fast_frozen_rq2_bootstrap_indexed(left, right, entity_column=entity_column,
                                             replicates=replicates, rng_seed=rng_seed, ci_level=ci_level)
    if not bitwise_equal([frozen_estimate], [fast.estimate]):
        raise ParityGuardFailure('RQ2 guard: frozen statistic closure disagrees with kernel estimate')
    if guard is not None:
        if not bitwise_equal(guard.differences, fast.differences[:k]):
            raise ParityGuardFailure(f'RQ2 guard mismatch on first {k} differences')
        if draws_from_positions(fast.entities, fast.positions[:k]) != tuple(guard.draws):
            raise ParityGuardFailure(f'RQ2 guard mismatch on first {k} entity draws')
    # Downstream frozen code reads only estimate/interval; ID draws are kept
    # exactly as (entities, positions) in the checkpoint instead of tuples.
    result = BootstrapResult(tuple(fast.differences.tolist()), fast.estimate, fast.interval, ())
    return result, fast
