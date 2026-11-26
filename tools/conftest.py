"""Stage 21 pytest configuration: hard per-test limits + shared SYNTHETIC runs.

Every test gets a SIGALRM hard limit (default 120 s; override with
``@pytest.mark.time_limit(seconds)``); exceeding it fails the test with
TIMEOUT_NOT_PASSED. The whole pytest process is additionally run under
``run_bounded.py`` so a hang inside C code is still killed from outside.
No FDH data is used anywhere in this suite.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys

import pytest

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from import_identity import import_frozen_package  # noqa: E402

import_frozen_package(ROOT / 'frozen_repo', ROOT / 'manifests' / 'pinned_frozen_git_manifest.json')

DEFAULT_LIMIT_SECONDS = 120
E2E_PERMUTATIONS = 25
E2E_BOOTSTRAPS = 25


def pytest_configure(config):
    config.addinivalue_line('markers', 'time_limit(seconds): hard per-test wall-clock limit')


@pytest.fixture(autouse=True)
def _hard_time_limit(request):
    marker = request.node.get_closest_marker('time_limit')
    seconds = int(marker.args[0]) if marker else DEFAULT_LIMIT_SECONDS

    def expire(signum, frame):
        raise TimeoutError(f'TIMEOUT_NOT_PASSED: {request.node.nodeid} exceeded {seconds}s')

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class SavedScoreModel:
    """TEST-ONLY stand-in for a fitted model: returns previously SAVED score vectors.

    Used for CONDITIONAL-ON-IDENTICAL-SCORES parity: model fitting is taken out
    of the comparison so any remaining difference can only come from the
    RQ1/RQ2 computation. This is NOT fresh-model reproducibility.
    """

    def __init__(self, metadata: dict, arrays: tuple):
        from resumable_fdh_runner import CachedEstimator, CachedPreprocessor
        self.estimator = CachedEstimator(metadata['estimator_parameters'])
        self.preprocessor = CachedPreprocessor(tuple(metadata['numeric_features']),
                                               tuple(metadata['categorical_features']))
        self._arrays = arrays
        self._calls = 0

    def predict_scores(self, frame):
        index = self._calls
        self._calls += 1
        if index >= 2:
            raise RuntimeError('SavedScoreModel: unexpected third prediction')
        scores = self._arrays[index]
        if len(scores) != len(frame):
            raise RuntimeError('SavedScoreModel: saved scores do not align with the partition')
        return scores.copy()


@contextmanager
def replay_scores_from(source_session):
    """Replace frozen fit_binary_model by saved-score replay from ``source_session`` (TEST ONLY)."""
    import fp_persistence.confirmation as confirm
    from resumable_fdh_runner import model_key
    canonical = confirm.fit_binary_model

    def fit_from_saved_scores(spec, *args, **kwargs):
        loaded = source_session.load_scores(model_key(spec))
        if loaded is None:
            raise RuntimeError(f'No saved scores for {model_key(spec)} in source session')
        return SavedScoreModel(*loaded)

    confirm.fit_binary_model = fit_from_saved_scores
    try:
        yield
    finally:
        confirm.fit_binary_model = canonical


def synthetic_run(folder: Path, kernel_mode: str, *, permutations: int = E2E_PERMUTATIONS,
                  bootstraps: int = E2E_BOOTSTRAPS, score_source=None) -> dict:
    from fp_persistence.config import load_manifest
    from fp_persistence.confirmation import ExecutionControls
    from resumable_fdh_runner import (CheckpointSession, atomic_bytes, atomic_json, identity_for,
                                      json_bytes, run_with_checkpoints)
    from stage21_synthetic_fixture import synthetic_frame
    manifest_path = ROOT / 'frozen_repo/configs/implementation_manifest.yaml'
    manifest = load_manifest(manifest_path)
    controls = ExecutionControls(permutations, 2026091601, bootstraps, 2026091602, synthetic_fixture=True)
    identity = identity_for(manifest_path, runtime={'test': 'synthetic only'}, controls=controls,
                            fixture=True, kernel_mode=kernel_mode)
    folder.mkdir(mode=0o700)
    atomic_json(folder / 'RUN_IDENTITY.json', identity)
    session = CheckpointSession(folder, identity, kernel_mode=kernel_mode)
    if score_source is None:
        results = run_with_checkpoints(synthetic_frame(), manifest, controls, session)
    else:
        with replay_scores_from(score_source):
            results = run_with_checkpoints(synthetic_frame(), manifest, controls, session)
    atomic_bytes(folder / 'SYNTHETIC_results.json', json_bytes(results))
    return {'folder': folder, 'results': json.loads(json_bytes(results)), 'identity': identity,
            'session': session, 'manifest': manifest, 'controls': controls,
            'scores': 'fresh_fit' if score_source is None else f'replayed_from:{score_source.folder}'}


def recompute_from_saved_scores(run_folder: Path, target: Path) -> dict:
    """Uninterrupted frozen recomputation conditional on the scores saved in ``run_folder``."""
    from resumable_fdh_runner import CheckpointSession, checked_json
    identity = checked_json(Path(run_folder) / 'RUN_IDENTITY.json')
    source = CheckpointSession(Path(run_folder), identity, kernel_mode=identity['kernel_mode'])
    controls = identity['controls']
    return synthetic_run(target, 'frozen', permutations=controls['permutation_replicates'],
                         bootstraps=controls['bootstrap_replicates'], score_source=source)


@pytest.fixture(scope='session')
def frozen_run(tmp_path_factory):
    """Fresh fits (the score source for conditional parity)."""
    return synthetic_run(tmp_path_factory.mktemp('stage21') / 'frozen_run', 'frozen')


@pytest.fixture(scope='session')
def frozen_replayed_run(frozen_run, tmp_path_factory):
    return synthetic_run(tmp_path_factory.mktemp('stage21') / 'frozen_replayed', 'frozen',
                         score_source=frozen_run['session'])


@pytest.fixture(scope='session')
def accelerated_replayed_run(frozen_run, tmp_path_factory):
    return synthetic_run(tmp_path_factory.mktemp('stage21') / 'accelerated_replayed', 'accelerated',
                         score_source=frozen_run['session'])


def deep_differences(a, b, path='$', limit=20):
    """EXACT structural comparison (floats by bit pattern; NaN == NaN)."""
    out = []
    stack = [(path, a, b)]
    while stack and len(out) < limit:
        p, x, y = stack.pop()
        if isinstance(x, dict) and isinstance(y, dict):
            if x.keys() != y.keys():
                out.append((p, 'keys', sorted(set(x) ^ set(y))))
                continue
            stack.extend((f'{p}.{k}', x[k], y[k]) for k in x)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append((p, 'length', len(x), len(y)))
                continue
            stack.extend((f'{p}[{i}]', u, v) for i, (u, v) in enumerate(zip(x, y)))
        elif isinstance(x, float) or isinstance(y, float):
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))) or float(x).hex() != float(y).hex():
                out.append((p, x, y))
        elif x != y or type(x) is not type(y):
            out.append((p, x, y))
    return out
