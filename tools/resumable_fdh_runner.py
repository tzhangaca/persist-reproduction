#!/usr/bin/env python3
"""PRIVATE checkpoint/resume execution for the exact pinned frozen confirmation.

Stage 21 revision of the Stage 7 adapter. The canonical frozen
``run_confirmation_frame`` and its scientific functions are NEVER edited. This
external adapter intercepts call boundaries, persists actual returned values,
and replays verified values on resume.

Stage 21 additions (see README_STAGE21.md):
  * import-identity guard on the ACTUALLY LOADED frozen modules;
  * identity schema v2 (kernel mode/SHAs, parity receipt, threads, machine);
  * ``--kernels frozen|accelerated``; accelerated requires a full-2000 parity
    receipt bound to the current sources and runtime, else ACCELERATION_NOT_AUTHORIZED;
  * complete RQ2 bootstrap persistence: all differences + exact position matrix
    (from the identical RNG calls, never inferred from ``draws``);
  * TASK_START/TASK_DONE/HEARTBEAT events and a SIGTERM handler for
    ``supervised_run.py`` (real per-task timeouts with safe termination).

Full FDH requires the author's local SHA-verified data, prereg, and runtime.
Checkpoint files include individual entity IDs and are PRIVATE.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import signal
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

# Reuse exact integrity checks from Stage 6.
import portable_fdh_runner as original  # noqa: E402

SCHEMA = 'resumable-fdh-stage21-v2'
TOTAL_MODELS = 28
TOTAL_RQ2_PAIRS = 30
KERNEL_MODES = ('frozen', 'accelerated')
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
STAGE21_SOURCES = ('tools/resumable_fdh_runner.py', 'tools/accelerated_kernels.py', 'tools/rng_replay.py',
                   'tools/stage21_hooks.py', 'tools/import_identity.py', 'tools/portable_fdh_runner.py')
PINNED_MANIFEST = original.ROOT / 'manifests' / 'pinned_frozen_git_manifest.json'
HOOKED_ATTRIBUTES = ('fit_binary_model', 'evaluate_model_scores', 'paired_entity_bootstrap_difference',
                     'compute_persistence_summary', '_persistence_for_population',
                     'simulate_context_reference')


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(event: str, **kwargs: Any) -> None:
    print(json.dumps({'at_utc': stamp(), 'event': event, **kwargs}, sort_keys=True, default=str), flush=True)


def json_bytes(payload: Any, *, strict: bool = False) -> bytes:
    # Interim checkpoints preserve frozen NaN/Infinity if the scientific
    # routine returns them; the final publication-facing bundle stays strict.
    return (json.dumps(payload, allow_nan=not strict, indent=2, sort_keys=True,
                       default=original_json_default) + '\n').encode('utf-8')


def original_json_default(x: Any) -> Any:
    from dataclasses import asdict, is_dataclass
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if isinstance(x, tuple):
        return list(x)
    raise TypeError(f'Unsupported JSON value {type(x).__name__}')


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def file_sha(path: Path) -> str:
    return original.sha(Path(path))


def atomic_bytes(path: Path, blob: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.incomplete-{os.getpid()}')
    with tmp.open('xb') as f:
        os.chmod(tmp, 0o600)
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Single-file integrity envelope; corrupt/incomplete checkpoints fail closed."""
    base = json_bytes(payload)
    atomic_bytes(path, json_bytes({'sha256': digest(base), 'payload': payload}))


def checked_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding='utf-8'))
    expected = digest(json_bytes(obj['payload']))
    if obj['sha256'] != expected:
        raise RuntimeError(f'CHECKPOINT INTEGRITY FAILURE: {path}')
    return obj['payload']


def npz_blob(**arrays: np.ndarray) -> bytes:
    with io.BytesIO() as b:
        np.savez_compressed(b, **arrays)
        return b.getvalue()


def load_npz_blob(blob: bytes, *names: str) -> tuple[np.ndarray, ...]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as arr:
        return tuple(arr[name].copy() for name in names)


def frame_payload(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Typed, lossless representation of the simple frozen entity summary.

    Deliberately NO pickle deserialization. Refuse columns we cannot preserve.
    """
    encoded = []
    for name in frame.columns:
        s = frame[name]
        dtype = str(s.dtype)
        if dtype.startswith(('int', 'uint')):
            values = [int(x) for x in s.tolist()]
        elif dtype == 'bool':
            values = [bool(x) for x in s.tolist()]
        elif dtype in ('object', 'string', 'str'):
            values = []
            for x in s.tolist():
                if x is not None and not isinstance(x, (str, int, float, bool, np.integer)):
                    raise TypeError(f'Unsupported entity scalar {type(x)}')
                values.append(x)
        elif dtype.startswith('float'):
            values = [float(x) for x in s.tolist()]
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite entity frame values are not checkpoint safe')
        else:
            raise TypeError(f'Unsupported entity frame dtype: {name}: {dtype}')
        encoded.append({'name': name, 'dtype': dtype, 'values': values})
    return encoded


def restore_frame(columns: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({col['name']: pd.Series(col['values'], dtype=col['dtype']) for col in columns})


_ENTITY_TYPES = {'int': int, 'str': str, 'int64': np.int64, 'int32': np.int32}


def encode_entities(entities: np.ndarray) -> list[list[Any]]:
    """Typed entity universe; exact type is preserved so draws rebuild exactly."""
    out = []
    for entity in entities.tolist() if isinstance(entities, np.ndarray) else entities:
        name = type(entity).__name__
        if name not in _ENTITY_TYPES or isinstance(entity, bool):
            raise TypeError(f'Unsupported entity identifier type for draw checkpoint: {name}')
        out.append([name, entity.item() if isinstance(entity, np.generic) else entity])
    return out


def decode_entities(encoded: list[list[Any]]) -> np.ndarray:
    entities = np.empty(len(encoded), dtype=object)
    entities[:] = [_ENTITY_TYPES[name](value) for name, value in encoded]
    return entities


def model_key(spec: Any) -> str:
    name = str(spec.configuration)
    if not name.replace('-', '').isalnum():
        raise ValueError('Unsafe model configuration')
    return f'{name}__{int(spec.seed)}'


class PauseAfterCheckpoint(Exception):
    pass


@dataclass
class CachedEstimator:
    parameters: dict[str, Any]

    def get_params(self) -> dict[str, Any]:
        return self.parameters


@dataclass
class CachedPreprocessor:
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]


class ScoreProxy:
    """Caches score vectors immediately, BEFORE slow permutations begin."""

    def __init__(self, checkpoint: 'CheckpointSession', key: str,
                 fitted: Any | None, info: dict[str, Any] | None = None,
                 arrays: tuple[np.ndarray, np.ndarray] | None = None):
        self.session = checkpoint
        self.key = key
        self.fitted = fitted
        if fitted is not None:
            self.estimator = fitted.estimator
            self.preprocessor = fitted.preprocessor
        else:
            assert info is not None
            self.estimator = CachedEstimator(info['estimator_parameters'])
            self.preprocessor = CachedPreprocessor(tuple(info['numeric_features']),
                                                   tuple(info['categorical_features']))
        self.arrays = arrays
        self.call_number = 0
        self.computed = []

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        number = self.call_number
        self.call_number += 1
        if number >= 2:
            raise RuntimeError('Unexpected third score prediction')
        if self.arrays is not None:
            scores = self.arrays[number]
        elif self.fitted is None:
            # A verified, completed model result is replayed in the adjacent
            # evaluate_model_scores hook; scores are not recomputed or consumed.
            return np.zeros(len(frame), dtype=np.float64)
        else:
            scores = self.fitted.predict_scores(frame)
            self.computed.append(np.asarray(scores, dtype=np.float64))
            if number == 1:
                self.session.save_scores(self.key, self, tuple(self.computed))
        if len(scores) != len(frame):
            raise RuntimeError(f'Score shape mismatch for {self.key}')
        return scores

    def metadata(self) -> dict[str, Any]:
        return {'estimator_parameters': self.estimator.get_params(),
                'numeric_features': list(self.preprocessor.numeric_features),
                'categorical_features': list(self.preprocessor.categorical_features)}


def alert_digests(alerts: tuple[Any, ...] | list[Any]) -> dict[str, Any]:
    """Order-sensitive vs membership-only alert digests (kept separately)."""
    ordered = '\n'.join(map(str, alerts)).encode('utf-8')
    members = '\n'.join(sorted(map(str, set(alerts)))).encode('utf-8')
    return {'ordered_alert_sha256': digest(ordered), 'membership_alert_sha256': digest(members),
            'alert_count': len(alerts), 'distinct_alert_count': len(set(alerts))}


class CheckpointSession:
    def __init__(self, folder: Path, identity: dict[str, Any], *, max_new_models: int | None = None,
                 max_new_pairs: int | None = None, kernel_mode: str = 'frozen',
                 guard_rq1_replicates: int = 3, guard_rq2_replicates: int = 1,
                 guard_rq2_all_pairs: bool = False):
        if kernel_mode not in KERNEL_MODES:
            raise ValueError(f'kernel_mode must be one of {KERNEL_MODES}')
        if identity.get('kernel_mode', 'frozen') != kernel_mode:
            raise RuntimeError('Session kernel_mode differs from the run identity kernel_mode')
        self.folder = folder
        self.identity = identity
        self.identity_sha = digest(json_bytes(identity))
        self.model_dir = folder / 'checkpoints' / 'models'
        self.score_dir = folder / 'checkpoints' / 'scores'
        self.pair_dir = folder / 'checkpoints' / 'rq2_pairs'
        self.draws_dir = folder / 'checkpoints' / 'rq2_draws'
        self.new_models = 0
        self.new_pairs = 0
        self.max_new_models = max_new_models
        self.max_new_pairs = max_new_pairs
        self.kernel_mode = kernel_mode
        self.guard_rq1_replicates = guard_rq1_replicates
        self.guard_rq2_replicates = guard_rq2_replicates
        self.guard_rq2_all_pairs = guard_rq2_all_pairs
        self.rq2_guards_done = 0
        self.current_key = None
        self.active_proxy = None
        self.frame_to_key: dict[int, str] = {}
        self.original_fit = None
        self.original_evaluate = None
        self.original_bootstrap = None
        self._active_spec = None
        self._log_path = folder / 'run_events.jsonl'
        self._event_lock = threading.RLock()
        self.active_phase = 'INIT'
        self.statistic_calls = 0
        self.current_task: dict[str, Any] | None = None
        self.heartbeat_paused = False
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self.hook_snapshot: dict[str, Any] | None = None

    # ------------------------------------------------------------ events
    def event(self, name: str, *, echo: bool = True, **kwargs: Any) -> None:
        payload = {'at_utc': stamp(), 'monotonic': time.monotonic(), 'pid': os.getpid(),
                   'event': name, **kwargs}
        with self._event_lock:
            self._log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._log_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(payload, sort_keys=True, default=str) + '\n')
                f.flush()
        if echo:
            log(name, **kwargs)

    def task_start(self, kind: str, task_id: str) -> None:
        self.current_task = {'task_kind': kind, 'task_id': task_id, 'started_monotonic': time.monotonic()}
        self.event('TASK_START', task_kind=kind, task_id=task_id)

    def task_done(self, kind: str, task_id: str) -> None:
        started = (self.current_task or {}).get('started_monotonic')
        elapsed = None if started is None else round(time.monotonic() - started, 3)
        self.current_task = None
        self.event('TASK_DONE', task_kind=kind, task_id=task_id, task_seconds=elapsed)

    def start_heartbeat(self, interval_seconds: float) -> None:
        """Liveness only: proves the process is alive, NOT that it progresses.

        Progress is bounded separately by supervised_run.py per-task timeouts.
        """
        if interval_seconds <= 0 or self._heartbeat_thread is not None:
            return

        def beat() -> None:
            while not self._heartbeat_stop.wait(interval_seconds):
                if not self.heartbeat_paused:
                    task = self.current_task or {}
                    self.event('HEARTBEAT', echo=False, task_id=task.get('task_id'),
                               task_kind=task.get('task_kind'))

        self._heartbeat_thread = threading.Thread(target=beat, name='stage21-heartbeat', daemon=True)
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5)
            self._heartbeat_thread = None

    def install_sigterm_handler(self) -> None:
        """On SIGTERM: record one event, then exit immediately WITHOUT writing checkpoints.

        Completed checkpoints are safe because every write is tmp+fsync+os.replace;
        an interrupted write leaves only an ``.incomplete-*`` file, which is ignored.
        """
        def handler(signum: int, _frame: Any) -> None:
            try:
                self.event('TERMINATED_BY_SUPERVISOR', echo=False, signal=signum,
                           task=(self.current_task or {}).get('task_id'))
            finally:
                os._exit(143)

        signal.signal(signal.SIGTERM, handler)

    # ------------------------------------------------------------ envelopes
    def save(self, path: Path, data: dict[str, Any]) -> None:
        atomic_json(path, {'schema': SCHEMA, 'identity_sha256': self.identity_sha, **data})

    def load(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        payload = checked_json(path)
        if payload.get('schema') != SCHEMA or payload.get('identity_sha256') != self.identity_sha:
            raise RuntimeError(f'Checkpoint provenance mismatch: {path}')
        return payload

    def score_paths(self, key: str) -> tuple[Path, Path]:
        return self.score_dir / f'{key}.npz', self.score_dir / f'{key}.json'

    def save_scores(self, key: str, proxy: ScoreProxy, arrays: tuple[np.ndarray, np.ndarray]) -> None:
        npz, meta = self.score_paths(key)
        blob = npz_blob(audit=arrays[0], validation=arrays[1])
        atomic_bytes(npz, blob)
        self.save(meta, {'key': key, 'npz_sha256': digest(blob), 'metadata': proxy.metadata(),
                         'array_lengths': [len(x) for x in arrays]})
        self.event('SCORES_SAVED', model=key, bytes=len(blob))

    def load_scores(self, key: str) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]] | None:
        npz, meta = self.score_paths(key)
        if not meta.exists() and not npz.exists():
            return None
        if not meta.exists() or not npz.exists():
            self.event('INCOMPLETE_SCORES_IGNORED', model=key)
            return None
        information = self.load(meta)
        assert information is not None
        blob = npz.read_bytes()
        if digest(blob) != information['npz_sha256']:
            raise RuntimeError(f'Score checkpoint corrupted: {npz}')
        arrays = load_npz_blob(blob, 'audit', 'validation')
        if [len(x) for x in arrays] != information['array_lengths']:
            raise RuntimeError(f'Score shapes corrupted: {npz}')
        return information['metadata'], arrays

    def model_path(self, key: str) -> Path:
        return self.model_dir / f'{key}.json'

    # ------------------------------------------------------------ models
    def fit(self, spec: Any, *args: Any, **kwargs: Any) -> ScoreProxy:
        key = model_key(spec)
        self.current_key = key
        complete = self.load(self.model_path(key))
        if complete is not None:
            if complete['spec'] != spec_metadata(spec):
                raise RuntimeError(f'Cached model specification mismatch: {key}')
            self.event('MODEL_REPLAY', model=key)
            self.active_proxy = ScoreProxy(self, key, None, complete['fitted'])
        else:
            partial = self.load_scores(key)
            if partial is not None:
                self.event('SCORES_REPLAY', model=key)
                meta, arrays = partial
                self.active_proxy = ScoreProxy(self, key, None, meta, arrays)
            else:
                self.event('MODEL_FIT_START', model=key, completed_models=len(list(self.model_dir.glob('*.json'))),
                           total_models=TOTAL_MODELS)
                self.task_start('model_fit', f'fit:{key}')
                fitted = self.original_fit(spec, *args, **kwargs)
                self.task_done('model_fit', f'fit:{key}')
                self.event('MODEL_FIT_FINISHED', model=key)
                self.active_proxy = ScoreProxy(self, key, fitted)
        return self.active_proxy

    def evaluate(self, **kwargs: Any) -> tuple[Any, ...]:
        key = self.current_key
        if key is None or self.active_proxy is None:
            raise RuntimeError('No active model at evaluate boundary')
        completed = self.load(self.model_path(key))
        if completed is not None:
            entity_frame = restore_frame(completed['entity_frame'])
            self.frame_to_key[id(entity_frame)] = key
            return completed['output'], entity_frame, tuple(completed['alerts'])
        self.active_phase = f'EVALUATE_{key}'
        self.statistic_calls = 0
        self.event('MODEL_EVALUATE_START', model=key, permutation_replicates=kwargs['controls'].permutation_replicates,
                   kernel_mode=self.kernel_mode)
        self.task_start('model_evaluate', f'evaluate:{key}')
        outcome, entity_frame, alerts = self.original_evaluate(**kwargs)
        self.save(self.model_path(key), {
            'key': key, 'spec': self.active_spec, 'output': outcome,
            'entity_frame': frame_payload(entity_frame), 'alerts': list(alerts),
            'alert_digests': alert_digests(alerts),
            'fitted': self.active_proxy.metadata(), 'kernel_mode': self.kernel_mode,
        })
        self.task_done('model_evaluate', f'evaluate:{key}')
        self.frame_to_key[id(entity_frame)] = key
        self.active_phase = 'AFTER_MODEL'
        self.new_models += 1
        self.event('MODEL_COMPLETED', model=key, new_models=self.new_models,
                   completed_models=len(list(self.model_dir.glob('*.json'))), total_models=TOTAL_MODELS)
        if self.max_new_models is not None and self.new_models >= self.max_new_models:
            raise PauseAfterCheckpoint(f'Paused at {self.new_models} newly completed model(s)')
        return outcome, entity_frame, alerts

    @property
    def active_spec(self) -> dict[str, Any]:
        if self._active_spec is None:
            raise RuntimeError('Missing active model specification')
        return self._active_spec

    def fit_hook(self, spec: Any, *args: Any, **kwargs: Any) -> ScoreProxy:
        self._active_spec = spec_metadata(spec)
        return self.fit(spec, *args, **kwargs)

    # ------------------------------------------------------------ RQ2 draws
    def pair_paths(self, pair: str) -> tuple[Path, Path]:
        return self.pair_dir / f'{pair}.json', self.pair_dir / f'{pair}.npz'

    def _save_draw_matrix(self, name: str, entities: np.ndarray, positions: np.ndarray,
                          *, rng_seed: int, replicates: int) -> dict[str, Any]:
        from rng_replay import entities_digest, matrix_digest
        blob = npz_blob(positions=positions)
        atomic_bytes(self.draws_dir / f'{name}.npz', blob)
        info = {'name': name, 'npz_sha256': digest(blob), 'entities': encode_entities(entities),
                'entities_sha256': entities_digest(entities), 'positions_sha256': matrix_digest(positions),
                'dtype': str(positions.dtype), 'shape': list(positions.shape), 'rng_seed': rng_seed,
                'replicates': replicates,
                'source': 'identical frozen rng.choice(entities_object_array, n, replace=True) calls'}
        self.save(self.draws_dir / f'{name}.json', info)
        return info

    def load_draw_matrix(self, name: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        from rng_replay import entities_digest, matrix_digest
        info = self.load(self.draws_dir / f'{name}.json')
        if info is None:
            raise RuntimeError(f'Missing RQ2 draw matrix {name}')
        blob = (self.draws_dir / f'{name}.npz').read_bytes()
        if digest(blob) != info['npz_sha256']:
            raise RuntimeError(f'RQ2 draw matrix corrupted: {name}')
        (positions,) = load_npz_blob(blob, 'positions')
        entities = decode_entities(info['entities'])
        if matrix_digest(positions) != info['positions_sha256'] or entities_digest(entities) != info['entities_sha256'] \
                or str(positions.dtype) != info['dtype'] or list(positions.shape) != info['shape']:
            raise RuntimeError(f'RQ2 draw matrix content mismatch: {name}')
        return info, entities, positions

    def save_pair(self, pair: str, spec: dict[str, Any], result: Any, indexed: Any) -> dict[str, Any]:
        from rng_replay import entities_digest, matrix_digest
        replicates, seed = spec['replicates'], spec['rng_seed']
        differences = np.asarray(indexed.differences, dtype=np.float64)
        if differences.shape != (replicates,) or indexed.positions.shape[0] != replicates:
            raise RuntimeError(f'RQ2 pair {pair}: incomplete draw payload')
        tail = (1.0 - spec['ci_level']) / 2
        recomputed = tuple(float(x) for x in np.quantile(differences.tolist(), [tail, 1 - tail]))
        if [x.hex() for x in recomputed] != [float(x).hex() for x in result.interval]:
            raise RuntimeError(f'RQ2 pair {pair}: interval not reproducible from saved differences')
        entities_sha = entities_digest(indexed.entities)
        positions_sha = matrix_digest(indexed.positions)
        shared = f'shared__{entities_sha[:20]}__seed{seed}__B{replicates}'
        shared_meta = self.draws_dir / f'{shared}.json'
        if shared_meta.exists():
            info, _, _ = self.load_draw_matrix(shared)
            if info['positions_sha256'] == positions_sha and info['entities_sha256'] == entities_sha:
                draws_ref, shared_flag = shared, True
            else:
                draws_ref, shared_flag = f'pair__{pair}', False
                self._save_draw_matrix(draws_ref, indexed.entities, indexed.positions,
                                       rng_seed=seed, replicates=replicates)
                self.event('RQ2_DRAW_MATRIX_NOT_SHARED', pair=pair)
        else:
            self._save_draw_matrix(shared, indexed.entities, indexed.positions, rng_seed=seed, replicates=replicates)
            draws_ref, shared_flag = shared, True
        envelope, diffs_path = self.pair_paths(pair)
        blob = npz_blob(differences=differences)
        atomic_bytes(diffs_path, blob)
        payload = {'pair': pair, 'spec': spec, 'estimate': result.estimate, 'interval': list(result.interval),
                   'draw_count': len(differences),
                   'draw_values_sha256': digest(json_bytes(list(result.differences))),
                   'differences_npz_sha256': digest(blob),
                   'differences_hex_sha256': digest(''.join(float(x).hex() for x in differences).encode()),
                   'draws_ref': draws_ref, 'draws_matrix_shared': shared_flag,
                   'entities_sha256': entities_sha, 'positions_sha256': positions_sha,
                   'draws_identity_sha256': digest(f'{entities_sha}|{positions_sha}'.encode()),
                   'kernel_mode': self.kernel_mode}
        self.save(envelope, payload)  # written LAST: its presence marks completion
        return payload

    def load_pair(self, pair: str) -> tuple[dict[str, Any], np.ndarray] | None:
        envelope, diffs_path = self.pair_paths(pair)
        payload = self.load(envelope)
        if payload is None:
            return None
        blob = diffs_path.read_bytes()
        if digest(blob) != payload['differences_npz_sha256']:
            raise RuntimeError(f'RQ2 differences corrupted: {pair}')
        (differences,) = load_npz_blob(blob, 'differences')
        if digest(''.join(float(x).hex() for x in differences).encode()) != payload['differences_hex_sha256'] \
                or len(differences) != payload['draw_count']:
            raise RuntimeError(f'RQ2 differences content mismatch: {pair}')
        tail = (1.0 - payload['spec']['ci_level']) / 2
        recomputed = [float(x).hex() for x in np.quantile(differences.tolist(), [tail, 1 - tail])]
        if recomputed != [float(x).hex() for x in payload['interval']]:
            raise RuntimeError(f'RQ2 interval not reproducible on resume: {pair}')
        info, _, _ = self.load_draw_matrix(payload['draws_ref'])
        if info['positions_sha256'] != payload['positions_sha256'] or info['entities_sha256'] != payload['entities_sha256']:
            raise RuntimeError(f'RQ2 draw reference mismatch: {pair}')
        return payload, differences

    def load_pair_draws(self, pair: str) -> tuple[tuple[Any, ...], ...]:
        """Rebuild the exact frozen-style ID draws of a completed pair."""
        from rng_replay import draws_from_positions
        loaded = self.load_pair(pair)
        if loaded is None:
            raise RuntimeError(f'RQ2 pair not completed: {pair}')
        _, entities, positions = self.load_draw_matrix(loaded[0]['draws_ref'])
        return draws_from_positions(entities, positions)

    def bootstrap(self, left: pd.DataFrame, right: pd.DataFrame, **kwargs: Any) -> Any:
        from fp_persistence.schema import BootstrapResult
        from stage21_hooks import indexed_rq2
        left_key = self.frame_to_key.get(id(left))
        right_key = self.frame_to_key.get(id(right))
        if left_key is None or right_key is None:
            raise RuntimeError('RQ2 entity frames must originate in verified model checkpoints')
        pair = f'{left_key}__VS__{right_key}'
        spec = {'left': left_key, 'right': right_key,
                'replicates': kwargs['replicates'], 'rng_seed': kwargs['rng_seed'],
                'ci_level': kwargs['ci_level'], 'entity_column': kwargs['entity_column']}
        cached = self.load_pair(pair)
        if cached is not None:
            payload, differences = cached
            if payload['spec'] != spec:
                raise RuntimeError(f'RQ2 pair parameters mismatch: {pair}')
            self.event('RQ2_PAIR_REPLAY', pair=pair)
            # Full differences are returned; ID draws stay in the checkpoint
            # (exactly rebuildable via load_pair_draws) to bound memory.
            return BootstrapResult(tuple(differences.tolist()), payload['estimate'], tuple(payload['interval']), ())
        self.active_phase = f'RQ2_{pair}'
        self.statistic_calls = 0
        self.event('RQ2_PAIR_START', pair=pair, bootstrap_replicates=kwargs['replicates'], kernel_mode=self.kernel_mode)
        self.task_start('rq2_pair', f'rq2:{pair}')
        guard = self.guard_rq2_replicates if (self.guard_rq2_all_pairs or self.rq2_guards_done == 0) else 0
        result, indexed = indexed_rq2(left, right, mode=self.kernel_mode, original=self.original_bootstrap,
                                      entity_column=kwargs['entity_column'], statistic=kwargs['statistic'],
                                      replicates=kwargs['replicates'], rng_seed=kwargs['rng_seed'],
                                      ci_level=kwargs['ci_level'], guard_replicates=guard)
        if guard:
            self.rq2_guards_done += 1
        self.save_pair(pair, spec, result, indexed)
        self.task_done('rq2_pair', f'rq2:{pair}')
        self.active_phase = 'AFTER_RQ2_PAIR'
        self.new_pairs += 1
        self.event('RQ2_PAIR_COMPLETED', pair=pair, new_pairs=self.new_pairs,
                   completed_pairs=len(list(self.pair_dir.glob('*.json'))), total_pairs=TOTAL_RQ2_PAIRS)
        if self.max_new_pairs is not None and self.new_pairs >= self.max_new_pairs:
            raise PauseAfterCheckpoint(f'Paused at {self.new_pairs} newly completed RQ2 pair(s)')
        return result

    @contextmanager
    def attached(self):
        import fp_persistence.confirmation as confirm
        from import_identity import snapshot_attributes, verify_restored
        from stage21_hooks import accelerated_rq1
        self.hook_snapshot = snapshot_attributes(confirm, HOOKED_ATTRIBUTES)
        self.original_fit = confirm.fit_binary_model
        self.original_evaluate = confirm.evaluate_model_scores
        self.original_bootstrap = confirm.paired_entity_bootstrap_difference
        original_statistic = confirm.compute_persistence_summary

        def progress_statistic(entity_frame):
            result = original_statistic(entity_frame)
            if self.active_phase.startswith(('EVALUATE_', 'RQ2_')):
                self.statistic_calls += 1
                if self.statistic_calls % 1000 == 0:
                    self.event('STATISTIC_PROGRESS', echo=False, phase=self.active_phase,
                               statistic_calls=self.statistic_calls)
            return result

        with ExitStack() as stack:
            if self.kernel_mode == 'accelerated':
                stack.enter_context(accelerated_rq1(confirm, guard_replicates=self.guard_rq1_replicates))
            confirm.fit_binary_model = self.fit_hook
            confirm.evaluate_model_scores = self.evaluate
            confirm.paired_entity_bootstrap_difference = self.bootstrap
            confirm.compute_persistence_summary = progress_statistic
            try:
                yield
            finally:
                confirm.fit_binary_model = self.original_fit
                confirm.evaluate_model_scores = self.original_evaluate
                confirm.paired_entity_bootstrap_difference = self.original_bootstrap
                confirm.compute_persistence_summary = original_statistic
        verify_restored(confirm, self.hook_snapshot)


def spec_metadata(spec: Any) -> dict[str, Any]:
    return {'family': spec.family, 'configuration': spec.configuration,
            'seed': spec.seed, 'parameters': dict(spec.parameters)}


def run_with_checkpoints(frame: pd.DataFrame, manifest: dict[str, Any], controls: Any,
                         session: CheckpointSession) -> dict[str, Any]:
    """Actual frozen function is invoked directly, unchanged, in source order."""
    from fp_persistence.confirmation import run_confirmation_frame
    with session.attached():
        return run_confirmation_frame(frame, environment='fraud_detection_handbook',
                                      manifest=manifest, controls=controls)


def verify_checkpoint_tree(folder: Path) -> dict[str, Any]:
    """Envelope + referenced-binary integrity of every checkpoint (no identity needed)."""
    checked, errors, incomplete = 0, [], []
    base = Path(folder) / 'checkpoints'
    if not base.exists():
        return {'checked_envelopes': 0, 'errors': [], 'incomplete_temp_files': []}
    for path in sorted(base.rglob('*')):
        if '.incomplete-' in path.name:
            incomplete.append(str(path.relative_to(folder)))
            continue
        if path.suffix != '.json':
            continue
        try:
            payload = checked_json(path)
            checked += 1
            sha_field = 'differences_npz_sha256' if 'differences_npz_sha256' in payload else 'npz_sha256'
            if sha_field in payload:
                npz = path.with_suffix('.npz')
                if not npz.exists() or digest(npz.read_bytes()) != payload[sha_field]:
                    errors.append(f'binary mismatch: {npz.relative_to(folder)}')
        except Exception as error:  # noqa: BLE001 - report every failure
            errors.append(f'{path.relative_to(folder)}: {type(error).__name__}: {error}')
    return {'checked_envelopes': checked, 'errors': errors, 'incomplete_temp_files': incomplete}


def summary(results: dict[str, Any], checks: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    def brief(run):
        pri = run.get('primary_rq1', {})
        return {'family_or_configuration': run.get('family', run.get('configuration', run.get('model'))),
                'seed': run.get('seed'), 'roc_auc': run.get('metrics', {}).get('roc_auc'),
                'pr_auc': run.get('metrics', {}).get('pr_auc'),
                'selected_false_positive_count': run.get('exact_budget', {}).get('k'),
                'eligible_entity_count': pri.get('eligible_entity_count'),
                'repeated_entity_count': pri.get('repeated_fp_entity_count'),
                'excess_persistence_pp': pri.get('excess_repeat_fp_percentage_points')}
    return {'status': 'FROZEN_FDH_CALCULATION_COMPLETED_NOT_YET_PAPER_MATCH_VERIFIED',
            'rq2_track': 'LEGACY_OBSERVED_REPLAY',
            'scientific_scope': 'frozen 28 fitted runs RQ1/RQ2/RQ3; excludes post-confirmatory 20-seed extension and corrected RQ2 bootstrap',
            'kernel_mode': identity['kernel_mode'],
            'frozen_commit': original.COMMIT, 'frozen_tree': original.TREE,
            'data_sha256': original.DATA_SHA, 'prereg_sha256': original.PREREG_SHA,
            'runtime': checks['runtime'],
            'rq1_runs': [brief(x) for x in results['rq1_cross_family']['runs']],
            'rq2_pair_count': results['rq2']['pair_count'],
            'rq3_run_count': len(results['rq3']['runs']),
            'fitted_run_count': len(results['fitted_model_runs']),
            'comparison_needs_historical_reference': True,
            'privacy_note': 'Do not share the full PRIVATE_frozen_results.json without reviewing all fields.'}


@contextmanager
def exclusive(folder: Path):
    with (folder / '.runner.lock').open('a+') as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('Another resumable run is active in this output directory') from e
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


def stage21_source_hashes() -> dict[str, str]:
    return {path: file_sha(original.ROOT / path) for path in STAGE21_SOURCES}


def identity_for(manifest_path: Path, *, runtime: dict[str, Any], controls: Any, fixture: bool = False,
                 kernel_mode: str = 'frozen', parity_receipt_sha256: str | None = None,
                 loaded_frozen_modules: list[dict[str, str]] | None = None) -> dict[str, Any]:
    if kernel_mode not in KERNEL_MODES:
        raise ValueError(f'kernel_mode must be one of {KERNEL_MODES}')
    if kernel_mode == 'accelerated' and not fixture and not parity_receipt_sha256:
        raise RuntimeError('ACCELERATION_NOT_AUTHORIZED: real accelerated identity requires a parity receipt')
    return {'schema': SCHEMA, 'frozen_commit': original.COMMIT,
            'frozen_tree': original.TREE, 'original_driver_sha256': original.sha(
                original.FROZEN / 'src/fp_persistence/confirmation.py'),
            'pinned_manifest_sha256': original.sha(manifest_path),
            'data_sha256': original.DATA_SHA if not fixture else 'SYNTHETIC_TEST_ONLY',
            'prereg_sha256': original.PREREG_SHA if not fixture else 'SYNTHETIC_TEST_ONLY',
            'runtime': runtime,
            'controls': {'permutation_replicates': controls.permutation_replicates,
                         'permutation_seed': controls.permutation_seed,
                         'bootstrap_replicates': controls.bootstrap_replicates,
                         'bootstrap_seed': controls.bootstrap_seed,
                         'synthetic_fixture': controls.synthetic_fixture},
            'kernel_mode': kernel_mode,
            'stage21_source_sha256': stage21_source_hashes(),
            'parity_receipt_sha256': parity_receipt_sha256,
            'thread_environment': {name: os.environ.get(name) for name in THREAD_VARIABLES},
            'machine': platform.machine(),
            'loaded_frozen_modules': loaded_frozen_modules}


def status(folder: Path) -> dict[str, Any]:
    def count(path: str, pattern: str = '*.json'):
        d = folder / path
        return len(list(d.glob(pattern))) if d.exists() else 0
    return {'folder': str(folder), 'output_exists': folder.exists(),
            'completed_models_of_28': count('checkpoints/models'),
            'score_checkpoints': count('checkpoints/scores'),
            'completed_rq2_pairs_of_30': count('checkpoints/rq2_pairs'),
            'rq2_draw_matrices': count('checkpoints/rq2_draws'),
            'final_results_exists': (folder / 'PRIVATE_frozen_results.json').exists(),
            'full_frozen_result_verified_against_paper': False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', help='private local canonical FDH CSV')
    parser.add_argument('--prereg', help='private exact frozen v3 prereg doc')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true', help='new checkpoint run')
    mode.add_argument('--resume', action='store_true', help='resume existing checkpoint run')
    mode.add_argument('--status', action='store_true', help='read progress without loading private data')
    parser.add_argument('--private-output', required=True, type=Path)
    parser.add_argument('--acknowledge-private', action='store_true')
    parser.add_argument('--max-new-models', type=int, help='cleanly stop after this many new model completions')
    parser.add_argument('--max-new-pairs', type=int, help='cleanly stop after this many new RQ2 pair completions')
    parser.add_argument('--kernels', choices=KERNEL_MODES, default='frozen')
    parser.add_argument('--parity-receipt', type=Path, default=original.ROOT / 'reports' / 'KERNEL_PARITY_RECEIPT.json')
    parser.add_argument('--guard-rq1-replicates', type=int, default=3)
    parser.add_argument('--guard-rq2-replicates', type=int, default=1)
    parser.add_argument('--guard-rq2-all-pairs', action='store_true')
    parser.add_argument('--heartbeat-seconds', type=float, default=30.0)
    args = parser.parse_args(argv)
    folder = args.private_output.expanduser().resolve()
    if args.status:
        print(json.dumps(status(folder), indent=2)); return 0
    if not args.data or not args.prereg or not args.acknowledge_private:
        parser.error('--run/--resume need --data, --prereg, --acknowledge-private')
    if args.max_new_models is not None and args.max_new_models < 1:
        parser.error('--max-new-models must be >= 1')
    if args.max_new_pairs is not None and args.max_new_pairs < 1:
        parser.error('--max-new-pairs must be >= 1')
    if folder == original.ROOT or original.ROOT in folder.parents:
        parser.error('Private output may not be inside source package')
    if not folder.parent.is_dir():
        parser.error('Private output parent must already exist')
    receipt_sha = None
    if args.kernels == 'accelerated':
        # Checked BEFORE any data is touched: no receipt, no acceleration.
        from stage21_parity import verify_receipt
        receipt_sha = verify_receipt(args.parity_receipt)['receipt_sha256']
    checks = original.preflight(args)
    if checks['blockers']:
        print(json.dumps(checks, indent=2)); return 2
    os.umask(0o077)
    if args.run:
        if folder.exists():
            parser.error('New run cannot overwrite an existing directory (use --resume)')
        folder.mkdir(mode=0o700)
    elif not folder.is_dir():
        parser.error('Existing output directory required for --resume')
    from import_identity import import_frozen_package, verify_loaded_frozen_modules
    import_frozen_package(original.FROZEN, PINNED_MANIFEST)
    from fp_persistence.config import load_manifest
    from fp_persistence.confirmation import ExecutionControls, load_environment_data
    mp = original.FROZEN / 'configs/implementation_manifest.yaml'
    manifest = load_manifest(mp)
    if manifest['datasets']['fraud_detection_handbook']['generator']['generated_data_hash'] != original.DATA_SHA:
        raise RuntimeError('Dataset SHA mismatch inside frozen manifest')
    if manifest['access_provenance']['outcome_analysis_started'] is not True:
        raise RuntimeError('Frozen manifest outcome gate is closed')
    controls = ExecutionControls(manifest['null_reference']['permutation_replicates'],
                                 manifest['null_reference']['rng_seed'],
                                 manifest['bootstrap']['replicates'],
                                 manifest['bootstrap']['rng_seed'], False)
    loaded = verify_loaded_frozen_modules(original.FROZEN, PINNED_MANIFEST)
    identity = identity_for(mp, runtime=checks['runtime'], controls=controls, kernel_mode=args.kernels,
                            parity_receipt_sha256=receipt_sha, loaded_frozen_modules=loaded)
    with exclusive(folder):
        identity_path = folder / 'RUN_IDENTITY.json'
        if args.run:
            atomic_json(identity_path, identity)
        else:
            old = checked_json(identity_path)
            if old != identity:
                changed = sorted(k for k in set(old) | set(identity) if old.get(k) != identity.get(k))
                raise RuntimeError(f'RESUME BLOCKED: identity changed in {changed}')
        session = CheckpointSession(folder, identity, max_new_models=args.max_new_models,
                                    max_new_pairs=args.max_new_pairs, kernel_mode=args.kernels,
                                    guard_rq1_replicates=args.guard_rq1_replicates,
                                    guard_rq2_replicates=args.guard_rq2_replicates,
                                    guard_rq2_all_pairs=args.guard_rq2_all_pairs)
        session.install_sigterm_handler()
        session.event('SESSION_START', mode='run' if args.run else 'resume', kernel_mode=args.kernels,
                      **status(folder))
        if (folder / 'PRIVATE_frozen_results.json').exists():
            session.event('ALREADY_FINISHED'); return 0
        session.start_heartbeat(args.heartbeat_seconds)
        try:
            raw = load_environment_data('fraud_detection_handbook', [Path(args.data).expanduser()], manifest)
            results = run_with_checkpoints(raw, manifest, controls, session)
            verify_loaded_frozen_modules(original.FROZEN, PINNED_MANIFEST)
        except PauseAfterCheckpoint as e:
            session.event('CLEAN_CHECKPOINT_PAUSE', reason=str(e), **status(folder)); return 0
        except BaseException as e:
            session.event('RUN_INTERRUPTED_OR_FAILED', error_type=type(e).__name__, error=str(e), **status(folder))
            raise
        finally:
            session.stop_heartbeat()
        private = folder / 'PRIVATE_frozen_results.json'
        atomic_bytes(private, json_bytes(results, strict=True))
        safe = folder / 'shareable_frozen_FDH_aggregate_summary.json'
        atomic_bytes(safe, json_bytes(summary(results, checks, identity), strict=True))
        session.event('ALL_FROZEN_STAGES_COMPLETED', **status(folder))
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
