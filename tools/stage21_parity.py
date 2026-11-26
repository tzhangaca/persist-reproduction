"""Stage 21 full-replicate (2,000) frozen-vs-accelerated parity on SYNTHETIC fixtures.

Synthetic only: no FDH rows, prereg, or historical arrays are read.
Every comparison is BITWISE (``float.hex``), never a tolerance:

RQ1 (via the UNMODIFIED frozen ``_persistence_for_population``):
  all 2,000 reference replicates, expectation, 95% interval, full RNG state
  sequence (one digest per ``rng.permutation`` call), and the returned result.
RQ2 (frozen ``paired_entity_bootstrap_difference`` vs accelerated kernel):
  all 2,000 differences, ID draws (element value AND type), position matrix,
  estimate, 90% interval, full RNG state sequence, and the independent
  ``rng_replay`` stream (correction 1).

``python tools/stage21_parity.py --write-receipt`` writes
``reports/KERNEL_PARITY_RECEIPT.json``. The runner's accelerated mode refuses to
start unless that receipt matches the current kernel/frozen/runtime SHAs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
FROZEN = ROOT / 'frozen_repo'
PINNED_MANIFEST = ROOT / 'manifests' / 'pinned_frozen_git_manifest.json'
RECEIPT = ROOT / 'reports' / 'KERNEL_PARITY_RECEIPT.json'
RECEIPT_SCHEMA = 'stage21-kernel-parity-receipt-v1'
FULL_REPLICATES = 2000
FROZEN_PERMUTATION_SEED = 2026091601
FROZEN_BOOTSTRAP_SEED = 2026091602
KERNEL_FILES = ('tools/accelerated_kernels.py', 'tools/rng_replay.py', 'tools/stage21_hooks.py',
                'tools/stage21_parity.py')

for p in (str(TOOLS),):
    if p not in sys.path:
        sys.path.insert(0, p)

from import_identity import import_frozen_package  # noqa: E402

FROZEN_MODULE_RECORDS = import_frozen_package(FROZEN, PINNED_MANIFEST)

import fp_persistence.confirmation as confirm  # noqa: E402
from fp_persistence.bootstrap import paired_entity_bootstrap_difference  # noqa: E402
from fp_persistence.confirmation import EnvironmentFields, ExecutionControls  # noqa: E402
from fp_persistence.persistence import compute_persistence_summary, compute_repeat_fp_by_entity  # noqa: E402

from accelerated_kernels import fast_frozen_rq2_bootstrap_indexed  # noqa: E402
from rng_replay import (draws_from_positions, entities_digest, integer_form_observation,  # noqa: E402
                        matrix_digest, recording_factory, replay_rq2_draw_stream)
from stage21_hooks import accelerated_rq1  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frame_digest(frame: pd.DataFrame) -> str:
    blob = frame.to_csv(index=True).encode('utf-8') + str(list(map(str, frame.dtypes))).encode()
    return hashlib.sha256(blob).hexdigest()


def hexes(values: Any) -> list[str]:
    return [float(x).hex() for x in values]


@contextmanager
def recording_rng(log: list[str]):
    """Temporarily route numpy.random.default_rng through a recording proxy."""
    real = np.random.default_rng
    np.random.default_rng = recording_factory(log)
    try:
        yield
    finally:
        np.random.default_rng = real


# ---------------------------------------------------------------- fixtures
FIELDS = EnvironmentFields(entity='CUSTOMER_ID', timestamp='TX_DATETIME', label='TX_FRAUD',
                           amount='TX_AMOUNT', event_id='TRANSACTION_ID', coarse_context=None)


def rq1_fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[int, ...]]]:
    """~300 legitimate events; singleton / all-0 / all-1 strata; a NaN entity.

    Exposures cover the frozen 2-4, 5-19 and 20+ populations.
    """
    rng = np.random.default_rng(424242)  # fixture construction only
    exposures = [1, 1, 1] + [2, 3, 4, 2, 3, 4, 2, 3, 4, 3] + list(range(5, 25)) + [20, 22, 24, 26]
    entity, event = [], []
    eid = 1000
    for i, count in enumerate(exposures):
        for _ in range(count):
            entity.append(float(i))
            event.append(eid)
            eid += 1
    for _ in range(7):  # NaN entity (frozen groupby uses dropna=False)
        entity.append(float('nan'))
        event.append(eid)
        eid += 1
    n = len(event)
    order = rng.permutation(n)
    audit = pd.DataFrame({'CUSTOMER_ID': np.asarray(entity)[order], 'TRANSACTION_ID': np.asarray(event)[order]},
                         index=pd.RangeIndex(5000, 5000 + n))
    # Strata: one singleton, one all-selected, one never-selected, rest mixed.
    stratum = np.array([f'L1:day::{i % 9}' for i in range(n)], dtype=object)
    stratum[0] = 'L3:day::singleton'
    stratum[1:9] = 'L2:day,block::all_selected'
    stratum[9:20] = 'L2:day,block::never_selected'
    context = pd.DataFrame({'final_stratum_id': stratum}, index=audit.index)
    ids = audit['TRANSACTION_ID'].to_numpy()
    base = set(ids[1:9].tolist())
    mixed = [i for i in range(20, n) if rng.random() < 0.22]
    selected_a = tuple(sorted(base | {int(ids[i]) for i in mixed}))
    selected_b = tuple(sorted({int(ids[i]) for i in range(0, n, 4)}))
    return audit, context, {'selection_a': selected_a, 'selection_b': selected_b}


def rq1_large_fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[int, ...]]]:
    """~3,000 legitimate events, 300 entities, ~60 strata (wider statistic range).

    Added at the author's request: the small fixture yields only 3-10 distinct
    reference values per population; this one exercises many more numerator
    values. Includes singleton, all-selected and never-selected strata.
    """
    rng = np.random.default_rng(515151)  # fixture construction only
    exposures = np.concatenate([rng.integers(2, 5, 60), rng.integers(5, 20, 200), rng.integers(20, 30, 40)])
    entity = np.repeat(np.arange(len(exposures), dtype=np.int64), exposures)
    n = len(entity)
    event = np.arange(100000, 100000 + n, dtype=np.int64)
    order = rng.permutation(n)
    audit = pd.DataFrame({'CUSTOMER_ID': entity[order], 'TRANSACTION_ID': event[order]},
                         index=pd.RangeIndex(20000, 20000 + n))
    stratum = np.array([f'L1:day::{int(x)}' for x in rng.integers(0, 57, n)], dtype=object)
    stratum[0] = 'L3:day::singleton'
    stratum[1:40] = 'L2:day,block::all_selected'
    stratum[40:90] = 'L2:day,block::never_selected'
    context = pd.DataFrame({'final_stratum_id': stratum}, index=audit.index)
    ids = audit['TRANSACTION_ID'].to_numpy()
    picks = (rng.random(n) < 0.12)
    picks[1:40] = True
    picks[40:90] = False
    return audit, context, {'selection_a': tuple(sorted(int(x) for x in ids[picks]))}


FIXTURES = {'small': rq1_fixture, 'large': rq1_large_fixture}

RQ1_CASES = (
    # (name, fixture, selection, exposure_min, exposure_max, seed)
    ('primary_5_19_frozen_seed', 'small', 'selection_a', 5, 19, FROZEN_PERMUTATION_SEED),
    ('sens_2_4_frozen_seed', 'small', 'selection_a', 2, 4, FROZEN_PERMUTATION_SEED),
    ('sens_20_plus_frozen_seed', 'small', 'selection_a', 20, None, FROZEN_PERMUTATION_SEED),
    ('primary_5_19_alt_selection_alt_seed', 'small', 'selection_b', 5, 19, 7),
    ('large_primary_5_19_frozen_seed', 'large', 'selection_a', 5, 19, FROZEN_PERMUTATION_SEED),
    ('large_sens_20_plus_frozen_seed', 'large', 'selection_a', 20, None, FROZEN_PERMUTATION_SEED),
)


def _run_population(audit, context, selected, low, high, seed, *, accelerated: bool):
    controls = ExecutionControls(FULL_REPLICATES, seed, 2, FROZEN_BOOTSTRAP_SEED, synthetic_fixture=True)
    captured: dict[str, Any] = {}
    original_simulate = confirm.simulate_context_reference

    def capture(*args, **kwargs):
        reference = original_simulate(*args, **kwargs)
        captured['reference'] = reference
        return reference

    log: list[str] = []
    with recording_rng(log):
        if accelerated:
            with accelerated_rq1(confirm, guard_replicates=0,
                                 on_reference=lambda _p, ref: captured.__setitem__('reference', ref)):
                result, entities = confirm._persistence_for_population(
                    audit, fields=FIELDS, selected_ids=selected, context=context,
                    entity_column='CUSTOMER_ID', exposure_min=low, exposure_max=high, controls=controls)
        else:
            confirm.simulate_context_reference = capture
            try:
                result, entities = confirm._persistence_for_population(
                    audit, fields=FIELDS, selected_ids=selected, context=context,
                    entity_column='CUSTOMER_ID', exposure_min=low, exposure_max=high, controls=controls)
            finally:
                confirm.simulate_context_reference = original_simulate
    return result, entities, captured.get('reference'), log


def rq1_parity_case(name: str, fixture: str, selection: str, low: int, high: int | None,
                    seed: int) -> dict[str, Any]:
    audit, context, selections = FIXTURES[fixture]()
    selected = selections[selection]
    t0 = time.perf_counter()
    f_result, f_entities, f_ref, f_log = _run_population(audit, context, selected, low, high, seed, accelerated=False)
    t1 = time.perf_counter()
    a_result, a_entities, a_ref, a_log = _run_population(audit, context, selected, low, high, seed, accelerated=True)
    t2 = time.perf_counter()
    if f_ref is None or a_ref is None:
        raise AssertionError(f'{name}: population was NOT_ESTIMABLE; fixture must exercise the reference')
    checks = {
        'replicate_count_is_2000': len(f_ref.replicates) == FULL_REPLICATES == len(a_ref.replicates),
        'all_2000_replicates_bitwise': hexes(f_ref.replicates) == hexes(a_ref.replicates),
        'expectation_bitwise': hexes([f_ref.expectation]) == hexes([a_ref.expectation]),
        'interval_95_bitwise': hexes(f_ref.interval_95) == hexes(a_ref.interval_95),
        'rng_state_sequence_equal': f_log == a_log and len(f_log) > 0,
        'returned_result_equal': json.dumps(f_result, sort_keys=True, default=str)
                                 == json.dumps(a_result, sort_keys=True, default=str),
        'entity_frame_equal': f_entities.equals(a_entities),
    }
    return {'case': name, 'fixture': fixture, 'fixture_events': len(audit), 'selection': selection,
            'exposure_min': low, 'exposure_max': high, 'seed': seed,
            'replicates': FULL_REPLICATES, 'rng_calls_recorded': len(f_log),
            'final_rng_state_digest': f_log[-1] if f_log else None,
            'replicates_sha256': hashlib.sha256(''.join(hexes(f_ref.replicates)).encode()).hexdigest(),
            'eligible_entity_count': f_result['eligible_entity_count'],
            'repeated_fp_entity_count': f_result['repeated_fp_entity_count'],
            'distinct_replicate_values': len(set(f_ref.replicates)),
            'frozen_seconds': round(t1 - t0, 3), 'accelerated_seconds': round(t2 - t1, 3),
            'checks': checks, 'pass': all(checks.values())}


def rq2_entity_frame(entity_ids: list[Any], eligible: list[bool], repeat: list[bool]) -> pd.DataFrame:
    return pd.DataFrame({'CUSTOMER_ID': pd.Series(entity_ids, dtype=object if any(isinstance(x, str) for x in entity_ids) else 'int64'),
                         'legitimate_exposure': [5] * len(entity_ids),
                         'false_positive_count': [2 if r else 0 for r in repeat],
                         'eligible': pd.Series(eligible, dtype=bool),
                         'repeat_fp': pd.Series(repeat, dtype=bool)})


def rq2_fixtures() -> dict[str, tuple[pd.DataFrame, pd.DataFrame, int]]:
    audit, context, selections = rq1_fixture()
    clean = audit.loc[audit['CUSTOMER_ID'].notna()].copy()
    clean['CUSTOMER_ID'] = clean['CUSTOMER_ID'].astype('int64')

    def entities_for(selected):
        tx = clean[['CUSTOMER_ID', 'TRANSACTION_ID']].copy()
        tx['legitimate'] = True
        tx['false_positive'] = tx['TRANSACTION_ID'].isin(set(selected)).astype('int8')
        return compute_repeat_fp_by_entity(tx, entity_column='CUSTOMER_ID', legitimate_column='legitimate',
                                           false_positive_column='false_positive', exposure_min=5,
                                           exposure_max=19, minimum_false_positives=2)

    left_int = entities_for(selections['selection_a'])
    right_int = entities_for(selections['selection_b'])
    rng = np.random.default_rng(99)  # fixture construction only
    mixed_ids: list[Any] = [i * 3 for i in range(18)] + [f'C{i:03d}' for i in range(17)]
    left_mixed = rq2_entity_frame(mixed_ids, (rng.random(35) < 0.8).tolist(), (rng.random(35) < 0.4).tolist())
    right_mixed = rq2_entity_frame(mixed_ids, (rng.random(35) < 0.8).tolist(), (rng.random(35) < 0.3).tolist())
    right_mixed = right_mixed.iloc[rng.permutation(35)].reset_index(drop=True)  # row order differs
    sparse_ids = list(range(12))
    left_sparse = rq2_entity_frame(sparse_ids, [i in (0, 5) for i in sparse_ids], [i in (0, 3) for i in sparse_ids])
    right_sparse = rq2_entity_frame(sparse_ids, [i in (5, 7) for i in sparse_ids], [i == 7 for i in sparse_ids])
    single_left = rq2_entity_frame([42], [True], [True])
    single_right = rq2_entity_frame([42], [True], [False])
    return {
        'int_ids_from_frozen_entity_summary_frozen_seed': (left_int, right_int, FROZEN_BOOTSTRAP_SEED),
        'mixed_int_str_ids_reordered_rows_alt_seed': (left_mixed, right_mixed, 11),
        'sparse_eligibility_nan_draws_frozen_seed': (left_sparse, right_sparse, FROZEN_BOOTSTRAP_SEED),
        'single_entity_frozen_seed': (single_left, single_right, FROZEN_BOOTSTRAP_SEED),
    }


def frozen_rq2_statistic(entity_frame: pd.DataFrame) -> float:
    # Identical expression to frozen confirmation.py lines 623-624.
    return compute_persistence_summary(entity_frame).proportion * 100


def rq2_parity_case(name: str, left: pd.DataFrame, right: pd.DataFrame, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    f_log: list[str] = []
    with recording_rng(f_log):
        frozen = paired_entity_bootstrap_difference(left, right, entity_column='CUSTOMER_ID',
                                                    statistic=frozen_rq2_statistic,
                                                    replicates=FULL_REPLICATES, rng_seed=seed, ci_level=0.90)
    t1 = time.perf_counter()
    a_log: list[str] = []
    with recording_rng(a_log):
        fast = fast_frozen_rq2_bootstrap_indexed(left, right, entity_column='CUSTOMER_ID',
                                                 replicates=FULL_REPLICATES, rng_seed=seed, ci_level=0.90)
    t2 = time.perf_counter()
    replay = replay_rq2_draw_stream(left['CUSTOMER_ID'], replicates=FULL_REPLICATES, rng_seed=seed)
    t3 = time.perf_counter()
    rebuilt_fast = draws_from_positions(fast.entities, fast.positions)
    rebuilt_replay = draws_from_positions(replay.entities, replay.positions)

    def same_draws(a, b) -> bool:
        return len(a) == len(b) and all(
            x == y and all(type(u) is type(v) for u, v in zip(x, y)) for x, y in zip(a, b))

    checks = {
        'replicate_count_is_2000': len(frozen.differences) == FULL_REPLICATES == len(fast.differences),
        'all_2000_differences_bitwise': hexes(frozen.differences) == hexes(fast.differences),
        'estimate_bitwise': hexes([frozen.estimate]) == hexes([fast.estimate]),
        'interval_90_bitwise': hexes(frozen.interval) == hexes(fast.interval),
        'kernel_positions_rebuild_frozen_id_draws_value_and_type': same_draws(rebuilt_fast, frozen.draws),
        'kernel_rng_state_sequence_equals_frozen': f_log == a_log and len(f_log) == FULL_REPLICATES,
        'replay_id_draws_equal_frozen_result_draws': same_draws(rebuilt_replay, frozen.draws),
        'replay_state_sequence_equals_frozen': list(replay.state_digests) == f_log,
        'replay_final_state_equals_frozen_final_state': replay.final_state_digest == f_log[-1],
        'replay_positions_equal_kernel_positions': np.array_equal(replay.positions, fast.positions)
                                                   and replay.positions.dtype == fast.positions.dtype,
        'entity_universe_equal': entities_digest(replay.entities) == entities_digest(fast.entities),
    }
    nan_count = int(np.isnan(np.asarray(frozen.differences, dtype=float)).sum())
    return {'case': name, 'seed': seed, 'replicates': FULL_REPLICATES, 'n_entities': len(fast.entities),
            'positions_dtype': str(fast.positions.dtype), 'positions_sha256': matrix_digest(fast.positions),
            'entities_sha256': entities_digest(fast.entities),
            'differences_sha256': hashlib.sha256(''.join(hexes(frozen.differences)).encode()).hexdigest(),
            'nan_differences': nan_count, 'estimate': frozen.estimate, 'interval_90': list(frozen.interval),
            'final_rng_state_digest': f_log[-1],
            'frozen_seconds': round(t1 - t0, 3), 'accelerated_seconds': round(t2 - t1, 3),
            'replay_seconds': round(t3 - t2, 3), 'checks': checks, 'pass': all(checks.values())}


def shared_draw_contract() -> dict[str, Any]:
    """30 pairs with the same universe and seed must yield one identical matrix."""
    left, right, seed = rq2_fixtures()['int_ids_from_frozen_entity_summary_frozen_seed']
    digests = {fast_digest for fast_digest in (
        matrix_digest(fast_frozen_rq2_bootstrap_indexed(left, right, entity_column='CUSTOMER_ID',
                                                        replicates=200, rng_seed=seed).positions)
        for _ in range(30))}
    altered = left.iloc[1:].copy()
    altered_right = right.loc[right['CUSTOMER_ID'].isin(altered['CUSTOMER_ID'])]
    altered_digest = entities_digest(fast_frozen_rq2_bootstrap_indexed(
        altered, altered_right, entity_column='CUSTOMER_ID', replicates=200, rng_seed=seed).entities)
    base_digest = entities_digest(fast_frozen_rq2_bootstrap_indexed(
        left, right, entity_column='CUSTOMER_ID', replicates=200, rng_seed=seed).entities)
    checks = {'thirty_runs_one_matrix': len(digests) == 1,
              'altered_universe_detected': altered_digest != base_digest}
    return {'case': 'shared_draw_contract_30_pairs_200_draws', 'checks': checks, 'pass': all(checks.values())}


# ---------------------------------------------------------------- receipt
def runtime_versions() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version
    out: dict[str, Any] = {'python': platform.python_version(), 'machine': platform.machine(),
                           'platform': platform.platform()}
    for pkg in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'PyYAML', 'pytest'):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def binding_identity() -> dict[str, Any]:
    """What a receipt is bound to: kernel sources, frozen sources, runtime."""
    return {'kernel_sha256': {path: sha256_file(ROOT / path) for path in KERNEL_FILES},
            'pinned_manifest_sha256': sha256_file(PINNED_MANIFEST),
            'loaded_frozen_modules': FROZEN_MODULE_RECORDS,
            'runtime': {k: v for k, v in runtime_versions().items() if k != 'platform'}}


def fixture_digests() -> dict[str, str]:
    out = {}
    for name, builder in FIXTURES.items():
        audit, context, selections = builder()
        out[f'rq1_{name}_audit'] = frame_digest(audit)
        out[f'rq1_{name}_context'] = frame_digest(context)
        out[f'rq1_{name}_selections'] = hashlib.sha256(json.dumps(selections).encode()).hexdigest()
    for name, (left, right, seed) in rq2_fixtures().items():
        out[f'rq2_{name}'] = hashlib.sha256((frame_digest(left) + frame_digest(right) + str(seed)).encode()).hexdigest()
    return out


def _emit_line(stream: Any, record: dict[str, Any]) -> None:
    """Append one completed diagnostic record and flush it to disk immediately."""
    if stream is None:
        return
    stream.write(json.dumps(record, sort_keys=True, default=str) + '\n')
    stream.flush()
    import os
    os.fsync(stream.fileno())


def run_all(stream: Any = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    _emit_line(stream, {'event': 'PARITY_START', 'replicates': FULL_REPLICATES,
                        'scope': 'SYNTHETIC FIXTURES ONLY; NOT FDH', 'runtime': runtime_versions()})
    rq1 = []
    for case in RQ1_CASES:
        _emit_line(stream, {'event': 'CASE_START', 'kind': 'RQ1', 'case': case[0]})
        rq1.append(rq1_parity_case(*case))
        _emit_line(stream, {'event': 'CASE_DONE', 'kind': 'RQ1', **rq1[-1]})
    rq2 = []
    for name, (left, right, seed) in rq2_fixtures().items():
        _emit_line(stream, {'event': 'CASE_START', 'kind': 'RQ2', 'case': name})
        rq2.append(rq2_parity_case(name, left, right, seed))
        _emit_line(stream, {'event': 'CASE_DONE', 'kind': 'RQ2', **rq2[-1]})
    contract = shared_draw_contract()
    _emit_line(stream, {'event': 'CASE_DONE', 'kind': 'CONTRACT', **contract})
    observation = integer_form_observation(40, replicates=FULL_REPLICATES, rng_seed=FROZEN_BOOTSTRAP_SEED)
    items = rq1 + rq2 + [contract]
    _emit_line(stream, {'event': 'PARITY_END', 'all_pass': all(item['pass'] for item in items),
                        'elapsed_seconds': round(time.perf_counter() - t0, 3)})
    return {'rq1_cases': rq1, 'rq2_cases': rq2, 'shared_draw_contract': contract,
            'recorded_observation_not_relied_upon': observation,
            'fixture_sha256': fixture_digests(),
            'all_pass': all(item['pass'] for item in items),
            'elapsed_seconds': round(time.perf_counter() - t0, 3)}


def write_receipt(path: Path = RECEIPT, stream: Any = None) -> dict[str, Any]:
    results = run_all(stream)
    receipt = {'schema': RECEIPT_SCHEMA,
               'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'scope': 'SYNTHETIC FIXTURES ONLY; NOT FDH; NOT HISTORICAL ARRAYS',
               'comparison_rule': 'bitwise float.hex equality; no tolerance',
               'replicates': FULL_REPLICATES, 'binding': binding_identity(),
               'status': 'PASS' if results['all_pass'] else 'FAIL', 'results': results}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
    return receipt


class AccelerationNotAuthorized(RuntimeError):
    """ACCELERATION_NOT_AUTHORIZED"""


def verify_receipt(path: Path = RECEIPT) -> dict[str, Any]:
    """Fail closed unless a PASS receipt is bound to the CURRENT sources/runtime."""
    if not Path(path).is_file():
        raise AccelerationNotAuthorized(f'ACCELERATION_NOT_AUTHORIZED: missing parity receipt {path}')
    receipt = json.loads(Path(path).read_text(encoding='utf-8'))
    if receipt.get('schema') != RECEIPT_SCHEMA or receipt.get('status') != 'PASS' \
            or receipt.get('replicates') != FULL_REPLICATES or not receipt.get('results', {}).get('all_pass'):
        raise AccelerationNotAuthorized('ACCELERATION_NOT_AUTHORIZED: receipt is not a full-2000 PASS')
    current = binding_identity()
    if receipt.get('binding') != current:
        diff = [k for k in current if receipt.get('binding', {}).get(k) != current[k]]
        raise AccelerationNotAuthorized(f'ACCELERATION_NOT_AUTHORIZED: receipt binding mismatch in {diff}')
    return {'receipt_sha256': sha256_file(Path(path)), 'binding': current}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-receipt', action='store_true')
    parser.add_argument('--receipt', type=Path, default=RECEIPT)
    parser.add_argument('--jsonl', type=Path, help='append each completed case here, flushed immediately')
    args = parser.parse_args(argv)
    stream = args.jsonl.open('a', encoding='utf-8') if args.jsonl else None
    try:
        if args.write_receipt:
            receipt = write_receipt(args.receipt, stream)
            print(json.dumps({'status': receipt['status'], 'receipt': str(args.receipt),
                              'elapsed_seconds': receipt['results']['elapsed_seconds']}, indent=2))
            return 0 if receipt['status'] == 'PASS' else 1
        results = run_all(stream)
        print(json.dumps(results, indent=2, default=str))
        return 0 if results['all_pass'] else 1
    finally:
        if stream is not None:
            stream.close()


if __name__ == '__main__':
    raise SystemExit(main())
