"""Stage 21: full 2,000-replicate frozen-vs-accelerated parity (SYNTHETIC only)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import stage21_parity as parity

# PUBLIC-CANDIDATE EDIT: the Stage 17 prototypes are bundled under provenance/stage17/ (byte-identical,
# SHA-256 pinned in accelerated_kernels.py). FP_STAGE17_NULL_PROTOTYPE may point elsewhere.
import os
STAGE17_NULL = Path(os.environ.get('FP_STAGE17_NULL_PROTOTYPE',
                                   Path(__file__).resolve().parents[1] / 'provenance' / 'stage17' / 'fast_null_prototype.py'))


@pytest.mark.time_limit(120)
@pytest.mark.parametrize('case', parity.RQ1_CASES, ids=[c[0] for c in parity.RQ1_CASES])
def test_rq1_full_2000_bitwise_parity(case):
    record = parity.rq1_parity_case(*case)
    assert record['replicates'] == 2000
    failed = [name for name, ok in record['checks'].items() if not ok]
    assert not failed, failed


@pytest.mark.time_limit(120)
@pytest.mark.parametrize('name', list(parity.rq2_fixtures()))
def test_rq2_full_2000_bitwise_parity_and_rng_replay(name):
    left, right, seed = parity.rq2_fixtures()[name]
    record = parity.rq2_parity_case(name, left, right, seed)
    assert record['replicates'] == 2000
    failed = [check for check, ok in record['checks'].items() if not ok]
    assert not failed, failed


def test_shared_draw_contract_and_altered_universe_detected():
    record = parity.shared_draw_contract()
    assert record['pass'], record['checks']


def test_large_rq1_fixture_has_richer_statistic_range():
    record = parity.rq1_parity_case(*parity.RQ1_CASES[4])
    assert record['fixture_events'] >= 2500
    assert record['distinct_replicate_values'] > 10, record['distinct_replicate_values']


def _function_source(path: Path, name: str) -> str:
    text = path.read_text(encoding='utf-8')
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f'{name} not found in {path}')


def test_rq1_kernel_is_verbatim_stage17_copy():
    # Public package: the bundled prototype must exist; a missing file is a packaging failure, not a skip.
    assert STAGE17_NULL.is_file(), f'Stage 17 provenance file missing: {STAGE17_NULL}'
    import accelerated_kernels
    assert parity.sha256_file(STAGE17_NULL) == accelerated_kernels.STAGE17_NULL_SOURCE_SHA256
    ours = _function_source(Path(accelerated_kernels.__file__), 'fast_frozen_null_reference')
    theirs = _function_source(STAGE17_NULL, 'fast_frozen_null_reference')
    assert ours == theirs


def test_rq2_kernel_uses_identical_array_form_choice():
    import accelerated_kernels
    source = _function_source(Path(accelerated_kernels.__file__), 'fast_frozen_rq2_bootstrap_indexed')
    assert 'rng.choice(entities, len(entities), replace=True)' in source
    assert 'rng.choice(len(' not in source and 'rng.choice(n,' not in source


def test_stage17_rq2_prototype_provenance_hash():
    import accelerated_kernels
    rq2 = STAGE17_NULL.parent / 'fast_rq2_prototype.py'
    assert rq2.is_file(), f'Stage 17 provenance file missing: {rq2}'
    assert parity.sha256_file(rq2) == accelerated_kernels.STAGE17_RQ2_SOURCE_SHA256
