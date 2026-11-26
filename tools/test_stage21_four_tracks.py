"""Stage 21: four separately labelled RQ2 tracks with distinct provenance (SYNTHETIC run)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

import rq2_four_track_report as report

TOOLS = Path(__file__).resolve().parent


@pytest.fixture(scope='module')
def four_tracks(frozen_run, tmp_path_factory):
    out = tmp_path_factory.mktemp('tracks') / 'out'
    proc = subprocess.run([sys.executable, '-B', str(TOOLS / 'rq2_four_track_report.py'),
                           '--run-folder', str(frozen_run['folder']),
                           '--results', str(frozen_run['folder'] / 'SYNTHETIC_results.json'),
                           '--out', str(out)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    tracks = {label: json.loads((out / label / 'track.json').read_text()) for label in report.TRACK_STATUS}
    return out, tracks


@pytest.mark.time_limit(180)
def test_exactly_four_tracks_with_closed_statuses(four_tracks):
    out, tracks = four_tracks
    index = json.loads((out / 'FOUR_TRACK_INDEX.json').read_text())
    assert set(index['tracks']) == set(report.TRACK_STATUS)
    for label, record in tracks.items():
        assert record['track_label'] == label and record['status'] == report.TRACK_STATUS[label]
        assert (out / label / 'provenance.json').is_file()


def test_legacy_track_references_complete_draws(four_tracks):
    _, tracks = four_tracks
    rows = tracks['LEGACY_OBSERVED_REPLAY']['comparisons']
    assert len(rows) == 30
    assert all('complete_draws' in r for r in rows if r['legacy'].get('status') != 'NOT_ESTIMABLE')
    assert tracks['LEGACY_OBSERVED_REPLAY']['is_corrected_excess'] is False


def test_fixed_reference_track_per_draw_check(four_tracks):
    _, tracks = four_tracks
    track = tracks['CORRECTED_FIXED_REFERENCE_EXCESS']
    check = track['per_draw_translation_check']
    assert track['propagates_reference_uncertainty'] is False
    assert 'POST-OUTCOME' in track['post_outcome_label']
    assert check['all_margin_classifications_agree'] is True
    assert check['max_ulp_distance'] <= 8, check['max_ulp_distance']
    assert track['vendored_validation']['status'] == 'PASS'
    assert track['historical_comparison'] == 'NOT_APPLICABLE_SYNTHETIC'


def test_tracks_3_and_4_are_not_computed(four_tracks):
    _, tracks = four_tracks
    assert tracks['ANALYTIC_FIXED_REFERENCE_SENSITIVITY']['computed'] is False
    t4 = tracks['REESTIMATED_REFERENCE_SENSITIVITY']
    assert t4['computed_this_run'] is False and t4['historical_arrays_available'] is False
    assert t4['comparison_with_this_run'] == 'NOT_APPLICABLE_SYNTHETIC'
    counts = t4['historical_aggregate']['counts']
    assert t4['historical_aggregate']['rows'] == 30
    assert {k: (v['historical_corrected'], v['reestimated_reference']) for k, v in counts.items()} == \
        {'0_50': (2, 2), '0_75': (8, 7), '0_82': (8, 8), '1_00': (12, 13)}


def test_report_never_imports_reestimation_engine():
    tree = ast.parse((TOOLS / 'rq2_four_track_report.py').read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names} | {node.module for node in ast.walk(tree)
                                            if isinstance(node, ast.ImportFrom) and node.module}
    assert not any('sensitivity_engine' in name for name in imported)


@pytest.mark.parametrize('record,match', [
    ({'track_label': 'SOMETHING_ELSE', 'status': 'COMPUTED_THIS_RUN'}, 'Unknown'),
    ({'track_label': 'REESTIMATED_REFERENCE_SENSITIVITY', 'status': 'COMPUTED_THIS_RUN'}, 'non-permitted'),
    ({'track_label': 'ANALYTIC_FIXED_REFERENCE_SENSITIVITY',
      'status': 'NOT_COMPUTED_NO_SAVED_HISTORICAL_ARTIFACT', 'note': 'ARRAYS_VERIFIED'}, 'VERIFIED'),
])
def test_track_validation_rejects_bad_records(record, match):
    with pytest.raises(ValueError, match=match):
        report.validate_track_record(record)


def test_vendored_sha_mismatch_refused(monkeypatch):
    monkeypatch.setattr(report, 'VENDOR_SHA256', '0' * 64)
    with pytest.raises(RuntimeError, match='SHA mismatch'):
        report.load_vendored_correction()
    assert report.VENDOR_MODULE not in sys.modules


def test_existing_output_directory_refused(frozen_run, tmp_path):
    (tmp_path / 'exists').mkdir()
    with pytest.raises(SystemExit):
        report.build_four_tracks(frozen_run['folder'], frozen_run['folder'] / 'SYNTHETIC_results.json',
                                 tmp_path / 'exists')
