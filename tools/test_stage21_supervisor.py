"""Stage 21: supervisor enforces real timeouts; resume is exact (SYNTHETIC).

For every forced termination the test verifies:
  1. checkpoint SHA integrity, both reported by the supervisor and re-checked;
  2. every checkpoint file that existed at the kill is byte-for-byte unchanged
     after resume (SHA-256 before == after);
  3. correct task resumption:
       - COMPLETED models are replayed (MODEL_REPLAY) and never refitted;
       - an UNFINISHED model killed during FIT has no saved scores and MUST be refitted;
       - a model killed during EVALUATE already has saved scores, which MUST be
         reused (SCORES_REPLAY) without refitting;
  4. final numerical consistency: the resumed output is BITWISE identical to an
     uninterrupted frozen recomputation over the same saved score vectors.
     (Fresh-fit RandomForest scores are not assumed reproducible; that question
     is examined separately in test_stage21_rf_diagnostic.py.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

import resumable_fdh_runner as runner
from conftest import deep_differences, recompute_from_saved_scores

TOOLS = Path(__file__).resolve().parent
PY = sys.executable
CHILD = [PY, '-B', str(TOOLS / 'stage21_synthetic_child.py')]
SUPERVISOR = [PY, '-B', str(TOOLS / 'supervised_run.py')]
SLEEP_MODEL = 'RandomForest__101'


def _child(out: Path, mode: str, *extra: str) -> list[str]:
    return [*CHILD, '--output', str(out), '--mode', mode, *extra]


def _supervise(out: Path, receipt: Path, child: list[str], *, task: float, heartbeat: float,
               total: float, grace: float = 2.0) -> dict:
    command = [*SUPERVISOR, '--private-output', str(out), '--receipt', str(receipt),
               '--task-timeout-seconds', str(task), '--heartbeat-timeout-seconds', str(heartbeat),
               '--total-timeout-seconds', str(total), '--grace-seconds', str(grace), '--', *child]
    subprocess.run(command, check=False, timeout=total + 60, capture_output=True)
    return json.loads(receipt.read_text())


def _checkpoint_shas(folder: Path) -> dict[str, str]:
    base = folder / 'checkpoints'
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(base.rglob('*')) if p.is_file() and '.incomplete-' not in p.name}


def _resume_session_events(folder: Path) -> list[dict]:
    events = [json.loads(x) for x in (folder / 'run_events.jsonl').read_text().splitlines() if x.strip()]
    starts = [i for i, e in enumerate(events) if e['event'] == 'SESSION_START' and e.get('mode') == 'resume']
    assert starts, 'no resume session recorded'
    return events[starts[-1]:]


def _verify_kill_then_exact_resume(out: Path, receipt: dict, tmp_path: Path) -> dict:
    # (1) integrity at the kill, as reported and as re-checked
    assert receipt['passed'] is False
    assert receipt['checkpoint_integrity_after']['errors'] == []
    assert runner.verify_checkpoint_tree(out)['errors'] == []
    before = _checkpoint_shas(out)
    models_done = {p.stem for p in (out / 'checkpoints/models').glob('*.json')}
    scores_done = {p.stem for p in (out / 'checkpoints/scores').glob('*.json')}
    task = receipt['terminated_task']
    killed_kind, killed_key = (None, None) if task is None else task['task_id'].split(':', 1)
    if killed_kind == 'fit':
        assert killed_key not in scores_done and killed_key not in models_done, 'unfinished fit left state'
    elif killed_kind == 'evaluate':
        assert killed_key in scores_done and killed_key not in models_done, 'scores must precede evaluate'

    subprocess.run(_child(out, 'resume'), check=True, timeout=180, capture_output=True)

    # (2) pre-existing checkpoints unchanged
    after = _checkpoint_shas(out)
    changed = [path for path, sha in before.items() if after.get(path) != sha]
    assert changed == [], changed
    # (3) correct task resumption
    events = _resume_session_events(out)
    replayed = {e['model'] for e in events if e['event'] == 'MODEL_REPLAY'}
    refitted = {e['model'] for e in events if e['event'] == 'MODEL_FIT_START'}
    score_reused = {e['model'] for e in events if e['event'] == 'SCORES_REPLAY'}
    assert replayed == models_done, 'every completed model must be replayed'
    assert not (refitted & models_done), 'a completed model was refitted'
    assert not (refitted & scores_done), 'a model with saved scores was refitted'
    if killed_kind == 'fit':
        assert killed_key in refitted, 'unfinished model was not refitted'
    elif killed_kind == 'evaluate':
        assert killed_key in score_reused and killed_key not in refitted, 'saved scores were not reused'
    status = runner.status(out)
    assert status['completed_models_of_28'] == 28 and status['completed_rq2_pairs_of_30'] == 30
    assert runner.verify_checkpoint_tree(out)['errors'] == []
    # (4) final numerical consistency, conditional on the same saved scores
    resumed = json.loads((out / 'SYNTHETIC_results.json').read_text())
    recomputed = recompute_from_saved_scores(out, tmp_path / 'recompute')
    assert deep_differences(resumed, recomputed['results']) == []
    return {'killed': task, 'replayed': sorted(replayed), 'refitted': sorted(refitted),
            'scores_reused': sorted(score_reused)}


@pytest.mark.time_limit(300)
def test_fit_timeout_unfinished_model_is_refitted_and_resume_is_exact(tmp_path):
    out = tmp_path / 'fit_kill'
    receipt = _supervise(out, tmp_path / 'receipt.json',
                         _child(out, 'run', '--sleep-in-fit', SLEEP_MODEL, '--sleep-seconds', '120'),
                         task=4, heartbeat=60, total=150)
    assert receipt['outcome'] == 'TASK_TIMEOUT'
    assert receipt['terminated_task']['task_id'] == f'fit:{SLEEP_MODEL}'
    assert receipt['termination_actions'][0] == 'SIGTERM'
    assert receipt['status_after']['completed_models_of_28'] >= 1
    events = [json.loads(x) for x in (out / 'run_events.jsonl').read_text().splitlines() if x.strip()]
    assert any(e['event'] == 'TERMINATED_BY_SUPERVISOR' for e in events)
    _verify_kill_then_exact_resume(out, receipt, tmp_path)


@pytest.mark.time_limit(300)
def test_evaluate_timeout_saved_scores_are_reused_not_refitted(tmp_path):
    out = tmp_path / 'evaluate_kill'
    receipt = _supervise(out, tmp_path / 'receipt.json',
                         _child(out, 'run', '--sleep-in-evaluate', SLEEP_MODEL, '--sleep-seconds', '120'),
                         task=4, heartbeat=60, total=150)
    assert receipt['outcome'] == 'TASK_TIMEOUT'
    assert receipt['terminated_task']['task_id'] == f'evaluate:{SLEEP_MODEL}'
    result = _verify_kill_then_exact_resume(out, receipt, tmp_path)
    assert SLEEP_MODEL in result['scores_reused'] and SLEEP_MODEL not in result['refitted']


@pytest.mark.time_limit(300)
def test_heartbeat_timeout_then_exact_resume(tmp_path):
    out = tmp_path / 'heartbeat'
    receipt = _supervise(out, tmp_path / 'receipt.json',
                         _child(out, 'run', '--sleep-in-fit', SLEEP_MODEL, '--sleep-seconds', '120',
                                '--pause-heartbeat-during-sleep'),
                         task=100, heartbeat=8, total=150)
    assert receipt['outcome'] == 'HEARTBEAT_TIMEOUT'
    _verify_kill_then_exact_resume(out, receipt, tmp_path)


@pytest.mark.time_limit(300)
def test_total_timeout_then_exact_resume(tmp_path):
    out = tmp_path / 'total'
    receipt = _supervise(out, tmp_path / 'receipt.json',
                         _child(out, 'run', '--sleep-in-fit', SLEEP_MODEL, '--sleep-seconds', '120'),
                         task=100, heartbeat=60, total=12)
    assert receipt['outcome'] == 'TOTAL_TIMEOUT'
    _verify_kill_then_exact_resume(out, receipt, tmp_path)


@pytest.mark.time_limit(300)
def test_sigkill_after_grace_lock_released_then_exact_resume(tmp_path):
    out = tmp_path / 'kill'
    receipt = _supervise(out, tmp_path / 'receipt.json',
                         _child(out, 'run', '--sleep-in-fit', SLEEP_MODEL, '--sleep-seconds', '120',
                                '--ignore-sigterm'),
                         task=4, heartbeat=60, total=150, grace=1.0)
    assert receipt['outcome'] == 'TASK_TIMEOUT'
    assert 'SIGKILL_AFTER_GRACE' in receipt['termination_actions']
    _verify_kill_then_exact_resume(out, receipt, tmp_path)  # resume must acquire the released lock


@pytest.mark.time_limit(240)
def test_uninterrupted_supervised_run_is_exact_and_complete(tmp_path):
    out = tmp_path / 'ok'
    receipt = _supervise(out, tmp_path / 'receipt.json', _child(out, 'run'), task=60, heartbeat=30, total=150)
    assert receipt['outcome'] == 'CHILD_EXITED_OK' and receipt['passed'] is True
    tasks = receipt['tasks_completed_this_session']
    assert sum(t['task_id'].startswith('fit:') for t in tasks) == 28
    assert sum(t['task_id'].startswith('evaluate:') for t in tasks) == 28
    assert sum(t['task_id'].startswith('rq2:') for t in tasks) == 30
    assert receipt['checkpoint_integrity_after']['errors'] == []
    results = json.loads((out / 'SYNTHETIC_results.json').read_text())
    recomputed = recompute_from_saved_scores(out, tmp_path / 'recompute')
    assert deep_differences(results, recomputed['results']) == []
