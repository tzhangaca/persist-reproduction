#!/usr/bin/env python3
"""Supervise a Stage 21 runner process with REAL timeouts (PRIVATE).

Stage 21 correction 3: a wall-clock check only at checkpoint boundaries cannot
stop a single task that runs for 25 hours. This supervisor runs the runner as
a child in its own process group and enforces, from OUTSIDE the child:

  * per-task timeouts (model fit / model evaluate / RQ2 pair, or one default),
    measured from the moment the supervisor observes TASK_START;
  * a heartbeat (liveness) timeout: no event of any kind for N seconds;
  * a total wall-clock timeout.

On any breach: SIGTERM to the whole process group (the child's handler writes
one TERMINATED_BY_SUPERVISOR event and exits WITHOUT writing checkpoints),
then SIGKILL after ``--grace-seconds``. Completed checkpoints are safe because
every write is tmp+fsync+os.replace; the run lock (flock) is released by the
kernel when the process dies. Afterwards every checkpoint envelope and
referenced binary is re-verified and ``SUPERVISOR_RECEIPT_*.json`` is written.
``--resume`` then recomputes only the unfinished task.

Usage:
  supervised_run.py --private-output DIR --task-timeout-seconds 3600 \
      --heartbeat-timeout-seconds 300 --total-timeout-seconds 21600 -- \
      python tools/resumable_fdh_runner.py --resume ... --private-output DIR
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

TOOLS = Path(__file__).resolve().parent


def stamp() -> str:
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


class EventTail:
    """Incrementally read NEW complete lines of run_events.jsonl (torn lines tolerated)."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0
        self.partial = b''
        self.torn = 0

    def poll(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open('rb') as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        self.offset += len(chunk)
        data = self.partial + chunk
        lines = data.split(b'\n')
        self.partial = lines.pop()
        events = []
        for line in lines:
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                self.torn += 1
        return events


def terminate_group(pgid: int, proc: subprocess.Popen, grace: float) -> list[str]:
    actions = []
    try:
        os.killpg(pgid, signal.SIGTERM)
        actions.append('SIGTERM')
    except ProcessLookupError:
        return actions
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.05)
    if proc.poll() is None:
        actions.append('SIGKILL_AFTER_GRACE')
    try:
        os.killpg(pgid, signal.SIGKILL)  # reap any surviving group members
    except ProcessLookupError:
        pass
    proc.wait()
    return actions


def task_limit(kind: str | None, args: argparse.Namespace) -> float | None:
    specific = {'model_fit': args.fit_timeout_seconds, 'model_evaluate': args.evaluate_timeout_seconds,
                'rq2_pair': args.rq2_pair_timeout_seconds}.get(kind or '')
    return specific if specific is not None else args.task_timeout_seconds


def supervise(command: list[str], args: argparse.Namespace) -> dict[str, Any]:
    folder = args.private_output.expanduser().resolve()
    events_path = folder / 'run_events.jsonl'
    tail = EventTail(events_path)
    started = time.monotonic()
    proc = subprocess.Popen(command, start_new_session=True,
                            env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    pgid = os.getpgid(proc.pid)
    last_event_at = started
    current: dict[str, Any] | None = None
    completed_tasks: list[dict[str, Any]] = []
    reason, actions, last_events = None, [], []
    try:
        while True:
            now = time.monotonic()
            for event in tail.poll():
                last_event_at = now
                last_events = (last_events + [event])[-10:]
                if event.get('event') == 'TASK_START':
                    current = {'task_id': event.get('task_id'), 'task_kind': event.get('task_kind'), 'observed_at': now}
                elif event.get('event') == 'TASK_DONE':
                    completed_tasks.append({'task_id': event.get('task_id'), 'task_seconds': event.get('task_seconds')})
                    current = None
            if proc.poll() is not None:
                break
            if args.total_timeout_seconds and now - started >= args.total_timeout_seconds:
                reason = 'TOTAL_TIMEOUT'
            elif args.heartbeat_timeout_seconds and now - last_event_at >= args.heartbeat_timeout_seconds:
                reason = 'HEARTBEAT_TIMEOUT'
            elif current is not None:
                limit = task_limit(current['task_kind'], args)
                if limit and now - current['observed_at'] >= limit:
                    reason = 'TASK_TIMEOUT'
            if reason:
                actions = terminate_group(pgid, proc, args.grace_seconds)
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        reason = 'SUPERVISOR_INTERRUPTED'
        actions = terminate_group(pgid, proc, args.grace_seconds)
    for event in tail.poll():
        last_events = (last_events + [event])[-10:]
    elapsed = round(time.monotonic() - started, 3)
    if reason is None:
        outcome = 'CHILD_EXITED_OK' if proc.returncode == 0 else 'CHILD_FAILED'
    else:
        outcome = reason
    sys.path.insert(0, str(TOOLS))
    from resumable_fdh_runner import status, verify_checkpoint_tree
    receipt = {'schema': 'stage21-supervisor-receipt-v1', 'outcome': outcome,
               'passed': outcome == 'CHILD_EXITED_OK', 'returncode': proc.returncode,
               'elapsed_seconds': elapsed, 'command': command,
               'limits': {'task_timeout_seconds': args.task_timeout_seconds,
                          'fit_timeout_seconds': args.fit_timeout_seconds,
                          'evaluate_timeout_seconds': args.evaluate_timeout_seconds,
                          'rq2_pair_timeout_seconds': args.rq2_pair_timeout_seconds,
                          'heartbeat_timeout_seconds': args.heartbeat_timeout_seconds,
                          'total_timeout_seconds': args.total_timeout_seconds,
                          'grace_seconds': args.grace_seconds},
               'terminated_task': None if reason is None or current is None else
               {'task_id': current['task_id'], 'task_kind': current['task_kind'],
                'observed_running_seconds': round(time.monotonic() - current['observed_at'], 3)},
               'termination_actions': actions, 'tasks_completed_this_session': completed_tasks,
               'last_events': last_events, 'torn_event_lines_ignored': tail.torn,
               'status_after': status(folder) if folder.exists() else None,
               'checkpoint_integrity_after': verify_checkpoint_tree(folder) if folder.exists() else None}
    target = args.receipt or (folder.parent if not folder.exists() else folder) / f'SUPERVISOR_RECEIPT_{stamp()}_{os.getpid()}.json'
    target = Path(target)
    if target.exists():
        raise SystemExit(f'refusing to overwrite {target}')
    tmp = target.with_name(target.name + f'.incomplete-{os.getpid()}')
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, target)
    receipt['receipt_path'] = str(target)
    return receipt


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--' not in argv:
        raise SystemExit('usage: supervised_run.py [options] -- CMD ARGS...')
    split = argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--private-output', type=Path, required=True)
    parser.add_argument('--task-timeout-seconds', type=float, required=True)
    parser.add_argument('--fit-timeout-seconds', type=float)
    parser.add_argument('--evaluate-timeout-seconds', type=float)
    parser.add_argument('--rq2-pair-timeout-seconds', type=float)
    parser.add_argument('--heartbeat-timeout-seconds', type=float, required=True)
    parser.add_argument('--total-timeout-seconds', type=float, required=True)
    parser.add_argument('--grace-seconds', type=float, default=10.0)
    parser.add_argument('--poll-seconds', type=float, default=0.25)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        parser.error('missing command after --')
    for name in ('task_timeout_seconds', 'heartbeat_timeout_seconds', 'total_timeout_seconds'):
        if getattr(args, name) <= 0:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    receipt = supervise(command, args)
    print(json.dumps({k: receipt[k] for k in ('outcome', 'passed', 'returncode', 'elapsed_seconds',
                                              'terminated_task', 'receipt_path')}, default=str))
    return 0 if receipt['passed'] else (124 if receipt['outcome'].endswith('TIMEOUT') else 1)


if __name__ == '__main__':
    raise SystemExit(main())
