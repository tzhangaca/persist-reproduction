#!/usr/bin/env python3
"""Run ONE command under a hard wall-clock limit (Stage 21, PRIVATE).

* The child runs in its own session/process group (``start_new_session``).
* At ``--timeout-seconds`` the WHOLE group gets SIGTERM; after
  ``--grace-seconds`` any survivor gets SIGKILL. No exceptions, no extensions.
* stdout/stderr go straight to files in ``--out-dir`` (unbuffered on our side),
  so everything the child already wrote, including per-case JSONL flushed
  by the child, is preserved after a kill.
* ``BOUNDED_RUN_STATUS.json`` is written atomically. A timeout is always
  ``TIMEOUT_NOT_PASSED``; only exit code 0 within the limit is ``PASSED``.

Usage:
  run_bounded.py --timeout-seconds 180 --out-dir DIR [--jsonl FILE] -- CMD ARGS...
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


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + f'.incomplete-{os.getpid()}')
    with tmp.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def completed_records(jsonl: Path | None) -> dict:
    """Summarize already-flushed child diagnostics; tolerate a torn last line."""
    if jsonl is None or not jsonl.exists():
        return {'jsonl': None if jsonl is None else str(jsonl), 'present': False}
    done, started, torn = [], [], 0
    for line in jsonl.read_text(encoding='utf-8').splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            torn += 1
            continue
        if record.get('event') == 'CASE_START':
            started.append(record.get('case'))
        if record.get('event') == 'CASE_DONE':
            done.append({'case': record.get('case'), 'pass': record.get('pass')})
    finished = {item['case'] for item in done}
    return {'jsonl': str(jsonl), 'present': True, 'completed_cases': done,
            'started_but_unfinished': [c for c in started if c not in finished],
            'torn_lines_ignored': torn}


def kill_group(pgid: int, grace: float, proc: subprocess.Popen) -> list[str]:
    actions = []
    try:
        os.killpg(pgid, signal.SIGTERM)
        actions.append(f'{stamp()} SIGTERM process group {pgid}')
    except ProcessLookupError:
        return actions
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)  # also reaps any grandchildren left in the group
        actions.append(f'{stamp()} SIGKILL process group {pgid}')
    except ProcessLookupError:
        pass
    proc.wait()
    return actions


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--' not in argv:
        raise SystemExit('usage: run_bounded.py [options] -- CMD ARGS...')
    split = argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout-seconds', type=float, required=True)
    parser.add_argument('--grace-seconds', type=float, default=5.0)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--jsonl', type=Path, help='child per-case diagnostics file (summarized afterwards)')
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        parser.error('missing command after --')
    if args.timeout_seconds <= 0:
        parser.error('--timeout-seconds must be positive')
    out = args.out_dir.expanduser().resolve()
    if out.exists():
        parser.error(f'refusing to overwrite existing output directory {out}')
    out.mkdir(parents=True, mode=0o700)
    status_path = out / 'BOUNDED_RUN_STATUS.json'
    base = {'command': command, 'cwd': os.getcwd(), 'timeout_seconds': args.timeout_seconds,
            'grace_seconds': args.grace_seconds, 'started_at_utc': stamp()}
    atomic_write_json(status_path, {**base, 'status': 'RUNNING_NOT_PASSED'})
    started = time.monotonic()
    with (out / 'stdout.txt').open('wb') as stdout, (out / 'stderr.txt').open('wb') as stderr:
        proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True,
                                env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
        pgid = os.getpgid(proc.pid)
        actions: list[str] = []
        timed_out = False
        try:
            while proc.poll() is None:
                if time.monotonic() - started >= args.timeout_seconds:
                    timed_out = True
                    actions = kill_group(pgid, args.grace_seconds, proc)
                    break
                time.sleep(0.2)
        except KeyboardInterrupt:
            actions = kill_group(pgid, args.grace_seconds, proc)
            atomic_write_json(status_path, {**base, 'status': 'INTERRUPTED_NOT_PASSED',
                                            'actions': actions, 'diagnostics': completed_records(args.jsonl)})
            return 130
    elapsed = round(time.monotonic() - started, 3)
    returncode = proc.returncode
    if timed_out:
        status = 'TIMEOUT_NOT_PASSED'
    elif returncode == 0:
        status = 'PASSED'
    else:
        status = 'FAILED_NOT_PASSED'
    atomic_write_json(status_path, {**base, 'status': status, 'returncode': returncode,
                                    'elapsed_seconds': elapsed, 'finished_at_utc': stamp(),
                                    'termination_actions': actions,
                                    'diagnostics': completed_records(args.jsonl)})
    print(json.dumps({'status': status, 'elapsed_seconds': elapsed, 'returncode': returncode,
                      'out_dir': str(out)}))
    return 0 if status == 'PASSED' else (124 if timed_out else 1)


if __name__ == '__main__':
    raise SystemExit(main())
