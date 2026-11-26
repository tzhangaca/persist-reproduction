#!/usr/bin/env python3
"""SYNTHETIC-ONLY child process for Stage 21 supervisor/resume tests.

Builds the 800-row synthetic FDH-shaped fixture in memory (no files read other
than frozen source/config), runs the real CheckpointSession + frozen
run_confirmation_frame with small replicate counts, and supports TEST-ONLY
fault injection (sleep in one model fit, paused heartbeat, ignored SIGTERM).
It cannot load FDH data: there is no data argument.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from import_identity import import_frozen_package  # noqa: E402

import_frozen_package(ROOT / 'frozen_repo', ROOT / 'manifests' / 'pinned_frozen_git_manifest.json')

import fp_persistence.confirmation as confirm  # noqa: E402
from fp_persistence.config import load_manifest  # noqa: E402
from fp_persistence.confirmation import ExecutionControls  # noqa: E402

from resumable_fdh_runner import (CheckpointSession, PauseAfterCheckpoint, atomic_bytes, atomic_json,  # noqa: E402
                                  checked_json, exclusive, identity_for, json_bytes, run_with_checkpoints)
from stage21_synthetic_fixture import synthetic_frame  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('run', 'resume'), required=True)
    p.add_argument('--kernels', choices=('frozen', 'accelerated'), default='frozen')
    p.add_argument('--perm-replicates', type=int, default=2)
    p.add_argument('--boot-replicates', type=int, default=2)
    p.add_argument('--heartbeat-seconds', type=float, default=0.5)
    p.add_argument('--sleep-in-fit', help='TEST ONLY: model key, e.g. RandomForest__101')
    p.add_argument('--sleep-in-evaluate', help='TEST ONLY: model key; sleeps AFTER its scores are saved')
    p.add_argument('--sleep-seconds', type=float, default=0.0)
    p.add_argument('--pause-heartbeat-during-sleep', action='store_true')
    p.add_argument('--ignore-sigterm', action='store_true')
    a = p.parse_args(argv)
    manifest_path = ROOT / 'frozen_repo/configs/implementation_manifest.yaml'
    manifest = load_manifest(manifest_path)
    controls = ExecutionControls(a.perm_replicates, 2026091601, a.boot_replicates, 2026091602,
                                 synthetic_fixture=True)
    identity = identity_for(manifest_path, runtime={'test': 'synthetic only'}, controls=controls,
                            fixture=True, kernel_mode=a.kernels)
    folder = a.output.resolve()
    if a.mode == 'run':
        folder.mkdir(mode=0o700)
    with exclusive(folder):
        ident_path = folder / 'RUN_IDENTITY.json'
        if a.mode == 'run':
            atomic_json(ident_path, identity)
        elif checked_json(ident_path) != identity:
            raise RuntimeError('RESUME BLOCKED: identity changed')
        session = CheckpointSession(folder, identity, kernel_mode=a.kernels)
        session.install_sigterm_handler()
        if a.ignore_sigterm:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if a.sleep_in_fit:
            canonical_fit = confirm.fit_binary_model

            def sleepy_fit(spec, *args, **kwargs):
                if f'{spec.configuration}__{spec.seed}' == a.sleep_in_fit:
                    session.heartbeat_paused = a.pause_heartbeat_during_sleep
                    time.sleep(a.sleep_seconds)
                    session.heartbeat_paused = False
                return canonical_fit(spec, *args, **kwargs)

            confirm.fit_binary_model = sleepy_fit
        if a.sleep_in_evaluate:
            canonical_evaluate = confirm.evaluate_model_scores

            def sleepy_evaluate(**kwargs):
                if session.current_key == a.sleep_in_evaluate:
                    session.heartbeat_paused = a.pause_heartbeat_during_sleep
                    time.sleep(a.sleep_seconds)
                    session.heartbeat_paused = False
                return canonical_evaluate(**kwargs)

            confirm.evaluate_model_scores = sleepy_evaluate
        session.event('SESSION_START', mode=a.mode, pid=os.getpid(), kernel_mode=a.kernels)
        session.start_heartbeat(a.heartbeat_seconds)
        try:
            results = run_with_checkpoints(synthetic_frame(), manifest, controls, session)
        except PauseAfterCheckpoint:
            return 0
        finally:
            session.stop_heartbeat()
        atomic_bytes(folder / 'SYNTHETIC_results.json', json_bytes(results))
        session.event('ALL_FROZEN_STAGES_COMPLETED', new_models=session.new_models, new_pairs=session.new_pairs)
        print(json.dumps({'new_models': session.new_models, 'new_pairs': session.new_pairs}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
