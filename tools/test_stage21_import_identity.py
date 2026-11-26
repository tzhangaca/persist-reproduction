"""Stage 21: import guard checks the ACTUALLY LOADED modules (not the disk)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from import_identity import ImportIdentityError, snapshot_attributes, verify_restored

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
MANIFEST = ROOT / 'manifests' / 'pinned_frozen_git_manifest.json'


def _shadow(tmp_path: Path) -> Path:
    pkg = tmp_path / 'shadow' / 'fp_persistence'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('SHADOW = True\n')
    return pkg.parent


def _run(code: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, '-B', '-c', textwrap.dedent(code)], capture_output=True,
                          text=True, timeout=60, env=env, cwd=str(TOOLS))


def test_loaded_shadow_package_is_rejected(tmp_path):
    shadow = _shadow(tmp_path)
    proc = _run(f"""
        import sys; sys.path.insert(0, {str(shadow)!r}); sys.path.insert(0, {str(TOOLS)!r})
        import fp_persistence
        from import_identity import import_frozen_package
        import_frozen_package({str(ROOT / 'frozen_repo')!r}, {str(MANIFEST)!r})
    """)
    assert proc.returncode != 0
    assert 'ImportIdentityError' in proc.stderr and 'ModuleNotFoundError' not in proc.stderr
    assert 'IMPORT_ISOLATION_BLOCKED' in proc.stderr and str(shadow) in proc.stderr


def test_shadow_on_disk_and_path_but_not_loaded_is_accepted(tmp_path):
    shadow = _shadow(tmp_path)
    proc = _run(f"""
        import sys; sys.path.insert(0, {str(TOOLS)!r})
        from import_identity import import_frozen_package
        records = import_frozen_package({str(ROOT / 'frozen_repo')!r}, {str(MANIFEST)!r})
        import fp_persistence
        assert not hasattr(fp_persistence, 'SHADOW')
        print('OK', len(records))
    """, {'PYTHONPATH': str(shadow)})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith('OK')


def test_modified_frozen_file_is_rejected(tmp_path):
    copy = tmp_path / 'frozen_copy'
    shutil.copytree(ROOT / 'frozen_repo', copy)
    target = copy / 'src' / 'fp_persistence' / 'persistence.py'
    target.write_text(target.read_text() + '\n# altered\n')
    proc = _run(f"""
        import sys; sys.path.insert(0, {str(TOOLS)!r})
        from import_identity import import_frozen_package
        import_frozen_package({str(copy)!r}, {str(MANIFEST)!r})
    """)
    assert proc.returncode != 0 and 'SHA mismatch' in proc.stderr


def test_unlisted_vendored_module_rejected_and_allowlisted_accepted():
    vendor = ROOT / 'vendor' / 'rq2_correction_6414f55.py'
    proc = _run(f"""
        import sys, importlib.util; sys.path.insert(0, {str(TOOLS)!r})
        from import_identity import import_frozen_package, verify_loaded_frozen_modules, ImportIdentityError
        frozen, manifest = {str(ROOT / 'frozen_repo')!r}, {str(MANIFEST)!r}
        import_frozen_package(frozen, manifest)
        name = 'fp_persistence.rq2_correction_6414f55'
        spec = importlib.util.spec_from_file_location(name, {str(vendor)!r})
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
        try:
            verify_loaded_frozen_modules(frozen, manifest)
            print('NOT REJECTED')
        except ImportIdentityError:
            print('REJECTED')
        import rq2_four_track_report as r
        verify_loaded_frozen_modules(frozen, manifest, allow_vendored={{name: (r.VENDOR_PATH, r.VENDOR_SHA256)}})
        print('ALLOWLISTED OK')
    """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ['REJECTED', 'ALLOWLISTED', 'OK']


def test_hooks_restored_after_session_and_leftovers_detected(frozen_run):
    import fp_persistence.confirmation as confirm
    import resumable_fdh_runner as runner
    snapshot = snapshot_attributes(confirm, runner.HOOKED_ATTRIBUTES)
    assert frozen_run['session'].hook_snapshot is not None
    verify_restored(confirm, frozen_run['session'].hook_snapshot)
    verify_restored(confirm, snapshot)
    original = confirm.simulate_context_reference
    confirm.simulate_context_reference = lambda *a, **k: None
    try:
        with pytest.raises(ImportIdentityError, match='not restored'):
            verify_restored(confirm, snapshot)
    finally:
        confirm.simulate_context_reference = original
