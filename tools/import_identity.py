"""Stage 21 import-identity guard for the frozen ``fp_persistence`` package.

Design rule (Stage 21 correction 4): verify the modules that are ACTUALLY
LOADED in ``sys.modules``. Do not scan the disk, PYTHONPATH or site-packages,
and do not reject an environment merely because another source tree named
``fp_persistence`` exists somewhere else.

Checks:
  (a) every loaded ``fp_persistence`` / ``fp_persistence.*`` module resolves to
      a regular file inside the frozen ``src`` directory (or is an explicitly
      allow-listed, SHA-pinned vendored module);
  (b) every such file's SHA-256 equals the pinned 58-file manifest entry;
  (c) callers can snapshot hooked attributes and later prove they were restored.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

PACKAGE = 'fp_persistence'


class ImportIdentityError(RuntimeError):
    """Raised when a loaded module is not the pinned frozen source."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_pinned_hashes(manifest_path: Path) -> dict[str, str]:
    """Return {'src/fp_persistence/x.py': sha256} from the pinned git manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    return {row['path']: row['sha256'] for row in manifest['files']}


def loaded_package_modules(modules: Mapping[str, Any] | None = None) -> dict[str, Any]:
    modules = sys.modules if modules is None else modules
    return {name: mod for name, mod in list(modules.items())
            if mod is not None and (name == PACKAGE or name.startswith(PACKAGE + '.'))}


def verify_loaded_frozen_modules(
    frozen_root: Path,
    manifest_path: Path,
    *,
    require_loaded: Iterable[str] = (PACKAGE,),
    allow_vendored: Mapping[str, tuple[Path, str]] | None = None,
    modules: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Verify the actually loaded package modules; return an identity record.

    ``frozen_root`` is the ``frozen_repo`` directory (manifest paths are
    relative to it). ``allow_vendored`` maps a module name to (path, sha256)
    for explicitly approved read-only vendored modules.
    """
    frozen_root = Path(frozen_root).resolve()
    src = frozen_root / 'src'
    pinned = load_pinned_hashes(manifest_path)
    allow_vendored = dict(allow_vendored or {})
    loaded = loaded_package_modules(modules)
    missing = [name for name in require_loaded if name not in loaded]
    if missing:
        raise ImportIdentityError(f'Required frozen modules are not loaded: {missing}')
    records: list[dict[str, str]] = []
    for name in sorted(loaded):
        module = loaded[name]
        file = getattr(module, '__file__', None)
        if not file:
            raise ImportIdentityError(f'{name} has no __file__ (namespace or synthetic module); refusing')
        path = Path(file).resolve()
        if name in allow_vendored:
            vendored_path, vendored_sha = allow_vendored[name]
            if path != Path(vendored_path).resolve():
                raise ImportIdentityError(f'Vendored module {name} loaded from unexpected path {path}')
            actual = _sha256(path)
            if actual != vendored_sha:
                raise ImportIdentityError(f'Vendored module {name} SHA mismatch: {actual}')
            records.append({'module': name, 'path': str(path), 'sha256': actual, 'kind': 'vendored'})
            continue
        try:
            relative = path.relative_to(frozen_root)
        except ValueError as error:
            raise ImportIdentityError(
                f'IMPORT_ISOLATION_BLOCKED: {name} was loaded from {path}, not from frozen {src}'
            ) from error
        if not str(relative).startswith('src/'):
            raise ImportIdentityError(f'{name} loaded outside frozen src: {path}')
        key = relative.as_posix()
        if key not in pinned:
            raise ImportIdentityError(f'{name} file {key} is not in the pinned 58-file manifest')
        actual = _sha256(path)
        if actual != pinned[key]:
            raise ImportIdentityError(f'{name} file {key} SHA mismatch with pinned manifest')
        records.append({'module': name, 'path': key, 'sha256': actual, 'kind': 'frozen'})
    return records


def import_frozen_package(frozen_root: Path, manifest_path: Path) -> list[dict[str, str]]:
    """Put frozen src first on sys.path, import, and verify what was loaded.

    If ``fp_persistence`` is already loaded (from anywhere), the verification
    is still applied to that already-loaded module: if it is not the frozen
    source, the call fails and reports the actual path.
    """
    src = str((Path(frozen_root) / 'src').resolve())
    if PACKAGE in sys.modules:
        # Verify the ALREADY-LOADED top-level package BEFORE importing any
        # submodule, so a wrong package fails as IMPORT_ISOLATION_BLOCKED with
        # its actual path (not as a misleading ModuleNotFoundError).
        verify_loaded_frozen_modules(frozen_root, manifest_path, require_loaded=(PACKAGE,))
    else:
        if src in sys.path:
            sys.path.remove(src)
        sys.path.insert(0, src)
        import fp_persistence  # noqa: F401
        verify_loaded_frozen_modules(frozen_root, manifest_path, require_loaded=(PACKAGE,))
    import fp_persistence.confirmation  # noqa: F401
    return verify_loaded_frozen_modules(frozen_root, manifest_path,
                                        require_loaded=(PACKAGE, PACKAGE + '.confirmation'))


def snapshot_attributes(module: Any, names: Iterable[str]) -> dict[str, Any]:
    return {name: getattr(module, name) for name in names}


def verify_restored(module: Any, snapshot: Mapping[str, Any]) -> None:
    changed = [name for name, obj in snapshot.items() if getattr(module, name) is not obj]
    if changed:
        raise ImportIdentityError(f'Hooked frozen attributes were not restored: {changed}')
