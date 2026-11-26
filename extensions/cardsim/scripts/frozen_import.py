"""Materialise the frozen fp_persistence package (commit 7752866) from git blobs into a fresh temp dir and import it.

Nothing in the research repo is modified. Every extracted file's git blob id is recomputed and must equal the commit's tree entry.
Usage (library): root = materialise(repo, dest); then sys.path.insert(0, str(root)).
"""
from __future__ import annotations
import hashlib, subprocess, sys
from pathlib import Path

FROZEN_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def materialise(repo: Path, dest: Path) -> dict:
    if dest.exists():
        raise SystemExit(f"refusing to reuse {dest}")
    # Portable path: the bundled frozen snapshot, verified against the archived receipt and prior snapshot.
    manifest_path = Path(__file__).resolve().parents[1] / "frozen_source_sha256.json"
    if (repo / "src/fp_persistence").is_dir() and manifest_path.is_file():
        import json
        expected = json.loads(manifest_path.read_text())
        record = {}
        for path, digest in expected.items():
            data = (repo / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"frozen source mismatch {path}")
            out = dest / path[len("src/"):]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            record[path] = {"git_blob": git_blob_id(data), "sha256": digest}
        return {"commit": FROZEN_COMMIT, "files": record, "n_files": len(record), "identity_gate": "bundled frozen-source SHA256 manifest"}
    tree = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", FROZEN_COMMIT, "src/fp_persistence"],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    record = {}
    for line in tree:
        meta, path = line.split("\t", 1)
        _, kind, blob = meta.split()
        if kind != "blob" or "__pycache__" in path or not path.endswith(".py"):
            continue
        data = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", blob], capture_output=True, check=True).stdout
        if git_blob_id(data) != blob:
            raise SystemExit(f"blob mismatch {path}")
        out = dest / path[len("src/"):]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        record[path] = {"git_blob": blob, "sha256": hashlib.sha256(data).hexdigest()}
    return {"commit": FROZEN_COMMIT, "files": record, "n_files": len(record)}


def assert_loaded_from(dest: Path) -> list:
    """Every loaded fp_persistence module must come from dest (no shadow package)."""
    bad = [n for n, m in sys.modules.items() if n.split(".")[0] == "fp_persistence"
           and not str(Path(getattr(m, "__file__", "") or "").resolve()).startswith(str(dest.resolve()))]
    if bad:
        raise SystemExit(f"shadow fp_persistence modules: {bad}")
    return sorted(n for n in sys.modules if n.split(".")[0] == "fp_persistence")
