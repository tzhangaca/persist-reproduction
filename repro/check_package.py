#!/usr/bin/env python3
"""Check exact distribution membership and SHA-256 hashes; no scientific dependencies."""
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "SHA256SUMS.txt"
expected = {}
for line in SUM.read_text(encoding="utf-8").splitlines():
    digest, rel = line.split("  ", 1)
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or rel in expected or len(digest) != 64:
        raise SystemExit(f"Invalid manifest entry: {rel}")
    expected[rel] = digest
actual = {p.relative_to(ROOT).as_posix():p for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
actual.pop(SUM.name, None)
missing = sorted(set(expected)-set(actual)); extra = sorted(set(actual)-set(expected))
bad = sorted(r for r,p in actual.items() if r in expected and (p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != expected[r]))
report = {"status":"PASS" if not (missing or extra or bad) else "FAIL", "listed_files":len(expected), "missing":missing, "extra":extra, "hash_errors":bad}
print(json.dumps(report,indent=2))
raise SystemExit(0 if report["status"]=="PASS" else 1)
