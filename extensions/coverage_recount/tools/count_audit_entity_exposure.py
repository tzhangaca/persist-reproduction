#!/usr/bin/env python3
"""Bounded, read-only recount of audit-entity legitimate exposure (PRIVATE, 2026-11-08).

Implements COUNTING_SPEC.md. Two implementations:
  A  frozen semantics: imports frozen 7752866 functions (verified against git blobs at runtime)
  B  independent streamed counter: csv module only (no pandas, no frozen code)
Writes ONLY aggregate integers/dates to --outdir. No model, no simulation, no row-level output.

Usage:
  python count_audit_entity_exposure.py --dataset {sparkov,ibm} --impl {A,B} --input F [F ...] \
      --protocol <frozen_src_dir> --research-repo <repo> --outdir <dir> [--timeout-seconds 1800]
"""
from __future__ import annotations
import argparse, csv, hashlib, json, resource, signal, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
FROZEN_COMMIT = "775286696ce0523555a9c996d5f51843df78ff07"
EXPECTED_SHA = {"fraudTrain.csv": "fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d",
                "fraudTest.csv": "12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0",
                "card_transaction.v1.csv": "68c438319cf27614d5564b7b520814036f0d7e087b3a17d8c15081848e0f02de"}
AUDIT_DAYS = 31
FROZEN_MODULES = ["src/fp_persistence/confirmation.py", "src/fp_persistence/temporal.py", "src/fp_persistence/datasets/ibm.py",
                  "src/fp_persistence/datasets/sparkov.py", "src/fp_persistence/datasets/base.py", "configs/implementation_manifest.yaml"]


class Timeout(Exception):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def summarize(exposure: dict, all_audit_entities: set, audit_rows: int, legit_rows: int, days: list, labels: Counter) -> dict:
    """Shared bucket logic (pure function; unit-tested)."""
    exp_all = {e: exposure.get(e, 0) for e in all_audit_entities}
    n = Counter()
    for v in exp_all.values():
        n["n_0" if v == 0 else "n_1" if v == 1 else "n_2_4" if v <= 4 else "n_5_19" if v <= 19 else "n_20_plus"] += 1
    out = {k: n.get(k, 0) for k in ("n_0", "n_1", "n_2_4", "n_5_19", "n_20_plus")}
    out["n_0_1"] = out["n_0"] + out["n_1"]
    out["total_all_audit_entities"] = len(all_audit_entities)
    out["total_entities_with_legit_audit"] = sum(1 for v in exp_all.values() if v > 0)
    out["reconciles"] = out["total_all_audit_entities"] == out["n_0"] + out["n_1"] + out["n_2_4"] + out["n_5_19"] + out["n_20_plus"]
    out["audit_rows"] = audit_rows; out["legitimate_audit_rows"] = legit_rows
    out["sum_exposure_equals_legit_rows"] = sum(exp_all.values()) == legit_rows
    out["audit_first_day"], out["audit_last_day"], out["audit_distinct_days"] = (days[0], days[-1], len(days)) if days else (None, None, 0)
    out["audit_label_counts"] = {str(k): v for k, v in sorted(labels.items())}
    return out


def audit_days_from(all_days: set) -> list:
    d = sorted(all_days)
    if len(d) < AUDIT_DAYS:
        raise ValueError("Insufficient available days for the audit horizon")
    return d[-AUDIT_DAYS:]


# ---------------------------------------------------------------- implementation B (independent)
def b_rows(dataset: str, paths: list[Path]):
    for p in paths:
        with p.open(newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                if dataset == "sparkov":
                    ent = row["cc_num"].strip(); ts = row["trans_date_trans_time"]; lab = row["is_fraud"].strip()
                    if not ent or len(ts) < 19 or lab not in ("0", "1"):
                        raise ValueError(f"invalid Sparkov row in {p.name}")
                    yield ts[:10], ent, lab == "0"
                else:
                    u, c = row["User"].strip(), row["Card"].strip(); lab = row["Is Fraud?"].strip()
                    if not u or not c or lab not in ("Yes", "No"):
                        raise ValueError("invalid IBM row")
                    day = f"{int(row['Year']):04d}-{int(row['Month']):02d}-{int(row['Day']):02d}"
                    yield day, (int(u), int(c)), lab == "No"


def impl_b(dataset, paths):
    days = set()
    for d, _, _ in b_rows(dataset, paths):
        days.add(d)
    aud = set(audit_days_from(days))
    exposure, ents, labels = defaultdict(int), set(), Counter(); ar = lr = 0
    for d, e, legit in b_rows(dataset, paths):
        if d in aud:
            ar += 1; ents.add(e); labels["legit" if legit else "fraud"] += 1
            if legit:
                lr += 1; exposure[e] += 1
    return summarize(exposure, ents, ar, lr, sorted(aud), labels), {"total_rows_seen": None, "distinct_days_all": len(days)}


# ---------------------------------------------------------------- implementation A (frozen semantics)
def verify_frozen(protocol: Path, repo: Path) -> dict:
    res = {}
    for rel in FROZEN_MODULES:
        blob = subprocess.check_output(["git", "-C", str(repo), "show", f"{FROZEN_COMMIT}:{rel}"])
        ok = hashlib.sha256(blob).hexdigest() == sha(protocol / rel)
        res[rel] = ok
        if not ok:
            raise SystemExit(f"frozen source mismatch: {rel}")
    return res


def impl_a(dataset, paths, protocol: Path):
    sys.path.insert(0, str(protocol / "src"))
    import pandas as pd
    from fp_persistence.config import load_manifest
    from fp_persistence.confirmation import load_environment_data, resolve_fields, canonical_binary_label
    from fp_persistence.temporal import make_temporal_split
    manifest = load_manifest(protocol / "configs/implementation_manifest.yaml")
    if dataset == "sparkov":
        frame = load_environment_data("sparkov", paths, manifest)  # verifies SHAs internally
        f = resolve_fields("sparkov", manifest)
        split = make_temporal_split(frame[f.timestamp], audit_days=manifest["temporal_design"]["audit_days"], validation_days=manifest["temporal_design"]["validation_days"])
        audit = frame.loc[split.audit]
        days = sorted(pd.to_datetime(audit[f.timestamp]).dt.normalize().dt.strftime("%Y-%m-%d").unique().tolist())
        legit = audit.loc[audit[f.label].eq(0)]
        exposure = legit.groupby(f.entity, dropna=False).size().to_dict()
        ents = set(audit[f.entity].tolist())
        labels = Counter({"legit": int((audit[f.label] == 0).sum()), "fraud": int((audit[f.label] == 1).sum())})
        extra = {"total_rows_seen": int(len(frame)), "split_rows": {"training": int(split.training.sum()), "validation": int(split.validation.sum()), "audit": int(split.audit.sum())}}
        return summarize(exposure, ents, int(len(audit)), int(len(legit)), days, labels), extra
    # IBM: frozen row functions applied chunkwise to the needed columns
    from fp_persistence.datasets.ibm import assign_ibm_source_row_id, parse_ibm_core, IBM_ENTITY_ID, IBM_EVENT_TIMESTAMP, IBM_SOURCE_ROW_ID
    from fp_persistence.confirmation import sha256_file  # frozen hash helper
    if manifest["datasets"]["ibm"]["source_artifacts"]["extracted_csv"]["sha256"] != sha256_file(paths[0]):
        raise SystemExit("IBM extracted CSV hash mismatch (frozen check)")
    cols = ["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Is Fraud?"]
    def chunks():
        offset = 0
        for ch in pd.read_csv(paths[0], usecols=cols, chunksize=2_000_000, dtype={"Time": "string", "Amount": "string", "Is Fraud?": "string"}):
            ch = assign_ibm_source_row_id(ch); ch[IBM_SOURCE_ROW_ID] += offset; offset += len(ch)
            p = parse_ibm_core(ch); p["Is Fraud?"] = canonical_binary_label(p["Is Fraud?"], environment="ibm")
            yield p
    alldays = set(); n = 0
    for p in chunks():
        alldays.update(p[IBM_EVENT_TIMESTAMP].dt.normalize().unique().tolist()); n += len(p)
    # apply the frozen split rule to the full-dataset day set via make_temporal_split on a day-level series
    dayser = pd.Series(sorted(alldays))
    split = make_temporal_split(dayser, audit_days=manifest["temporal_design"]["audit_days"], validation_days=manifest["temporal_design"]["validation_days"])
    aud_days = set(dayser[split.audit].tolist())
    exposure, ents, labels = Counter(), set(), Counter(); ar = lr = 0
    for p in chunks():
        a = p.loc[p[IBM_EVENT_TIMESTAMP].dt.normalize().isin(aud_days)]
        if a.empty:
            continue
        ar += len(a); ents.update(a[IBM_ENTITY_ID].tolist())
        lg = a.loc[a["Is Fraud?"].eq(0)]; lr += len(lg)
        labels["legit"] += len(lg); labels["fraud"] += len(a) - len(lg)
        exposure.update(lg[IBM_ENTITY_ID].value_counts().to_dict())
    days = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in aud_days)
    return summarize(dict(exposure), ents, ar, lr, days, labels), {"total_rows_seen": n, "distinct_days_all": len(alldays), "chunked": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sparkov", "ibm"], required=True); ap.add_argument("--impl", choices=["A", "B"], required=True)
    ap.add_argument("--input", type=Path, nargs="+", required=True); ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--research-repo", type=Path, required=True); ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    a = ap.parse_args(); a.outdir.mkdir(parents=True, exist_ok=True)
    out_file = a.outdir / f"counts_{a.dataset}_{a.impl}.json"
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    t0 = time.time()
    hashes = {p.name: sha(p) for p in a.input}
    for n, h in hashes.items():
        if EXPECTED_SHA.get(n) != h:
            raise SystemExit(f"input SHA mismatch {n}")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(Timeout())); signal.alarm(a.timeout_seconds)
    frozen = verify_frozen(a.protocol, a.research_repo) if a.impl == "A" else None
    try:
        res, extra = (impl_a if a.impl == "A" else lambda d, p, _: impl_b(d, p))(a.dataset, a.input, a.protocol)
        status = "COMPLETE"
    except Timeout:
        res, extra, status = {}, {}, "TIMEOUT"
    signal.alarm(0)
    import platform
    rec = {"dataset": a.dataset, "implementation": a.impl, "status": status, "inputs_sha256": hashes, "frozen_commit": FROZEN_COMMIT,
           "frozen_modules_verified": frozen, "python": sys.version.split()[0], "platform": platform.platform(),
           "elapsed_seconds": round(time.time() - t0, 1), "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           "counts": res, "extra": extra}
    if a.impl == "A":
        import pandas, numpy
        rec["packages"] = {"pandas": pandas.__version__, "numpy": numpy.__version__}
    out_file.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("dataset", "implementation", "status", "elapsed_seconds", "peak_rss_bytes")} | {"counts": {k: v for k, v in res.items() if k != "audit_label_counts"} | {"labels": res.get("audit_label_counts")}}, indent=1))
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
