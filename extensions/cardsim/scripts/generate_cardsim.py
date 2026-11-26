#!/usr/bin/env python3
"""Generate one CardSim dataset (PRIVATE). Network is disabled; DCPC files come from the cloned repo. RSS watchdog 8 GiB.
Output (private): parquet with generator columns + event_id (stable sort) + oracle posterior odds (diagnostic only), and a JSON receipt.
Usage: python -I -B generate_cardsim.py --src CARDSIM_REPO --seed S --n-payers N --n-days D --start YYYY-MM-DD --out PARQUET --receipt JSON
"""
import argparse, hashlib, json, os, resource, socket, sys, threading, time
from pathlib import Path

LIMIT_GIB = 8.0


def _no_net(*a, **k):
    raise RuntimeError("network disabled in this run")


socket.socket = _no_net  # type: ignore
socket.create_connection = _no_net  # type: ignore


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)


def guard(note, t0):
    while True:
        time.sleep(2)
        if peak() > LIMIT_GIB:
            Path(note).write_text(json.dumps({"KILLED_BY_GUARD": True, "peak_rss_gib": round(peak(), 2), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            os._exit(99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n-payers", type=int, required=True)
    ap.add_argument("--n-days", type=int, required=True); ap.add_argument("--start", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True); a = ap.parse_args()
    for p in (a.out, a.receipt):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    t0 = time.time(); threading.Thread(target=guard, args=(str(a.receipt) + ".guard.json", t0), daemon=True).start()
    sys.path.insert(0, str(a.src))
    import numpy as np, pandas as pd
    from cardsim import Cardsim
    import cardsim as cs_mod
    src_file = Path(cs_mod.__file__).resolve()
    assert str(src_file).startswith(str(a.src.resolve())), src_file
    sim = Cardsim(seed=a.seed, dcpc_folder=str(a.src / "cardsim" / "dcpc"), log_level="WARNING")
    df = sim.simulate(n_payers=a.n_payers, n_days=a.n_days, start_date=a.start)
    if df is None:
        raise SystemExit("simulate() returned None (internal failure logged by cardsim)")
    t_gen = time.time() - t0
    odds = np.asarray(sim.fraud_posterior_odds)
    assert len(odds) == len(df)
    thr = np.percentile(odds, (1 - sim.fraud_flag_threshold) * 100)
    label_equals_threshold = bool(np.array_equal(df["fraud"].to_numpy(), (odds >= thr).astype(int)))
    df = df.assign(oracle_posterior_odds=odds)
    df = df.sort_values(["date_time", "payer_id", "payee_id", "amount"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "event_id", np.arange(len(df), dtype=np.int64))
    df.to_parquet(a.out, index=False)
    h = hashlib.sha256(a.out.read_bytes()).hexdigest()
    rec = {"seed": a.seed, "n_payers": a.n_payers, "n_days": a.n_days, "start": a.start, "run_id": sim.run_id, "rows": int(len(df)),
           "columns": list(df.columns), "cardsim_file": str(src_file.name), "cardsim_sha256": hashlib.sha256(src_file.read_bytes()).hexdigest(),
           "fraud_flag_threshold": sim.fraud_flag_threshold, "fraud_rate_param": sim.fraud_rate, "lr_cap": sim.lr_cap,
           "label_equals_global_top1pct_of_posterior_odds": label_equals_threshold, "posterior_odds_threshold": float(thr),
           "n_payees": int(sim.n_payees), "generation_s": round(t_gen, 1), "total_s": round(time.time() - t0, 1), "peak_rss_gib": round(peak(), 2),
           "parquet_bytes": a.out.stat().st_size, "parquet_sha256": h, "network": "disabled (socket patched)"}
    a.receipt.write_text(json.dumps(rec, indent=1) + "\n"); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
