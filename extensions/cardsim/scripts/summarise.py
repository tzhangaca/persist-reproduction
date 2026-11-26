#!/usr/bin/env python3
"""Build DATA_AND_MODEL_HEALTH.csv and RUN_LEVEL_RESULTS.csv (+Holm over 12 primary p) from outputs/. No data access."""
import csv, json, sys
from pathlib import Path
R = Path(sys.argv[1]); FITS = sorted((R / "outputs/fits").glob("*.json")); FITS = [f for f in FITS if not f.name.endswith("guard.json")]
st = json.loads((R / "outputs/primary_structure.json").read_text())
h = []
for f in FITS:
    r = json.loads(f.read_text()); s = r["selection"]
    h.append({"family": r["family"], "seed": r["seed"], "fit_s": r["fit_s"], "peak_rss_gib": r["peak_rss_gib"], "best_iteration": r["best_iteration"],
              "rounds_evaluated": r["rounds_evaluated"], "val_prevalence": round(r["validation"]["prevalence"], 6), "val_pr_auc": round(r["validation"]["pr_auc"], 4),
              "val_roc_auc": round(r["validation"]["roc_auc"], 4), "audit_pr_auc": round(r["audit"]["pr_auc"], 4), "audit_roc_auc": round(r["audit"]["roc_auc"], 4),
              "audit_scores_finite": f'{r["audit"]["finite"]}/{r["audit"]["n"]}', "unique_legit_scores": r["audit"]["unique_legit_scores"],
              "N_legit": s["N_legit"], "K": s["K"], "tied_with_K": s["tied_with_K"], "reverse_tiebreak_changed": s["reverse_tiebreak_changed"],
              "shuffle_invariant": s["selection_invariant_to_row_shuffle"], "audit_score_sha256": r["audit"]["score_sha256"][:16], "selected_sha256": s["selected_sha256"][:16],
              **{k: v for k, v in r["gates"].items()}})
with open(R / "DATA_AND_MODEL_HEALTH.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(h[0])); w.writeheader(); w.writerows(h)
P = R / "outputs/persistence"; rows = []
for f in sorted(P.glob("run_*.json")):
    r = json.loads(f.read_text())
    for pop, d in r["populations"].items():
        base = {"run": r["label"], "population": pop, "N_legit": r["N_legit"], "K": r["K"], "status": d["status"], "eligible": d["eligible"]}
        if d["status"] == "ESTIMABLE":
            base.update({"repeat_n": d["repeat_n"], "observed_pct": round(100 * d["observed"], 3), "reference_mean_pct": round(100 * d["reference_mean"], 3),
                         "excess_pp": round(d["excess_pp"], 3), "ref_band95_desc_pct": f'[{100*d["reference_band_95_descriptive"][0]:.3f}, {100*d["reference_band_95_descriptive"][1]:.3f}]',
                         "observed_boot95_pct": f'[{100*d["observed_share_bootstrap95"][0]:.3f}, {100*d["observed_share_bootstrap95"][1]:.3f}]',
                         "n_ref_ge_obs": d["n_ref_ge_obs"], "p_mc_one_sided": round(d["p_mc_one_sided"], 6), "fp_events_in_population": d["fp_events_in_population"],
                         "recount_ok": (r["independent_recount"]["N_5_19"], r["independent_recount"]["repeat_5_19"]) == (r["populations"]["primary_5_19"]["eligible"], r["populations"]["primary_5_19"]["repeat_n"]) and r["independent_recount"]["K_equals"] and r["independent_recount"]["selected_all_legit"]})
        rows.append(base)
prim = [x for x in rows if x["population"] == "primary_5_19" and not x["run"].startswith("negative") and x["status"] == "ESTIMABLE"]
order = sorted(range(len(prim)), key=lambda i: prim[i]["p_mc_one_sided"]); m = len(prim); run_max = 0
for rank, i in enumerate(order):
    run_max = max(run_max, min(1.0, (m - rank) * prim[i]["p_mc_one_sided"])); prim[i]["holm_p_12"] = round(run_max, 6)
fields = sorted({k for x in rows for k in x}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
fields = ["run", "population", "status", "N_legit", "K", "eligible", "repeat_n", "observed_pct", "reference_mean_pct", "excess_pp", "ref_band95_desc_pct", "observed_boot95_pct", "n_ref_ge_obs", "p_mc_one_sided", "holm_p_12", "fp_events_in_population", "recount_ok"]
with open(R / "RUN_LEVEL_RESULTS.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
print(f"health rows {len(h)}; result rows {len(rows)}; primary runs {m}")
for x in prim: print(x["run"], x["eligible"], x["repeat_n"], x["observed_pct"], x["reference_mean_pct"], x["excess_pp"], x["p_mc_one_sided"], x["holm_p_12"], x["recount_ok"])
