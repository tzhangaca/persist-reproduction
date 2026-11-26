#!/usr/bin/env python3
"""Check that the 20 Figure B means (extracted from the manuscript Table) equal the retained
Stage H/C simulation outputs (stage_c_vs_stage_h_comparison.csv, simulation_validation git
commit 532d6a9) at the table's 6-decimal precision. Read-only; no simulation is re-run."""
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ext = pd.read_csv(ROOT / "source_data" / "Figure_B_means_extracted_from_validation_table.csv")
sim = pd.read_csv(ROOT / "source_data" / "stage_c_vs_stage_h_comparison.csv")
sim = sim[sim["N_e"] == 627]
key = {"Stage_H_H0_CONTROL": "H0", "Stage_H_H1_OMITTED_CONTEXT": "H1", "Stage_C_sigma_0.0": "C0",
       "Stage_C_sigma_0.5": "C0.5", "Stage_C_sigma_1.0": "C1.0"}
print(ext.head(3).to_string())
def norm(m):
    m = str(m)
    if "H0" in m: return "H0"
    if "H1" in m: return "H1"
    for s in ("1.0", "0.5"):
        if s in m: return "C" + s
    return "C0"
bad = 0; n = 0
for r in ext.itertuples(index=False):
    k = norm(r.mechanism); row = sim[sim["source"].map(key) == k].iloc[0]
    v = float(row[f"mean_delta_{int(r.context_bins)}"]); n += 1
    if round(v, 6) != round(float(r.mean_excess_proportion), 6): bad += 1; print("MISMATCH", k, r.context_bins, v, r.mean_excess_proportion)
print(f"Figure B: {n} means checked, {bad} mismatches at 6 decimals")
sys.exit(1 if bad or n != 20 else 0)
