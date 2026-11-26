#!/usr/bin/env python3
"""Supplementary FDH figure: observed vs unconditional vs conditional (C2) reference.

PROVENANCE: the plotting block below is copied VERBATIM from the original generator
`Persistence_Last_Scientific_Reviewer_Closure_2026-10-30/run_supplemental_analysis.py`
(lines ~557-575; original output PNG SHA-256 b8364bdd...efeeb, identical to
`figures/FDH_Raw_Unconditional_Conditional.png` in the manuscript). Only the data loading is
changed: instead of recomputing the analysis from private FDH records, it reads the saved
output table `source_data/RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.csv` (SHA-256 08c2720c...ec7b)
that the same original run wrote immediately before plotting. No values are recomputed.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated_figures"
OUT.mkdir(parents=True, exist_ok=True)
POPULATIONS = {  # verbatim from the original generator
    "exposure_2_4": (2, 4),
    "exposure_5_19": (5, 19),
    "exposure_20_plus": (20, None),
}
raw_compare = pd.read_csv(ROOT / "source_data" / "RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.csv")

# ---- verbatim original plotting block ----
# A compact all-run plot: observed, unconditional reference, and frozen conditional reference.
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
for axis, population in zip(axes, POPULATIONS):
    sub = raw_compare[raw_compare["population"] == population].copy()
    x = np.arange(len(sub))
    axis.plot(x, 100 * sub["observed_repeat_fp_proportion"], "o-", label="Observed")
    axis.plot(x, 100 * sub["unconditional_reference_expectation_mc"], "s--", label="Unconditional ref.")
    axis.plot(x, 100 * sub["conditional_reference_expectation"], "^--", label="Conditional ref. (C2)")
    axis.set_title(population.replace("exposure_", "Exposure ").replace("_", "–"))
    axis.set_xlabel("Frozen run index")
    axis.set_ylabel("Repeat-FP entities (%)")
    axis.grid(alpha=0.25)
axes[0].legend(fontsize=8)
fig.suptitle("Observed recurrence versus full-universe unconditional and frozen conditional references")
fig.tight_layout()
fig.savefig(OUT / "RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.png", dpi=180)
plt.close(fig)
print("wrote", OUT / "RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.png")
