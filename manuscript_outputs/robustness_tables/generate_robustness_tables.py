"""Generate deterministic LaTeX tables from the retained robustness CSV files."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL = {
    "LogisticRegression": "LR",
    "RandomForest": "RF",
    "LGBM-Base": "LGBM-Base",
}
POPULATION = {
    "exposure_2_4": "2--4",
    "exposure_5_19": "5--19",
    "exposure_20_plus": "$\\geq20$",
}


def pct(value: float) -> str:
    return f"{100.0 * value:.3f}"


def signed(value: float) -> str:
    return f"{value:+.3f}"


def context_tables() -> str:
    context = pd.read_csv(ROOT / "FDH_CONTEXT_SENSITIVITY.csv")
    accounting = pd.read_csv(ROOT / "EXPOSURE_COHORT_ACCOUNTING.csv")
    alerts = accounting[["run_index", "population", "selected_fp_count"]]
    context = context.merge(alerts, on=["run_index", "population"], validate="many_to_one")
    pieces = []
    for population in ("exposure_2_4", "exposure_5_19", "exposure_20_plus"):
        rows = context.loc[context["population"].eq(population)].sort_values(
            ["run_index", "scheme"], kind="stable"
        )
        pieces.extend(
            [
                "\\begin{longtable}{lllrrrrrl}",
                "\\caption{Complete context-partition results for the "
                + POPULATION[population]
                + " exposure population. Observed and reference values and the interval are percentages; excess is in percentage points. Alerts count selected false-positive events within this exposure population.}\\label{tab:supp_context_"
                + population
                + "}\\\\",
                "\\toprule",
                "Model & Seed & Scheme & Alerts & Repeated & Obs. & Ref. & Excess & Ref. 95\\% \\\\",
                "\\midrule",
                "\\endfirsthead",
                "\\toprule",
                "Model & Seed & Scheme & Alerts & Repeated & Obs. & Ref. & Excess & Ref. 95\\% \\\\",
                "\\midrule",
                "\\endhead",
            ]
        )
        for row in rows.itertuples(index=False):
            pieces.append(
                f"{MODEL[row.family]} & {row.seed} & {row.scheme} & "
                f"{int(row.selected_fp_count)} & {int(row.repeated_fp_entity_count)} & "
                f"{pct(row.observed_repeat_fp_proportion)} & {pct(row.reference_expectation_mc)} & "
                f"{signed(row.excess_pp_mc)} & "
                f"[{pct(row.reference_interval_95_low)}, {pct(row.reference_interval_95_high)}] \\\\"
            )
        pieces.extend(["\\bottomrule", "\\end{longtable}", "\\clearpage", ""])
    return "\n".join(pieces)


def raw_reference_table() -> str:
    rows = pd.read_csv(ROOT / "RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.csv").sort_values(
        ["population", "run_index"], kind="stable"
    )
    pieces = [
        "\\begin{longtable}{llrrrrrr}",
        "\\caption{Complete raw, unconditional-reference, and frozen conditional-reference comparison. Observed and reference values are percentages; excess values are percentage points. All columns use the same event flags and exposure populations.}\\label{tab:supp_raw_reference}\\\\",
        "\\toprule",
        "Model & Seed & Exposure & Obs. & Uncond. ref. & Uncond. excess & Cond. ref. & Cond. excess \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "Model & Seed & Exposure & Obs. & Uncond. ref. & Uncond. excess & Cond. ref. & Cond. excess \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for row in rows.itertuples(index=False):
        pieces.append(
            f"{MODEL[row.family]} & {row.seed} & {POPULATION[row.population]} & "
            f"{pct(row.observed_repeat_fp_proportion)} & "
            f"{pct(row.unconditional_reference_expectation_mc)} & {signed(row.unconditional_excess_pp_mc)} & "
            f"{pct(row.conditional_reference_expectation)} & {signed(row.conditional_excess_pp)} \\\\"
        )
    pieces.extend(["\\bottomrule", "\\end{longtable}"])
    return "\n".join(pieces)


def validation_table() -> str:
    rows = pd.read_csv(ROOT / "VALIDATION_LOCKED_THRESHOLD_RECONCILIATION.csv").sort_values(
        "run_index", kind="stable"
    )
    pieces = [
        "\\begin{longtable}{llrrrrrrl}",
        "\\caption{Validation-locked threshold sensitivity in the 5--19 population. The validation threshold is applied unchanged to audit scores. Audit FP rate, observed, reference, and the interval are percentages; excess is in percentage points.}\\label{tab:supp_validation_locked}\\\\",
        "\\toprule",
        "Model & Seed & Val. $K$ & Audit FP & Audit rate & Obs. & Ref. & Excess & Ref. 95\\% \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "Model & Seed & Val. $K$ & Audit FP & Audit rate & Obs. & Ref. & Excess & Ref. 95\\% \\\\",
        "\\midrule",
        "\\endhead",
    ]
    for row in rows.itertuples(index=False):
        pieces.append(
            f"{MODEL[row.family]} & {row.seed} & {int(row.validation_exact_target_k)} & "
            f"{int(row.realized_audit_fp_count)} & {pct(row.realized_audit_fp_rate)} & "
            f"{pct(row.observed_repeat_fp_proportion)} & {pct(row.reference_expectation)} & "
            f"{signed(row.excess_pp)} & [{pct(row.interval_low)}, {pct(row.interval_high)}] \\\\"
        )
    pieces.extend(["\\bottomrule", "\\end{longtable}"])
    return "\n".join(pieces)


def main() -> None:
    outputs = {
        "robustness_context_tables.tex": context_tables(),
        "robustness_raw_reference_table.tex": raw_reference_table(),
        "robustness_validation_table.tex": validation_table(),
    }
    for filename, content in outputs.items():
        (ROOT / filename).write_text(content + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
