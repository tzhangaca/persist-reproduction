#!/usr/bin/env bash
# Regenerate the manuscript tables and figures that are supported from saved aggregate data.
# Works in a temporary copy; nothing in the package is overwritten. Needs matplotlib 3.10.8
# (environment/requirements-figures.txt) for the byte-identical supplementary figure.
# Usage: bash repro/regenerate_manuscript_outputs.sh [python] [results.json]
set -euo pipefail
PY="${1:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="${2:-$HERE/expected/results.json}"
OUT="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1
sha() { "$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }

echo "== RQ2 seed-stability table and Supplementary Table S4 from $RESULTS"
"$PY" -B "$HERE/repro/tables_from_results.py" --results "$RESULTS" --out-dir "$OUT/tables"

echo "== robustness tables (expected: byte-identical)"
cp -R "$HERE/manuscript_outputs/robustness_tables" "$OUT/robustness"
(cd "$OUT/robustness" && "$PY" -B generate_robustness_tables.py >/dev/null)
for f in robustness_context_tables.tex robustness_raw_reference_table.tex robustness_validation_table.tex; do
  if cmp -s "$OUT/robustness/$f" "$HERE/manuscript_outputs/robustness_tables/published/$f"; then
    echo "BYTE_IDENTICAL $f"; else echo "DIFFERENT $f" >&2; exit 1; fi
done

echo "== figures"
cp -R "$HERE/manuscript_outputs/figure_scripts" "$OUT/figures"
(cd "$OUT/figures" && "$PY" -B scripts/plot_raw_unconditional_conditional.py >/dev/null)
a=$(sha "$OUT/figures/generated_figures/RAW_VS_UNCONDITIONAL_VS_CONDITIONAL.png")
b=$(sha "$HERE/manuscript_outputs/published_figures/FDH_Raw_Unconditional_Conditional.png")
[ "$a" = "$b" ] && echo "BYTE_IDENTICAL supplementary raw/unconditional/conditional figure (original plotting code)" \
               || echo "DIFFERENT supplementary figure bytes (redraw; not a byte-identical result)"
(cd "$OUT/figures" && "$PY" -B scripts/generate_all_figures.py >/dev/null && "$PY" -B scripts/verify_figure_B_against_simulation_outputs.py | tail -1)
(cd "$OUT/figures" && "$PY" -B -m unittest discover -s tests -v)
echo "Figures A-E: LABELLED REIMPLEMENTATIONS (original scripts not retained); value-level redraws, not byte-identical."
echo "Outputs: $OUT"
