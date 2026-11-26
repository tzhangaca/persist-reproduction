#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${1:-python}"
OUT="${2:-$(mktemp -d)/figures}"
OUT="$("$PY" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$OUT")"
case "$OUT/" in "$HERE/"*) echo 'Output must be outside the package' >&2; exit 2;; esac
[[ ! -e "$OUT" ]] || { echo 'Output must not exist' >&2; exit 2; }
cp -R "$HERE/manuscript_outputs/figure_scripts" "$OUT"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
cd "$OUT"
"$PY" -B scripts/extract_table_B.py
"$PY" -B scripts/generate_all_figures.py
"$PY" -B scripts/plot_raw_unconditional_conditional.py
"$PY" -B scripts/verify_figure_B_against_simulation_outputs.py
"$PY" -B -m unittest discover -s tests -v
printf 'Outputs: %s\n' "$OUT"
