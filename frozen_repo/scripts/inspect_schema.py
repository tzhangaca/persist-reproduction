#!/usr/bin/env python3
"""Header-first, outcome-blind schema inspection for later use."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ALIASES = {
    "entity_id": {"customer_id", "user", "user_id", "card", "card_id", "cc_num"},
    "timestamp": {"timestamp", "datetime", "trans_date_trans_time", "date", "time"},
    "label": {"is_fraud", "is fraudulent?", "fraud", "label", "tx_fraud"},
    "amount": {"amount", "amt", "tx_amount"},
    "transaction_id": {"transaction_id", "trans_num", "event_id", "tx_id"},
    "coarse_context": {"category", "mcc", "merchant_category", "product_category"},
}


def read_header(path: Path) -> tuple[list[str], str]:
    """Read only the first delimited record."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
    if not first:
        raise ValueError("Empty source")
    dialect = csv.Sniffer().sniff(first, delimiters=",\t;|")
    return next(csv.reader([first], dialect)), dialect.delimiter


def candidate_names(columns: list[str]) -> dict[str, list[str]]:
    """Return name-semantic candidates without selecting a mapping."""
    normalized = {column: re.sub(r"\s+", " ", column.strip().lower()) for column in columns}
    return {role: [column for column, name in normalized.items() if name in aliases] for role, aliases in ALIASES.items()}


def structural_types_excluding_label(path: Path, *, label_column: str, limit: int = 5) -> dict[str, list[str]]:
    """Inspect a tiny parsing sample while never retaining the label value."""
    if not 1 <= limit <= 20:
        raise ValueError("Sample limit must be 1..20")
    observed: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or label_column not in reader.fieldnames:
            raise ValueError("Explicit label column is absent")
        observed = {name: set() for name in reader.fieldnames if name != label_column}
        for row_number, row in enumerate(reader):
            if row_number >= limit:
                break
            for name in observed:
                value = row[name]
                kind = "empty" if value == "" else "text"
                if value:
                    try:
                        int(value)
                        kind = "integer"
                    except ValueError:
                        try:
                            float(value)
                            kind = "floating"
                        except ValueError:
                            pass
                observed[name].add(kind)
    return {name: sorted(kinds) for name, kinds in observed.items()}


def inspect_static(path: Path, *, environment: str, label_column: str | None = None, sample_types: bool = False) -> dict[str, Any]:
    """Inspect structural metadata without outcome summaries."""
    if environment not in ("sparkov", "ibm"):
        raise ValueError("Static inspection supports Sparkov and IBM only")
    columns, delimiter = read_header(path)
    candidates = candidate_names(columns)
    if label_column is not None:
        if label_column not in columns:
            raise ValueError("Explicit label column is absent")
        if label_column not in candidates["label"]:
            candidates["label"].append(label_column)
    result: dict[str, Any] = {
        "environment": environment, "path": str(path.resolve()), "columns": columns,
        "delimiter": repr(delimiter), "candidates": candidates,
        "label_values_inspected": False,
    }
    if label_column is not None:
        result["excluded_column"] = label_column
    if sample_types:
        if label_column is None:
            raise ValueError("Identify the label column before sampling non-label fields")
        result["non_label_types"] = structural_types_excluding_label(path, label_column=label_column)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=("sparkov", "ibm"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--label-column")
    parser.add_argument("--sample-non-label-types", action="store_true")
    args = parser.parse_args()
    print(json.dumps(inspect_static(args.data, environment=args.environment, label_column=args.label_column, sample_types=args.sample_non_label_types), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
