"""One-time, provenance-gated generation of the frozen FDH confirmation artifact."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd

from .config import ConfigurationError, load_manifest

PREREGISTRATION_SHA256 = "63038e6e41cb26ecbdd831f1e720ced1426c075f6c6dd5dfe0c7d7e300a25c71"
GENERATOR_COMMIT = "81cf7d1714bb7b2f5b496407d9055d91dc68dc25"
GENERATOR_NOTEBOOK_SHA256 = "3906c03740e37ecf1606f548fa937a2e8664127f76a54edad43d1bd64e9a731b"
GENERATOR_PARAMETERS = {
    "n_customers": 5000,
    "n_terminals": 10000,
    "nb_days": 183,
    "start_date": "2018-04-01",
    "r": 5,
}
SOURCE_RNG_SCHEME = {
    "mode": "source_fixed_internal_rng_scheme",
    "customer_profile_numpy_seed": 0,
    "terminal_profile_numpy_seed": 1,
    "base_transactions": {
        "numpy_seed": "integer_CUSTOMER_ID",
        "python_random_seed": "integer_CUSTOMER_ID",
    },
    "fraud_scenarios": {
        "pandas_random_state": "simulated_day",
        "python_random_seed": "simulated_day_where_specified",
    },
    "external_top_level_seed": "not_applicable",
}
REQUIRED_FUNCTIONS = (
    "generate_customer_profiles_table",
    "generate_terminal_profiles_table",
    "get_list_terminals_within_radius",
    "generate_transactions_table",
    "generate_dataset",
    "add_frauds",
)
EXPECTED_SCHEMA = (
    "TRANSACTION_ID",
    "TX_DATETIME",
    "CUSTOMER_ID",
    "TERMINAL_ID",
    "TX_AMOUNT",
    "TX_TIME_SECONDS",
    "TX_TIME_DAYS",
    "TX_FRAUD",
    "TX_FRAUD_SCENARIO",
)
INTEGER_FIELDS = (
    "TRANSACTION_ID",
    "CUSTOMER_ID",
    "TERMINAL_ID",
    "TX_TIME_SECONDS",
    "TX_TIME_DAYS",
    "TX_FRAUD",
    "TX_FRAUD_SCENARIO",
)
SERIALIZATION_CONTRACT = {
    "encoding": "UTF-8",
    "index": False,
    "line_terminator": "\\n",
    "datetime_format": "%Y-%m-%d %H:%M:%S",
    "integer_fields": "base-10 integers without decimal suffix",
    "TX_AMOUNT": "fixed two-decimal source monetary precision",
    "locale_dependent_formatting": False,
}
PROHIBITED_METADATA_KEYS = {
    "fraud_count",
    "fraud_rate",
    "fraud_prevalence",
    "exposure_distribution",
    "5_19_count",
    "scenario_frequency",
}


class FDHGenerationError(ConfigurationError):
    """A one-time generation safety or integrity gate failed."""


def sha256_file(path: str | Path) -> str:
    """Hash exact file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(repository: str | Path) -> str:
    """Return the exact repository HEAD without changing checkout state."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(repository),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def verify_generation_prerequisites(
    *,
    preregistration_path: str | Path,
    repository_path: str | Path,
    notebook_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    metadata_path: str | Path,
    git_head_reader: Callable[[str | Path], str] = git_head,
) -> dict[str, Any]:
    """Enforce every frozen stop gate before authoritative code is loaded."""
    if sha256_file(preregistration_path) != PREREGISTRATION_SHA256:
        raise FDHGenerationError("Frozen preregistration SHA256 mismatch")
    if git_head_reader(repository_path) != GENERATOR_COMMIT:
        raise FDHGenerationError("Pinned FDH repository commit mismatch")
    if sha256_file(notebook_path) != GENERATOR_NOTEBOOK_SHA256:
        raise FDHGenerationError("Pinned FDH generator notebook SHA256 mismatch")
    manifest = load_manifest(manifest_path)
    generator = manifest.get("datasets", {}).get("fraud_detection_handbook", {}).get("generator", {})
    if generator.get("generator_parameters") != GENERATOR_PARAMETERS:
        raise FDHGenerationError("Frozen FDH generator parameters mismatch")
    if generator.get("generator_seed") != SOURCE_RNG_SCHEME:
        raise FDHGenerationError("Frozen FDH source RNG scheme mismatch")
    if generator.get("generated_data_hash") != "UNSET" or generator.get("generation_state") != "not_executed":
        raise FDHGenerationError("Manifest indicates FDH generation has already occurred")
    if Path(output_path).exists() or Path(metadata_path).exists():
        raise FDHGenerationError("Final FDH artifact or metadata already exists; refusing to overwrite")
    return manifest


def extract_authoritative_functions(notebook_path: str | Path) -> dict[str, Callable[..., Any]]:
    """Compile only the exact required top-level function definitions from notebook JSON."""
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    definitions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            module = ast.parse(source)
        except SyntaxError:
            continue
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in REQUIRED_FUNCTIONS:
                if node.name in definitions:
                    raise FDHGenerationError(f"Duplicate authoritative function definition: {node.name}")
                definitions[node.name] = node
    missing = set(REQUIRED_FUNCTIONS) - set(definitions)
    if missing:
        raise FDHGenerationError(f"Authoritative generator functions are missing: {sorted(missing)}")
    namespace: dict[str, Any] = {"np": np, "pd": pd, "random": random, "time": time}
    ordered_nodes = [definitions[name] for name in REQUIRED_FUNCTIONS]
    ast.fix_missing_locations(module := ast.Module(body=ordered_nodes, type_ignores=[]))
    exec(compile(module, str(notebook_path), "exec"), namespace)
    return {name: namespace[name] for name in REQUIRED_FUNCTIONS}


def validate_generated_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Apply structural checks and deterministic serialization dtypes without summaries."""
    if tuple(transactions.columns) != EXPECTED_SCHEMA:
        raise FDHGenerationError("Generated FDH schema or column order mismatch")
    serialized = transactions.copy()
    for field in INTEGER_FIELDS:
        try:
            numeric = pd.to_numeric(serialized[field], errors="raise")
        except (TypeError, ValueError) as error:
            raise FDHGenerationError(f"Generated FDH field is not parseable: {field}") from error
        if numeric.isna().any():
            raise FDHGenerationError(f"Generated FDH field is missing: {field}")
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise FDHGenerationError(f"Generated FDH field is not structurally integral: {field}")
        serialized[field] = numeric.astype("int64")
    if serialized["TRANSACTION_ID"].duplicated().any():
        raise FDHGenerationError("Generated TRANSACTION_ID is not unique")
    try:
        timestamps = pd.to_datetime(serialized["TX_DATETIME"], errors="raise")
        amounts = pd.to_numeric(serialized["TX_AMOUNT"], errors="raise")
    except (TypeError, ValueError) as error:
        raise FDHGenerationError("Generated timestamp or amount is not parseable") from error
    if timestamps.isna().any() or amounts.isna().any() or not np.isfinite(amounts.to_numpy(dtype=float)).all():
        raise FDHGenerationError("Generated timestamp or amount failed structural integrity")
    serialized["TX_DATETIME"] = timestamps
    serialized["TX_AMOUNT"] = amounts.astype(float)
    return serialized


def serialize_transactions(transactions: pd.DataFrame, destination: str | Path) -> None:
    """Write the exact deterministic CSV byte contract."""
    transactions.to_csv(
        destination,
        encoding="utf-8",
        index=False,
        lineterminator="\n",
        date_format="%Y-%m-%d %H:%M:%S",
        float_format="%.2f",
    )


def build_metadata(*, output_path: str | Path, output_sha256: str, generation_timestamp: str) -> dict[str, Any]:
    """Build provenance-only metadata with no outcome summaries."""
    metadata = {
        "generator_repository_commit": GENERATOR_COMMIT,
        "generator_notebook_sha256": GENERATOR_NOTEBOOK_SHA256,
        "generator_parameters": GENERATOR_PARAMETERS,
        "source_rng_scheme": SOURCE_RNG_SCHEME,
        "output_filename": Path(output_path).name,
        "output_sha256": output_sha256,
        "serialization_contract": SERIALIZATION_CONTRACT,
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "schema": list(EXPECTED_SCHEMA),
        "generation_timestamp": generation_timestamp,
    }
    if PROHIBITED_METADATA_KEYS.intersection(metadata):
        raise FDHGenerationError("Outcome summary key is prohibited in FDH metadata")
    return metadata


def write_metadata(metadata: dict[str, Any], destination: str | Path) -> None:
    """Serialize provenance metadata deterministically apart from its recorded timestamp."""
    Path(destination).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def generate_fdh_confirmation(
    *,
    preregistration_path: str | Path,
    repository_path: str | Path,
    notebook_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    metadata_path: str | Path,
    function_loader: Callable[[str | Path], dict[str, Callable[..., Any]]] = extract_authoritative_functions,
    git_head_reader: Callable[[str | Path], str] = git_head,
) -> dict[str, Any]:
    """Generate exactly once, validate, hash, and atomically finalize both artifacts."""
    verify_generation_prerequisites(
        preregistration_path=preregistration_path,
        repository_path=repository_path,
        notebook_path=notebook_path,
        manifest_path=manifest_path,
        output_path=output_path,
        metadata_path=metadata_path,
        git_head_reader=git_head_reader,
    )
    functions = function_loader(notebook_path)
    output = Path(output_path)
    metadata_output = Path(metadata_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_temporary: Path | None = None
    metadata_temporary: Path | None = None
    try:
        with redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            customers, terminals, transactions = functions["generate_dataset"](**GENERATOR_PARAMETERS)
            transactions = functions["add_frauds"](customers, terminals, transactions)
        serialized = validate_generated_transactions(transactions)
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=".fdh_confirmation.", suffix=".csv.tmp", dir=output.parent, delete=False,
        ) as handle:
            csv_temporary = Path(handle.name)
        serialize_transactions(serialized, csv_temporary)
        output_sha256 = sha256_file(csv_temporary)
        generation_timestamp = datetime.now(timezone.utc).isoformat()
        metadata = build_metadata(
            output_path=output,
            output_sha256=output_sha256,
            generation_timestamp=generation_timestamp,
        )
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=".fdh_confirmation_metadata.", suffix=".json.tmp",
            dir=output.parent, delete=False,
        ) as handle:
            metadata_temporary = Path(handle.name)
        write_metadata(metadata, metadata_temporary)
        os.replace(csv_temporary, output)
        csv_temporary = None
        os.replace(metadata_temporary, metadata_output)
        metadata_temporary = None
        return metadata
    finally:
        for temporary in (csv_temporary, metadata_temporary):
            if temporary is not None and temporary.exists():
                temporary.unlink()
