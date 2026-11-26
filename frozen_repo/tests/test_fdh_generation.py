import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

import fp_persistence.fdh_generation as generation


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frozen_fixture(tmp_path, monkeypatch):
    preregistration = tmp_path / "analysis_spec_frozen_v3.md"
    preregistration.write_text("frozen preregistration", encoding="utf-8")
    repository = tmp_path / "fraud-detection-handbook"
    repository.mkdir()
    notebook = repository / "SimulatedDataset.ipynb"
    notebook.write_text(json.dumps({"cells": []}), encoding="utf-8")
    manifest = tmp_path / "implementation_manifest.yaml"
    manifest.write_text(yaml.safe_dump({
        "datasets": {
            "fraud_detection_handbook": {
                "generator": {
                    "generator_parameters": generation.GENERATOR_PARAMETERS,
                    "generator_seed": generation.SOURCE_RNG_SCHEME,
                    "generated_data_hash": "UNSET",
                    "generation_state": "not_executed",
                }
            }
        }
    }), encoding="utf-8")
    output = tmp_path / "generated" / "fdh_confirmation.csv"
    metadata = tmp_path / "generated" / "fdh_confirmation_metadata.json"
    monkeypatch.setattr(generation, "PREREGISTRATION_SHA256", _sha256(preregistration))
    monkeypatch.setattr(generation, "GENERATOR_NOTEBOOK_SHA256", _sha256(notebook))
    return {
        "preregistration_path": preregistration,
        "repository_path": repository,
        "notebook_path": notebook,
        "manifest_path": manifest,
        "output_path": output,
        "metadata_path": metadata,
    }


def _verified_kwargs(paths):
    return paths | {"git_head_reader": lambda _: generation.GENERATOR_COMMIT}


def test_notebook_hash_mismatch_aborts(tmp_path, monkeypatch):
    paths = _frozen_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(generation, "GENERATOR_NOTEBOOK_SHA256", "0" * 64)
    with pytest.raises(generation.FDHGenerationError, match="notebook SHA256 mismatch"):
        generation.verify_generation_prerequisites(**_verified_kwargs(paths))


def test_git_commit_mismatch_aborts(tmp_path, monkeypatch):
    paths = _frozen_fixture(tmp_path, monkeypatch)
    with pytest.raises(generation.FDHGenerationError, match="commit mismatch"):
        generation.verify_generation_prerequisites(**(paths | {"git_head_reader": lambda _: "bad-commit"}))


def test_generator_config_mismatch_aborts(tmp_path, monkeypatch):
    paths = _frozen_fixture(tmp_path, monkeypatch)
    manifest = yaml.safe_load(paths["manifest_path"].read_text())
    manifest["datasets"]["fraud_detection_handbook"]["generator"]["generator_parameters"]["nb_days"] = 1
    paths["manifest_path"].write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with pytest.raises(generation.FDHGenerationError, match="parameters mismatch"):
        generation.verify_generation_prerequisites(**_verified_kwargs(paths))


def test_existing_final_artifact_aborts(tmp_path, monkeypatch):
    paths = _frozen_fixture(tmp_path, monkeypatch)
    paths["output_path"].parent.mkdir()
    paths["output_path"].write_text("existing", encoding="utf-8")
    with pytest.raises(generation.FDHGenerationError, match="refusing to overwrite"):
        generation.verify_generation_prerequisites(**_verified_kwargs(paths))


def _tiny_transactions():
    return pd.DataFrame({
        "TRANSACTION_ID": [0],
        "TX_DATETIME": pd.to_datetime(["2018-04-01 12:34:56"]),
        "CUSTOMER_ID": [2.0],
        "TERMINAL_ID": [7],
        "TX_AMOUNT": [10.2],
        "TX_TIME_SECONDS": [45296],
        "TX_TIME_DAYS": [0],
        "TX_FRAUD": [0],
        "TX_FRAUD_SCENARIO": [0],
    })


def test_deterministic_serialization_contract_and_exact_byte_hash(tmp_path):
    destination = tmp_path / "artifact.csv"
    serialized = generation.validate_generated_transactions(_tiny_transactions())
    generation.serialize_transactions(serialized, destination)
    expected = (
        "TRANSACTION_ID,TX_DATETIME,CUSTOMER_ID,TERMINAL_ID,TX_AMOUNT,TX_TIME_SECONDS,TX_TIME_DAYS,TX_FRAUD,TX_FRAUD_SCENARIO\n"
        "0,2018-04-01 12:34:56,2,7,10.20,45296,0,0,0\n"
    ).encode("utf-8")
    assert destination.read_bytes() == expected
    assert generation.sha256_file(destination) == hashlib.sha256(expected).hexdigest()


def test_metadata_contains_provenance_only_and_no_outcome_summaries():
    metadata = generation.build_metadata(
        output_path="fdh_confirmation.csv",
        output_sha256="a" * 64,
        generation_timestamp="2026-09-16T00:00:00+00:00",
    )
    serialized = json.dumps(metadata).lower()
    assert not generation.PROHIBITED_METADATA_KEYS.intersection(metadata)
    for prohibited in ("fraud_count", "fraud_rate", "fraud_prevalence", "exposure_distribution", "scenario_frequency"):
        assert prohibited not in serialized


def test_generation_suppresses_authoritative_fraud_prints(tmp_path, monkeypatch, capsys):
    paths = _frozen_fixture(tmp_path, monkeypatch)

    def generate_dataset(**parameters):
        assert parameters == generation.GENERATOR_PARAMETERS
        print("source timing output")
        return pd.DataFrame(), pd.DataFrame(), _tiny_transactions().drop(columns=["TX_FRAUD", "TX_FRAUD_SCENARIO"])

    def add_frauds(customers, terminals, transactions):
        print("Number of frauds from source demonstration output")
        result = transactions.copy()
        result["TX_FRAUD"] = 0
        result["TX_FRAUD_SCENARIO"] = 0
        return result

    metadata = generation.generate_fdh_confirmation(
        **_verified_kwargs(paths),
        function_loader=lambda _: {"generate_dataset": generate_dataset, "add_frauds": add_frauds},
    )
    assert capsys.readouterr().out == ""
    assert paths["output_path"].exists() and paths["metadata_path"].exists()
    assert metadata["output_sha256"] == generation.sha256_file(paths["output_path"])


def test_failed_generation_does_not_promote_temporary_output(tmp_path, monkeypatch):
    paths = _frozen_fixture(tmp_path, monkeypatch)

    def fail_generation(**parameters):
        raise RuntimeError("synthetic generator failure")

    with pytest.raises(RuntimeError, match="synthetic generator failure"):
        generation.generate_fdh_confirmation(
            **_verified_kwargs(paths),
            function_loader=lambda _: {"generate_dataset": fail_generation},
        )
    assert not paths["output_path"].exists()
    assert not paths["metadata_path"].exists()
    generated_directory = paths["output_path"].parent
    assert not generated_directory.exists() or not list(generated_directory.glob(".*.tmp"))
