import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("schema_tool", ROOT / "scripts" / "inspect_schema.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


def toy_file(tmp_path):
    path = tmp_path / "toy.csv"
    path.write_text(
        "transaction_id,customer_id,timestamp,amount,category,is_fraud\n"
        "t1,c1,2026-01-01T00:00:00,10,food,SECRET_OUTCOME_A\n"
        "t2,c2,2026-01-02T00:00:00,20,travel,SECRET_OUTCOME_B\n",
        encoding="utf-8",
    )
    return path


def test_header_only_never_outputs_label_values(tmp_path):
    result = TOOL.inspect_static(toy_file(tmp_path), environment="sparkov")
    rendered = json.dumps(result)
    assert result["columns"][-1] == "is_fraud"
    assert "SECRET_OUTCOME" not in rendered
    assert result["label_values_inspected"] is False


def test_structural_sample_excludes_label(tmp_path):
    result = TOOL.inspect_static(toy_file(tmp_path), environment="ibm", label_column="is_fraud", sample_types=True)
    assert result["excluded_column"] == "is_fraud"
    assert "is_fraud" not in result["non_label_types"]
    assert "SECRET_OUTCOME" not in json.dumps(result)


def test_explicit_spaced_label_is_reported_but_never_sampled(tmp_path):
    path = tmp_path / "ibm_toy.csv"
    path.write_text(
        "User,Card,Year,Month,Day,Time,Amount,MCC,Is Fraud?\n"
        "1,0,2020,1,2,12:00,$10.00,5411,SECRET_IBM_LABEL\n",
        encoding="utf-8",
    )
    result = TOOL.inspect_static(path, environment="ibm", label_column="Is Fraud?", sample_types=True)
    assert result["candidates"]["label"] == ["Is Fraud?"]
    assert result["excluded_column"] == "Is Fraud?"
    assert result["label_values_inspected"] is False
    assert "Is Fraud?" not in result["non_label_types"]
    assert "SECRET_IBM_LABEL" not in json.dumps(result)


def test_tool_has_no_summary_model_or_simulator_operations():
    source = (ROOT / "scripts" / "inspect_schema.py").read_text(encoding="utf-8").lower()
    for forbidden in (".value_counts(", ".describe(", ".groupby(", ".corr(", "lightgbm", "sklearn", "simulateddataset"):
        assert forbidden not in source
