import importlib.util
from pathlib import Path


def load_verifier():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("hash_verifier", root / "scripts" / "verify_preregistration_hash.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_valid_hash_and_mismatch_hard_failure(tmp_path):
    verifier = load_verifier()
    assert verifier.verify() == verifier.EXPECTED
    bad = tmp_path / "changed.md"
    bad.write_text("changed", encoding="utf-8")
    try:
        verifier.verify(bad)
    except SystemExit as error:
        assert "mismatch" in str(error)
    else:
        raise AssertionError("Hash mismatch did not hard-fail")

