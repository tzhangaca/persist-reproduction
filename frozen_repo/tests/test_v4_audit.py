from pathlib import Path

import pytest

from fp_persistence.config import ConfigurationError
from fp_persistence.v4_audit import audit_v4_readiness


def test_v4_blind_audit_rejects_the_post_outcome_working_tree():
    with pytest.raises(ConfigurationError, match="scientific manifest changed"):
        audit_v4_readiness(Path(__file__).resolve().parents[1])
