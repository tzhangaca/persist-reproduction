from collections.abc import Sequence

import pandas as pd

from ..config import ConfigurationError
from .base import ManifestAdapter, validate_required_core_fields

SPARKOV_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


class SparkovAdapter(ManifestAdapter):
    """Manifest-gated Sparkov adapter scaffold."""

    environment = "sparkov"
    source_type = "static_dataset"


def combine_sparkov_sources(source_frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Combine source packages into one environment and apply frozen event ordering."""
    if not source_frames:
        raise ConfigurationError("At least one Sparkov source frame is required")
    combined = pd.concat([frame.copy() for frame in source_frames], ignore_index=True)
    if "" in combined.columns:
        combined = combined.drop(columns=[""])
    required = ["cc_num", "trans_date_trans_time", "is_fraud", "amt", "trans_num"]
    absent = [field for field in required if field not in combined.columns]
    if absent:
        raise ConfigurationError(f"Required Sparkov fields are absent: {absent}")
    try:
        combined["trans_date_trans_time"] = pd.to_datetime(
            combined["trans_date_trans_time"], format=SPARKOV_TIMESTAMP_FORMAT, errors="raise"
        )
        combined["amt"] = pd.to_numeric(combined["amt"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("Sparkov timestamp or amount parsing failed") from error
    combined["cc_num"] = combined["cc_num"].astype("string")
    combined["trans_num"] = combined["trans_num"].astype("string")
    validate_required_core_fields(combined, required_fields=required, transaction_id_field="trans_num")
    return combined.sort_values(["trans_date_trans_time", "trans_num"], kind="mergesort").reset_index(drop=True)
