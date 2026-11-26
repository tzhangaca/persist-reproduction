"""Synthetic FDH-shaped fixture (identical construction to Stage 7 tests). NOT FDH data."""
from __future__ import annotations

import pandas as pd


def synthetic_frame() -> pd.DataFrame:
    from fp_persistence.features import derive_common_temporal_features
    rows = []
    base = pd.Timestamp('2025-01-01')
    for day in range(100):
        for offset in range(8):
            eid = day * 8 + offset
            rows.append({'TRANSACTION_ID': eid,
                         'TX_DATETIME': base + pd.Timedelta(days=day, hours=offset * 3),
                         'CUSTOMER_ID': eid % 40,
                         'TX_AMOUNT': float(10 + eid % 17),
                         'TX_FRAUD': int(eid % 11 == 0)})
    f = pd.DataFrame(rows)
    return pd.concat([f, derive_common_temporal_features(f['TX_DATETIME'])], axis=1)
