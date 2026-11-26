# False-Positive Persistence Audit

This independent repository implements the preregistered project *Beyond Transaction-Level Error Rates: Exposure-Adjusted Persistence of False Positives in Automated Payment Fraud Screening*.

Current pre-outcome state:

- the v3 preregistration is frozen and hash-verified;
- global scientific and implementation rules are frozen;
- confirmation-source provenance is frozen;
- confirmation schemas and blind execution readiness have been verified;
- outcome analysis has not started;
- Sparkov, IBM TabFormer, and the Fraud Detection Handbook environment are READY;
- v4 adds bounded LR/RF/Base-LightGBM RQ1 robustness without changing RQ2 or RQ3.

Only synthetic fixtures are used by the test suite. Real confirmation artifacts belong under `data/raw/`, whose contents are ignored except for placeholder files.

```bash
/opt/miniconda3/envs/fp_persistence/bin/python -m pytest -q
/opt/miniconda3/envs/fp_persistence/bin/python scripts/verify_preregistration_hash.py
/opt/miniconda3/envs/fp_persistence/bin/python scripts/validate_manifest.py
```

## Persistence audit API v0.1

`audit_persistence(...)` measures repeated false-positive concentration from an externally supplied binary flag stream. It does not choose a model threshold and does not hard-code the paper's retrospective 2% operating point.

```python
from fp_persistence import audit_persistence

result = audit_persistence(
    entity_ids=["a", "a", "b", "b", "c", "c"],
    false_positive_flags=[1, 1, 1, 0, 0, 0],
    strata=["day1"] * 6,
    exposure_min=2,
    exposure_max=2,
    permutation_replicates=1000,
    random_seed=7,
)
print(result.to_dict())
```

`fp_persistence.demo()` provides a tiny deterministic example.

Limitations: this API audits concentration in supplied false-positive flags. It does not establish that a model flag caused an authorization decline, account block, consumer harm, lost revenue, or attrition. Its null is only as defensible as the caller-supplied strata, and synthetic datasets do not establish real-world external validity.
