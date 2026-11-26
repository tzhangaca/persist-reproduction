# Post-confirmatory RQ2 all-entity cluster-bootstrap sensitivity

Status: **frozen sensitivity specification; not yet authorized for full FDH execution**  
Date frozen: 2026-11-01  
Classification: post-confirmatory sensitivity, distinct from the historical fixed-audit-population RQ2 analysis

## Scientific target

For a fixed pair of already fitted model instances, let the audit entities be the empirical support of an entity superpopulation. A bootstrap replicate samples all 4,956 original audit entities with replacement and carries each sampled entity's complete legitimate-event history, fixed model-specific recorded false-positive decisions, and reconstructed resolved final-stratum assignments into a synthetic audit population. For model `m`, the replicate statistic is

`E_m* = 100 x (observed repeat-FP proportion_m* - exact conditional reference expectation_m*)`.

The paired target is `D* = E_left* - E_right*`, in percentage points. Its 90% percentile interval describes empirical entity-cluster resampling variability conditional on the fixed dataset support, fitted models, recorded decisions, audit dates, and context assignments. It is not the historical fixed-audit-population interval and is not model-refitting uncertainty.

## Immutable inputs

- Dataset and audit population are fixed to the FDH artifact with SHA-256 `4f04feb3195e896df50f5047020dfbc54592345ed3bf4f064f2e9d6ca2e6153e` and the 2018-08-31 through 2018-09-30 audit window.
- The draw universe is all 4,956 audit entities, including entities outside the primary 5--19 legitimate-exposure population.
- Primary eligibility is recomputed within every resample using inclusive exposure 5--19.
- Fitted models, scores, selected decisions, and final context assignments are fixed. There is no model refitting, rescoring, threshold estimation, or 2% top-K reselection inside a replicate.
- Each model therefore retains its recorded event-level flags, but its replicate stratum counts and eligible population can change through entity multiplicity.
- The historical thirty comparisons, order, direction, models, and seeds are unchanged. The order below is normative.

## Thirty comparisons and direction

Every difference is **left minus right**.

1. Base 20260916 - Base 101
2. Base 20260916 - Base 202
3. Base 20260916 - Base 303
4. Base 101 - Base 202
5. Base 101 - Base 303
6. Base 202 - Base 303
7. Small 20260916 - Small 101
8. Small 20260916 - Small 202
9. Small 20260916 - Small 303
10. Small 101 - Small 202
11. Small 101 - Small 303
12. Small 202 - Small 303
13. Large 20260916 - Large 101
14. Large 20260916 - Large 202
15. Large 20260916 - Large 303
16. Large 101 - Large 202
17. Large 101 - Large 303
18. Large 202 - Large 303
19. Base 20260916 - Small 20260916
20. Base 101 - Small 101
21. Base 202 - Small 202
22. Base 303 - Small 303
23. Base 20260916 - Large 20260916
24. Base 101 - Large 101
25. Base 202 - Large 202
26. Base 303 - Large 303
27. Small 20260916 - Large 20260916
28. Small 101 - Large 101
29. Small 202 - Large 202
30. Small 303 - Large 303

`Base`, `Small`, and `Large` mean LGBM-Base, LGBM-Small, and LGBM-Large. No performance-based selection or reordering is allowed.

## Resampling algorithm

1. Validate every FDH `CUSTOMER_ID` as a nonmissing integer and sort the 4,956 source identifiers in ascending integer order. Mixed, nonintegral, missing, or duplicate source identifiers are fatal. Persist that ordered vector and its hash; dataframe row order is never a fallback.
2. Initialize NumPy `Generator(PCG64(2026091602))` in the frozen runtime.
3. Generate exactly `B=2,000` vectors of length 4,956 by sampling integer positions uniformly with replacement. Persist the integer draw matrix, RNG/runtime metadata, and SHA-256. One draw matrix is shared by all twelve model instances and all thirty pairs.
4. For each sampled position `(b,j)`, copy the source entity's complete legitimate-event history. Assign bootstrap entity ID `(b,j,source_entity_id)` and bootstrap event ID `(b,j,source_event_id)`. Source IDs remain separate provenance fields. Current row order must never influence the draws or identities.
5. Apply the same sampled instances to left and right models. Preserve each model's original recorded event flags and every event's original resolved final stratum.
6. Recompute legitimate exposure for every bootstrap entity instance. Mark primary eligibility iff exposure is in `[5,19]`. Ineligible instances remain in the stratum totals and flag totals but not the persistence denominator.
7. For each model and final stratum `s`, recompute `M_s*` (legitimate events) and `K_ms*` (that model's recorded flagged events).
8. For each eligible instance `i`, compute its exact conditional probability of at least two flags. Within stratum `s`, `X_is ~ Hypergeometric(M_s*, K_ms*, n_is*)`; strata are conditionally independent. Thus `P(T_i>=2)=1-P(T_i=0)-P(T_i=1)`, evaluated analytically from the hypergeometric mass functions, and the reference expectation is the mean of these probabilities over eligible instances.
9. Compute the model-specific observed repeat proportion and excess in percentage points, then the left-minus-right paired excess difference.
10. After all 2,000 complete paired values are available, calculate the interval as NumPy's linear empirical quantiles at probabilities `[0.05,0.95]`. No interpolation convention may be substituted.

The count `B=2,000` and seed `2026091602` preserve the frozen historical bootstrap budget and RNG seed, allow exact paired reuse across all comparisons, and avoid introducing a result-driven replicate count. With a percentile tail probability of 0.05, the empirical tail-count Monte Carlo scale is approximately `sqrt(2000*0.05*0.95)=9.75` order-statistic counts (about 0.49 percentage points in cumulative probability). This is a practical computation/precision compromise, not proof that endpoint Monte Carlo error is negligible.

## Reference calculation and edge cases

- **Different references:** left and right `K_s*` are computed separately. Never reuse one model's reference for the other.
- **No inner Monte Carlo:** analytical hypergeometric probabilities replace permutation simulation in every bootstrap replicate.
- **Zero flag stratum (`K_s*=0`):** its contribution is deterministically zero flags.
- **All-flag stratum (`K_s*=M_s*`):** its contribution is deterministically the entity's opportunity count in that stratum.
- **Empty stratum:** absent strata are not represented; `M_s*=0` with positive `K_s*` is invalid.
- **Duplicated entities:** each sampled occurrence is an independent bootstrap instance for denominators and recurrence; its full history is copied. Composite bootstrap IDs prevent collisions.
- **Duplicated events:** event content may repeat because an entity is sampled repeatedly, but composite bootstrap event IDs must be unique. The source event ID is never overwritten.
- **Empty eligible population:** both model statistics and their difference are `NOT_ESTIMABLE` for that replicate. It is not zero and is not dropped. If any of the 2,000 paired replicates is `NOT_ESTIMABLE`, the comparison receives status `NOT_ESTIMABLE_BOOTSTRAP`, no percentile interval, and no equivalence classification.
- **Missing/nonfinite quantity:** a malformed input or nonfinite completed statistic is a technical failure. Stop that comparison, preserve diagnostics, and do not serialize it as `NOT_ESTIMABLE` or zero.
- **Paired population:** because eligibility depends only on legitimate exposure and the draw is shared, the eligible instance set must be identical for left and right; disagreement is a validation failure.
- **Ties:** there is no score ranking or top-K selection in this sensitivity. Entity ordering and draw assignment are deterministic. Equivalence decisions use strict interval containment; equality with either boundary is not equivalence.

## Equivalence reporting

The historical primary margin remains `+/-0.82` percentage points. Prespecified historical sensitivities remain `+/-0.50`, `+/-0.75`, and `+/-1.00` percentage points. For margin `delta`, equivalence is `lower > -delta AND upper < delta`. The full-precision interval is used; rounded displays never determine status.

These margins, the original classifications, and the original corrected fixed-reference analysis remain historical records. This new entity-superpopulation sensitivity is reported side-by-side with a distinct method/status field and must not overwrite, relabel, or retroactively validate the historical analysis.

## Relationship to the fixed-reference correction

For a fixed audit population, the corrected left-minus-right excess difference equals

`D_excess = D_observed + 100 x (R_right - R_left)`.

The regression fixture verifies this identity. In the present sensitivity, `R_left*` and `R_right*` change with each entity resample because `M_s*`, `K_s*`, eligibility, and entity opportunities are recomputed. A single constant translation of the historical bootstrap vector is therefore not this sensitivity method.

## Required execution artifacts

Before any result is interpreted, preserve: input hashes; ordered entity vector; draw matrix; complete model/event flag and context hashes; per-replicate eligible counts, observed proportions, references, excesses, and paired differences; interval inputs; software/runtime metadata; comparison registry; status/error diagnostics; and output hashes. An optimized sufficient-statistic implementation is allowed only after elementwise validation against full-history materialization on deterministic fixtures and a resource benchmark.

## Scope limitations

The target is an empirical entity-superpopulation sensitivity conditional on the observed source entities. It does not capture model-refitting uncertainty, feature/preprocessing uncertainty, score or top-K reselection, future population drift, alternative context construction, or new data collection. It is post-confirmatory and must not be described as preregistered.
