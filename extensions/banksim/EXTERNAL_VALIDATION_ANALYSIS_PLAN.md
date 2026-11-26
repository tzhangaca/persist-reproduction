# Post-confirmatory second-environment external-validation analysis plan

Frozen at: `2026-10-28T08:00:34Z`

Status: **frozen before any new BankSim model fit, score vector, selected-alert set, persistence estimate, permutation result, or discrimination metric was generated or inspected.** This is a dated post-confirmatory plan. It does not amend the OSF preregistration, the frozen v3 specification, the pre-outcome v4 amendment, FDH results, IBM/Sparkov records, the canonical Mendeley reconstruction, or any manuscript result.

## 1. Authoritative inputs and separation

- Scientific baseline: frozen v3 preregistration, SHA-256 `63038e6e41cb26ecbdd831f1e720ced1426c075f6c6dd5dfe0c7d7e300a25c71`.
- Bounded cross-family extension: pre-outcome v4 configuration at `configs/v4_cross_family.yaml`, model families and seeds only.
- Frozen implementation reference: research repository commit `775286696ce0523555a9c996d5f51843df78ff07`. Existing later implementation corrections remain disclosed; this plan does not rewrite historical outputs.
- New evidence root: a new versioned second-environment directory. Frozen evidence is read-only. No new file may be written into an original result, preregistration, manuscript, canonical Mendeley, public-software, or FDH directory.
- BankSim is synthetic and is evaluated only as a **post-confirmatory, day-level adapted external synthetic validation**. It is not a second preregistered confirmation and cannot establish real-world deployment validity.

## 2. Dataset gate and stopping rules

BankSim may proceed to model fitting only if all of the following are verified from the local original artifact:

1. Required fields are present: `step`, `customer`, `age`, `gender`, `zipcodeOri`, `merchant`, `zipMerchant`, `category`, `amount`, `fraud`.
2. `step` is nonmissing integer day index with sufficient chronology for final 31-day audit, preceding 31-day validation, and nonempty earlier training.
3. `customer` is nonmissing and is used unchanged as the recurring entity identifier.
4. `fraud` is strictly binary and training, validation, and audit each contain both outcome classes for the complete evaluation.
5. `amount` is numeric and nonmissing; all required core fields are parseable.
6. A deterministic source event ID can be assigned from the immutable source CSV record number, after verifying the source file hash and record count. It is used only for identity/tie breaking and is excluded from model inputs.
7. The final audit window contains at least one entity with 5--19 legitimate transactions. Counts in 2--4 and 20+ are retained regardless of size.
8. Day-level context strata and the residual fallback below cover every legitimate audit transaction and preserve each realized stratum-level false-positive count.
9. Every selected alert ID is a legitimate audit event, exact budget selection returns exactly K events, and label/time/identifier leakage checks pass.

Failure codes are recorded, never repaired silently: `MISSING_ARTIFACT`, `HASH_MISMATCH`, `SCHEMA_MISMATCH`, `CORE_FIELD_MISSING`, `LABEL_INVALID`, `TEMPORAL_SPAN_INSUFFICIENT`, `PARTITION_SINGLE_CLASS`, `ENTITY_ID_INVALID`, `EVENT_ID_INVALID`, `ZERO_PRIMARY_ENTITIES`, `CONTEXT_UNRESOLVED`, `MODEL_FAILURE`, `PREDICTION_NONFINITE`, `EXACT_BUDGET_FAILURE`, `REFERENCE_INVARIANT_FAILURE`, `METRIC_UNDEFINED`, and `INCOMPLETE_EXECUTION`. `METRIC_UNDEFINED` does not convert to zero. An incomplete run is not a scientific result.

Fraud Ecommerce is preflight-only. If the local raw artifact is absent, it receives `MISSING_ARTIFACT`. If `user_id` is effectively one transaction per person in the audit period or no 5--19 legitimate-exposure entities exist, it fails the scientific gate and no model is fit. `device_id` is never substituted for `user_id`.

## 3. Temporal population and estimands

For any eligible dataset, sort chronologically by source time and deterministic event ID. The audit comprises the final 31 consecutive available day values; validation comprises the immediately preceding 31; training comprises all earlier observations. For BankSim with verified steps `0..179`, these are training `0..117`, validation `118..148`, and audit `149..179`.

The audit false-positive population is legitimate audit transactions only (`fraud == 0`). Entity exposure is the number of legitimate audit transactions for that customer.

- Primary population: exposure 5--19 inclusive.
- Sensitivity populations: 2--4 inclusive and 20+.
- Repeat false positive: an eligible entity with at least two selected legitimate audit events.
- Observed persistence: repeated-FP entities divided by eligible entities.
- Reference expectation: mean repeated-FP proportion across the fixed-count context-conditioned allocations below.
- Excess persistence: observed minus reference expectation, reported in percentage points.
- Secondary: observed/expected ratio with explicit infinity/undefined semantics; excess repeated-FP entity count; descriptive 95% permutation reference interval.
- The permutation interval is a reference interval, not a confidence interval for excess and not a formal hypothesis test.

All entity denominators, legitimate transaction counts, per-exposure histograms, and the discreteness unit `100 / eligible_entity_count` percentage points are reported.

## 4. Exact operating point

For each model/seed, globally across **all legitimate audit transactions**, select exactly

`K = (N_legitimate + 25) // 50`,

the frozen nearest-integer-half-up implementation of 2.00%. Rank score descending and deterministic source event ID ascending. No threshold is tuned on audit labels beyond the preregistered retrospective legitimate-event budget definition. K is never calculated only within an exposure stratum.

## 5. BankSim model inputs and models

No feature choice will depend on a model result. The recurring entity `customer`, outcome `fraud`, event ID, and `step` are excluded from predictive inputs. The direct merchant identifier `merchant` is excluded analogously to direct merchant identifiers excluded by the frozen environments. Because BankSim supplies no real timestamp/calendar anchor, no hour, six-hour block, weekday, or month is fabricated.

Prespecified BankSim feature set:

- Numeric: `amount`.
- Categorical: `age`, `gender`, `zipcodeOri`, `zipMerchant`, `category`.

Categorical vocabularies, missing tokens, numeric median imputation, scaling, and zero-information omission are learned from training only. Unknown validation/audit categories map to the frozen unknown state. Entity and event identifiers are never model inputs.

Run exactly these cross-family configurations at seeds `20260916`, `101`, `202`, `303`:

- LogisticRegression: L2, C=1.0, saga, max_iter=5000, tol=0.0001, class_weight=None; training median imputation and standard scaling; training-only sparse one-hot encoding.
- RandomForest: n_estimators=300, max_depth=20, min_samples_leaf=5, max_features=sqrt, bootstrap=True, class_weight=None, random_state=seed; training median imputation and training-only sparse one-hot encoding. Parallel worker count is runtime metadata, not a scientific setting.
- LGBM-Base: learning_rate=0.07, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.90, bagging_fraction=0.85, bagging_freq=1, random_state=seed; maximum 1000 boosting rounds, validation-only binary-logloss early stopping of 50 rounds; training-only preprocessing.

No extra family, seed, hyperparameter search, result-based rerun, best-seed selection, or outcome-driven feature change is permitted. Every attempted run, including negative, zero, undefined, and failed runs, is reported.

## 6. Prespecified BankSim day-level null adaptation

Frozen v3 semantics preserved: training-legitimate empirical amount quintiles; comparable coarse event context when available; minimum non-final stratum support 20; disjoint residual fallback; realized false-positive count preserved inside each final stratum; stable entity-linked attributes not conditioned away.

Post-confirmatory data-availability adaptation: BankSim has integer day steps and no actual time of day. Remove `six_hour_block` from every hierarchy level. Do not create a pseudo-hour from record order or any other field. Treat each verified `step` as a distinct `calendar_day` label without assigning a fabricated civil date.

The complete hierarchy, fixed before model outcomes, is:

1. (`calendar_day`, `amount_bin`, `coarse_context`), where `coarse_context = category`;
2. (`calendar_day`, `amount_bin`);
3. (`calendar_day`).

At each non-final level, only unresolved rows in groups of at least 20 legitimate audit transactions are accepted. Remaining rows alone proceed to the next level, producing a disjoint residual partition. The final day level accepts all remaining rows. Amount-bin cutpoints are unique interior 20/40/60/80 percentiles from legitimate training amounts with infinite outer bounds. Missing `category` is the explicit `__MISSING__` state; unexpected missing core fields fail.

For each model/seed, run B=2000 allocations with NumPy `default_rng` seed `2026091601`. Within final strata, randomly permute the realized binary flag vector. The allocation must preserve total K and each final-stratum flag count exactly on every replicate. Quantiles are NumPy linear empirical quantiles at 0.025 and 0.975. Raw replicate statistics, stratum sizes/counts, fallback levels, and invariant checks are retained in the evidence directory.

## 7. Discrimination and diagnostics

Transaction-level audit PR-AUC and ROC-AUC are reported for every completed model/seed when both classes make the metric defined; otherwise record `METRIC_UNDEFINED`. They are separate from persistence. Also report raw selected-score threshold, threshold percentile in full audit scores and fraud scores when defined, legitimate-score q97.5/q98.0/q98.5 and width, exact legitimate ties at threshold, selected-event hash, score-vector hash, feature list, preprocessing state/provenance, model parameters, package versions, partition counts, fit/predict/reference runtimes, and model artifact hash.

No persistence sign or reference-endpoint crossing is a significance test. Family labels, if summarized, use only the frozen rule: all four excess values >0 = `persistence_observed`; a positive/nonpositive mixture = `inconsistent`; all four <=0 = `no_positive_persistence`.

## 8. Reporting and plotting

The primary table contains all 12 cross-family model/seed rows in fixed order: LogisticRegression, RandomForest, LGBM-Base; within family seeds 20260916, 101, 202, 303. Columns include completion/estimability, K, eligible entity count, observed, reference mean, descriptive 95% reference interval, excess pp, O/E, excess entity count, PR-AUC, ROC-AUC, alert hash, and failure code.

Sensitivity population results are reported for every completed run. Do not suppress reversals or negative results. Plots, if produced, show every seed without favorable selection, use reference intervals only as reference-distribution intervals, label BankSim as synthetic and day-level adapted, and avoid cross-environment PR-AUC comparison claims.

## 9. Gate decisions

- `GO`: BankSim passes the structural/scientific gate, all planned traceability/invariant checks pass, and all 12 runs complete or any failure is transparently bounded without undermining the claimed table.
- `CONDITIONAL`: preflight supports the estimand but day-only chronology/context or incomplete technical execution materially limits comparability; results may be supplementary only with explicit limitations.
- `NO-GO`: missing/invalid data, no primary eligible entities, irreconcilable context definition, leakage, failed invariants, or nonreproducible execution prevents a defensible second-environment analysis.

The final recommendation separately rates preflight quality, scientific evidence strength, reproducibility, commercial feasibility, and IEEE Access readiness.

## 10. Frozen versus adapted summary

Frozen/pre-outcome rules retained: final 31-day audit; preceding 31-day validation; earlier training; legitimate-event estimand; exposure 5--19 primary and 2--4/20+ sensitivities; repeat threshold >=2; exact global 2% budget and integer rounding; deterministic event-ID tie break; training-legitimate amount quintiles; support 20; residual context fallback; B=2000 and seed 2026091601; LR/RF/LGBM-Base families and four seeds; full unfavorable-result reporting; no formal RQ1 hypothesis test.

Post-confirmatory BankSim adaptations disclosed before outcomes: synthetic BankSim environment; step-based day labels; deletion (not imputation) of unavailable six-hour context; `category` as coarse context; BankSim-specific feature map and exclusions; source-record event ID; this external-validation label. These adaptations are not retroactively preregistered.
