from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from fp_persistence.model_registry import (
    CROSS_FAMILY_OUTCOME_A,
    CROSS_FAMILY_OUTCOME_B,
    CROSS_FAMILY_OUTCOME_C,
    FAMILY_INCONSISTENT,
    FAMILY_NO_POSITIVE,
    FAMILY_PERSISTENCE,
    LOGISTIC_PARAMS,
    RANDOM_FOREST_PARAMS,
    SparseTrainingPreprocessor,
    V4_MODEL_SEEDS,
    V4_RQ1_FAMILIES,
    build_lgbm_rq2_registry,
    build_rq1_model_registry,
    classify_cross_family_outcome,
    fit_binary_model,
    summarize_family_persistence,
)


def synthetic_training_data():
    numeric = np.tile(np.arange(10, dtype=float), 8)
    category = np.tile(["a", "b", None, "a"], 20)
    labels = pd.Series(([0, 1] * 40), dtype=int)
    frame = pd.DataFrame({"numeric": numeric, "category": category})
    return frame.iloc[:60].copy(), labels.iloc[:60].copy(), frame.iloc[60:].copy(), labels.iloc[60:].copy()


def test_cross_family_registry_is_exact_and_rq2_remains_lightgbm_only():
    registry = build_rq1_model_registry()
    assert len(registry) == 12
    assert {spec.family for spec in registry} == set(V4_RQ1_FAMILIES)
    assert {spec.seed for spec in registry} == set(V4_MODEL_SEEDS)
    rq2 = build_lgbm_rq2_registry()
    assert len(rq2) == 12
    assert {spec.configuration for spec in rq2} == {"LGBM-Base", "LGBM-Small", "LGBM-Large"}
    assert {spec.family for spec in rq2} == {"LightGBM"}


def test_exact_lr_rf_configurations_match_v4_amendment():
    config = yaml.safe_load(Path("configs/v4_cross_family.yaml").read_text())
    models = config["rq1_cross_family"]["models"]
    assert models["LogisticRegression"] | {"random_state": "seed", "hyperparameter_search": False,
        "numeric_preprocessing": ["training_median_imputation", "training_standard_scaler"],
        "categorical_preprocessing": "training_vocabulary_sparse_one_hot_missing_unknown"} == models["LogisticRegression"]
    for key, value in LOGISTIC_PARAMS.items():
        assert models["LogisticRegression"][key] == value
    for key, value in RANDOM_FOREST_PARAMS.items():
        assert models["RandomForest"][key] == value


def test_sparse_preprocessing_is_training_only_handles_missing_and_unseen():
    training = pd.DataFrame({"numeric": [1.0, None, 3.0], "category": ["a", None, "b"]})
    later = pd.DataFrame({"numeric": [None, 9.0], "category": ["unseen", None]})
    preprocessor = SparseTrainingPreprocessor(scale_numeric=True).fit(
        training, numeric_features=["numeric"], categorical_features=["category"],
    )
    baseline_vocabulary = preprocessor.vocabularies["category"]
    transformed = preprocessor.transform(later)
    assert transformed.shape[0] == 2 and np.isfinite(transformed.data).all()
    assert baseline_vocabulary == ("a", "b")
    assert "unseen" not in preprocessor.vocabularies["category"]
    assert float(preprocessor.numeric_imputer.statistics_[0]) == 2.0


def test_high_cardinality_categorical_path_remains_sparse():
    size = 5_000
    training = pd.DataFrame({
        "numeric": np.arange(size, dtype=float),
        "category": [f"merchant-{index}" for index in range(size)],
    })
    preprocessor = SparseTrainingPreprocessor(scale_numeric=False).fit(
        training, numeric_features=["numeric"], categorical_features=["category"],
    )
    transformed = preprocessor.transform(training.iloc[:10])
    assert sparse.isspmatrix_csr(transformed)
    assert transformed.shape == (10, size + 3)
    assert transformed.nnz == 19  # one-hot per row plus nine nonzero numeric values


def test_lr_and_rf_seeded_fits_are_deterministic():
    training, training_y, validation, validation_y = synthetic_training_data()
    specs = {spec.family: spec for spec in build_rq1_model_registry() if spec.seed == 101}
    for family in ("LogisticRegression", "RandomForest"):
        first = fit_binary_model(
            specs[family], training, training_y, validation, validation_y,
            numeric_features=["numeric"], categorical_features=["category"],
        )
        second = fit_binary_model(
            specs[family], training, training_y, validation, validation_y,
            numeric_features=["numeric"], categorical_features=["category"],
        )
        assert np.allclose(
            first.predict_scores(validation), second.predict_scores(validation), rtol=1e-15, atol=1e-15,
        )


def test_family_summary_uses_all_four_signs_and_median_min_max():
    positive = summarize_family_persistence("x", dict(zip(V4_MODEL_SEEDS, [1.0, 2.0, 3.0, 4.0])))
    mixed = summarize_family_persistence("x", dict(zip(V4_MODEL_SEEDS, [1.0, 0.0, -1.0, 2.0])))
    nonpositive = summarize_family_persistence("x", dict(zip(V4_MODEL_SEEDS, [0.0, -1.0, -2.0, -3.0])))
    assert positive.classification == FAMILY_PERSISTENCE
    assert (positive.median, positive.minimum, positive.maximum) == (2.5, 1.0, 4.0)
    assert mixed.classification == FAMILY_INCONSISTENT
    assert nonpositive.classification == FAMILY_NO_POSITIVE


def test_cross_family_outcome_a_b_c_rules_are_exact_and_noncausal():
    persistent = summarize_family_persistence("LogisticRegression", dict(zip(V4_MODEL_SEEDS, [1, 1, 1, 1])))
    rf = summarize_family_persistence("RandomForest", dict(zip(V4_MODEL_SEEDS, [1, 1, 1, 1])))
    lgbm = summarize_family_persistence("LGBM-Base", dict(zip(V4_MODEL_SEEDS, [1, 1, 1, 1])))
    assert classify_cross_family_outcome([persistent, rf, lgbm]) == CROSS_FAMILY_OUTCOME_A
    lr_no = summarize_family_persistence("LogisticRegression", dict(zip(V4_MODEL_SEEDS, [0, 0, 0, 0])))
    assert classify_cross_family_outcome([lr_no, rf, lgbm]) == CROSS_FAMILY_OUTCOME_B
    rf_mixed = summarize_family_persistence("RandomForest", dict(zip(V4_MODEL_SEEDS, [1, 0, 1, 0])))
    assert classify_cross_family_outcome([persistent, rf_mixed, lgbm]) == CROSS_FAMILY_OUTCOME_C
