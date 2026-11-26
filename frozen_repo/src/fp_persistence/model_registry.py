"""Frozen v4 cross-family RQ1 model registry and train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ConfigurationError
from .datasets.base import MISSING_TOKEN, UNKNOWN_TOKEN, apply_categorical_vocabulary, fit_training_categorical_vocabulary
from .features import active_training_features

V4_MODEL_SEEDS = (20260916, 101, 202, 303)
V4_RQ1_FAMILIES = ("LogisticRegression", "RandomForest", "LGBM-Base")
FAMILY_PERSISTENCE = "PERSISTENCE OBSERVED FOR THIS MODEL FAMILY"
FAMILY_INCONSISTENT = "INCONSISTENT ACROSS SEEDS"
FAMILY_NO_POSITIVE = "NO POSITIVE PERSISTENCE ACROSS SEEDS"
CROSS_FAMILY_OUTCOME_A = "OUTCOME A — PERSISTENCE ACROSS ALL THREE MODEL FAMILIES"
CROSS_FAMILY_OUTCOME_B = "OUTCOME B — TREE-FAMILY PATTERN"
CROSS_FAMILY_OUTCOME_C = "OUTCOME C — HETEROGENEOUS EVIDENCE"

LOGISTIC_PARAMS: dict[str, Any] = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "saga",
    "max_iter": 5000,
    "tol": 1e-4,
    "class_weight": None,
}
RANDOM_FOREST_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 20,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "bootstrap": True,
    "class_weight": None,
    "n_jobs": -1,
}
LGBM_BASE_PARAMS: dict[str, Any] = {
    "learning_rate": 0.07,
    "num_leaves": 31,
    "min_data_in_leaf": 80,
    "feature_fraction": 0.90,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
}
LGBM_SMALL_PARAMS: dict[str, Any] = {
    **LGBM_BASE_PARAMS,
    "num_leaves": 15,
    "min_data_in_leaf": 160,
}
LGBM_LARGE_PARAMS: dict[str, Any] = {
    **LGBM_BASE_PARAMS,
    "num_leaves": 63,
    "min_data_in_leaf": 40,
}
LGBM_CONFIGURATIONS = {
    "LGBM-Base": LGBM_BASE_PARAMS,
    "LGBM-Small": LGBM_SMALL_PARAMS,
    "LGBM-Large": LGBM_LARGE_PARAMS,
}

# These execution controls complete the validation-only early-stopping path
# without changing any frozen v3 capacity parameter.
LGBM_MAX_BOOSTING_ROUNDS = 1000
LGBM_EARLY_STOPPING_ROUNDS = 50


@dataclass(frozen=True)
class ModelRunSpec:
    family: str
    configuration: str
    seed: int
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class FamilyPersistenceSummary:
    family: str
    seed_estimates: tuple[tuple[int, float], ...]
    median: float
    minimum: float
    maximum: float
    classification: str


def build_rq1_model_registry() -> tuple[ModelRunSpec, ...]:
    """Return exactly three frozen families crossed with four frozen seeds."""
    parameters = {
        "LogisticRegression": LOGISTIC_PARAMS,
        "RandomForest": RANDOM_FOREST_PARAMS,
        "LGBM-Base": LGBM_BASE_PARAMS,
    }
    return tuple(
        ModelRunSpec(family, family, seed, dict(parameters[family], random_state=seed))
        for family in V4_RQ1_FAMILIES
        for seed in V4_MODEL_SEEDS
    )


def build_lgbm_rq2_registry() -> tuple[ModelRunSpec, ...]:
    """Return the unchanged v3 LightGBM-only RQ2 run universe."""
    return tuple(
        ModelRunSpec("LightGBM", configuration, seed, dict(parameters, random_state=seed))
        for configuration, parameters in LGBM_CONFIGURATIONS.items()
        for seed in V4_MODEL_SEEDS
    )


def summarize_family_persistence(family: str, seed_estimates: Mapping[int, float]) -> FamilyPersistenceSummary:
    """Apply the frozen descriptive all-four-seed family classification."""
    if tuple(seed_estimates) != V4_MODEL_SEEDS:
        raise ConfigurationError("Family summary requires all four frozen seeds in frozen order")
    values = tuple(float(seed_estimates[seed]) for seed in V4_MODEL_SEEDS)
    if not np.isfinite(values).all():
        raise ConfigurationError("Family persistence estimates must be finite")
    positive = tuple(value > 0 for value in values)
    if all(positive):
        classification = FAMILY_PERSISTENCE
    elif any(positive):
        classification = FAMILY_INCONSISTENT
    else:
        classification = FAMILY_NO_POSITIVE
    return FamilyPersistenceSummary(
        family=family,
        seed_estimates=tuple(zip(V4_MODEL_SEEDS, values)),
        median=float(median(values)),
        minimum=float(min(values)),
        maximum=float(max(values)),
        classification=classification,
    )


def classify_cross_family_outcome(summaries: Sequence[FamilyPersistenceSummary]) -> str:
    """Apply the three prespecified non-causal cross-family interpretation cases."""
    classifications = {summary.family: summary.classification for summary in summaries}
    if set(classifications) != set(V4_RQ1_FAMILIES):
        raise ConfigurationError("Cross-family interpretation requires exactly LR, RF, and LGBM-Base")
    persistent = {family for family, value in classifications.items() if value == FAMILY_PERSISTENCE}
    if persistent == set(V4_RQ1_FAMILIES):
        return CROSS_FAMILY_OUTCOME_A
    if {"RandomForest", "LGBM-Base"}.issubset(persistent) and "LogisticRegression" not in persistent:
        return CROSS_FAMILY_OUTCOME_B
    return CROSS_FAMILY_OUTCOME_C


class SparseTrainingPreprocessor:
    """Training-only median/scaling and canonical sparse one-hot preprocessing."""

    def __init__(self, *, scale_numeric: bool) -> None:
        self.scale_numeric = scale_numeric
        self.numeric_features: tuple[str, ...] = ()
        self.categorical_features: tuple[str, ...] = ()
        self.vocabularies: dict[str, tuple[str, ...]] = {}
        self.numeric_imputer = SimpleImputer(strategy="median")
        self.numeric_scaler = StandardScaler()
        self.one_hot: OneHotEncoder | None = None
        self.fitted = False

    def fit(
        self,
        training: pd.DataFrame,
        *,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str],
    ) -> "SparseTrainingPreprocessor":
        requested = tuple(numeric_features) + tuple(categorical_features)
        absent = [feature for feature in requested if feature not in training]
        if absent:
            raise ConfigurationError(f"Training preprocessing fields are absent: {absent}")
        active = set(active_training_features(training, requested))
        self.numeric_features = tuple(feature for feature in numeric_features if feature in active)
        self.categorical_features = tuple(feature for feature in categorical_features if feature in active)
        if not self.numeric_features and not self.categorical_features:
            raise ConfigurationError("No nonconstant training feature remains")
        if self.numeric_features:
            numeric = training.loc[:, self.numeric_features].apply(pd.to_numeric, errors="raise")
            imputed = self.numeric_imputer.fit_transform(numeric)
            if self.scale_numeric:
                self.numeric_scaler.fit(imputed)
        self.vocabularies = {
            feature: fit_training_categorical_vocabulary(training[feature])
            for feature in self.categorical_features
        }
        if self.categorical_features:
            categories = [list(self.vocabularies[feature]) + [MISSING_TOKEN, UNKNOWN_TOKEN] for feature in self.categorical_features]
            self.one_hot = OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=True, dtype=np.float64)
            self.one_hot.fit(self._canonical_categories(training))
        self.fitted = True
        return self

    def _canonical_categories(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                feature: apply_categorical_vocabulary(frame[feature], self.vocabularies[feature])
                for feature in self.categorical_features
            },
            index=frame.index,
        )

    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        if not self.fitted:
            raise ConfigurationError("Preprocessor must be fit on training data first")
        absent = [feature for feature in self.numeric_features + self.categorical_features if feature not in frame]
        if absent:
            raise ConfigurationError(f"Preprocessing fields are absent: {absent}")
        blocks: list[sparse.spmatrix] = []
        if self.numeric_features:
            numeric = frame.loc[:, self.numeric_features].apply(pd.to_numeric, errors="raise")
            imputed = self.numeric_imputer.transform(numeric)
            if self.scale_numeric:
                imputed = self.numeric_scaler.transform(imputed)
            blocks.append(sparse.csr_matrix(imputed))
        if self.categorical_features:
            assert self.one_hot is not None
            blocks.append(self.one_hot.transform(self._canonical_categories(frame)))
        return sparse.hstack(blocks, format="csr")


class LightGBMTrainingPreprocessor:
    """Training-only canonical categorical frames for LightGBM native handling."""

    def __init__(self) -> None:
        self.numeric_features: tuple[str, ...] = ()
        self.categorical_features: tuple[str, ...] = ()
        self.vocabularies: dict[str, tuple[str, ...]] = {}
        self.fitted = False

    def fit(
        self,
        training: pd.DataFrame,
        *,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str],
    ) -> "LightGBMTrainingPreprocessor":
        requested = tuple(numeric_features) + tuple(categorical_features)
        absent = [feature for feature in requested if feature not in training]
        if absent:
            raise ConfigurationError(f"Training preprocessing fields are absent: {absent}")
        active = set(active_training_features(training, requested))
        self.numeric_features = tuple(feature for feature in numeric_features if feature in active)
        self.categorical_features = tuple(feature for feature in categorical_features if feature in active)
        if not self.numeric_features and not self.categorical_features:
            raise ConfigurationError("No nonconstant training feature remains")
        self.vocabularies = {
            feature: fit_training_categorical_vocabulary(training[feature])
            for feature in self.categorical_features
        }
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise ConfigurationError("Preprocessor must be fit on training data first")
        output = pd.DataFrame(index=frame.index)
        for feature in self.numeric_features:
            output[feature] = pd.to_numeric(frame[feature], errors="raise")
        for feature in self.categorical_features:
            categories = list(self.vocabularies[feature]) + [MISSING_TOKEN, UNKNOWN_TOKEN]
            canonical = apply_categorical_vocabulary(frame[feature], self.vocabularies[feature])
            output[feature] = pd.Categorical(canonical, categories=categories)
        return output.loc[:, list(self.numeric_features + self.categorical_features)]


@dataclass
class FittedBinaryModel:
    spec: ModelRunSpec
    estimator: Any
    preprocessor: SparseTrainingPreprocessor | LightGBMTrainingPreprocessor

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(frame)
        return np.asarray(self.estimator.predict_proba(transformed)[:, 1], dtype=float)


def fit_binary_model(
    spec: ModelRunSpec,
    training: pd.DataFrame,
    training_labels: pd.Series,
    validation: pd.DataFrame,
    validation_labels: pd.Series,
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> FittedBinaryModel:
    """Fit one frozen model; only LightGBM may use validation for early stopping."""
    labels = pd.to_numeric(training_labels, errors="raise").astype(int)
    validation_y = pd.to_numeric(validation_labels, errors="raise").astype(int)
    if set(labels.unique()) != {0, 1}:
        raise ConfigurationError("Binary model training requires both training classes")
    if spec.family == "LogisticRegression":
        preprocessor = SparseTrainingPreprocessor(scale_numeric=True).fit(
            training, numeric_features=numeric_features, categorical_features=categorical_features,
        )
        estimator = LogisticRegression(**dict(spec.parameters))
        estimator.fit(preprocessor.transform(training), labels)
    elif spec.family == "RandomForest":
        preprocessor = SparseTrainingPreprocessor(scale_numeric=False).fit(
            training, numeric_features=numeric_features, categorical_features=categorical_features,
        )
        estimator = RandomForestClassifier(**dict(spec.parameters))
        estimator.fit(preprocessor.transform(training), labels)
    elif spec.family in {"LGBM-Base", "LightGBM"}:
        preprocessor = LightGBMTrainingPreprocessor().fit(
            training, numeric_features=numeric_features, categorical_features=categorical_features,
        )
        train_x = preprocessor.transform(training)
        validation_x = preprocessor.transform(validation)
        estimator = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=LGBM_MAX_BOOSTING_ROUNDS,
            verbosity=-1,
            **dict(spec.parameters),
        )
        estimator.fit(
            train_x,
            labels,
            eval_set=[(validation_x, validation_y)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    else:
        raise ConfigurationError(f"Unregistered model family: {spec.family}")
    return FittedBinaryModel(spec, estimator, preprocessor)
