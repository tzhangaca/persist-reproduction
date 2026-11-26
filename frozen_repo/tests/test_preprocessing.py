import pandas as pd

from fp_persistence.preprocessing import apply_training_preprocessor, fit_training_preprocessor


def test_preprocessing_is_fitted_only_on_training_and_is_immutable_for_later_partitions():
    training = pd.DataFrame(
        {"numeric": [1.0, 2.0, None], "category": ["a", "b", None], "constant": [7, 7, 7]}
    )
    state = fit_training_preprocessor(
        training,
        numeric_features=["numeric", "constant"],
        categorical_features=["category"],
    )
    assert state.active_features == ("numeric", "category")
    assert state.categorical_vocabulary == {"category": ("a", "b")}
    later = pd.DataFrame({"numeric": [3.0, None], "category": ["later", None]})
    transformed = apply_training_preprocessor(later, state)
    assert transformed["category"].tolist() == ["__UNKNOWN__", "__MISSING__"]
    assert state.categorical_vocabulary == {"category": ("a", "b")}


def test_validation_data_cannot_restore_training_zero_information_features():
    training = pd.DataFrame({"constant": [1, 1], "category": ["x", "y"]})
    state = fit_training_preprocessor(
        training,
        numeric_features=["constant"],
        categorical_features=["category"],
    )
    later = pd.DataFrame({"constant": [1, 2], "category": ["x", "y"]})
    assert apply_training_preprocessor(later, state).columns.tolist() == ["category"]
