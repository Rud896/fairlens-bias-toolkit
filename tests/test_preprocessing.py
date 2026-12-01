"""Checks for cleaning, encoding, splitting and leakage prevention."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    PrepConfig,
    build_preprocessor,
    clean_dataframe,
    imbalance_report,
    infer_feature_types,
    split_dataset,
)


@pytest.fixture()
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 35, 45, 55, 22, 33, 44, 66, 27, 38],
            "income_num": [1000.0, 2000.0, np.nan, 4000.0, 1500.0, 2500.0, 3500.0, 4500.0, 1200.0, 2800.0],
            "job": ["a", "b", "a", "c", "b", "a", "c", "b", "a", "c"],
            "sex": ["M", "F", "M", "F", "M", "M", "F", "F", "M", "F"],
            "target": [1, 0, 1, 0, 1, 1, 0, 0, 1, 0],
        }
    )


def test_clean_dataframe_removes_duplicates_and_missing_targets():
    frame = pd.DataFrame(
        {
            "x": [1, 1, 2, 3],
            "target": [1, 1, 0, np.nan],
        }
    )
    clean, stats, notes = clean_dataframe(frame, "target", [])
    assert len(clean) == 2
    assert stats["duplicates"] == 1
    assert stats["missing_target"] == 1
    assert notes


def test_infer_feature_types(frame):
    numeric, categorical = infer_feature_types(frame.drop(columns=["target"]))
    assert "age" in numeric and "income_num" in numeric
    assert "job" in categorical and "sex" in categorical


def test_split_is_stratified_and_sized(frame):
    prepared = split_dataset(
        frame, "target", "sex", feature_columns=[c for c in frame.columns if c != "target"],
        config=PrepConfig(test_size=0.4, random_state=7),
    )
    assert prepared.n_train + prepared.n_test == len(frame)
    assert prepared.n_test == pytest.approx(4, abs=1)
    # stratification keeps the positive share close in both halves
    assert abs(prepared.y_train.mean() - prepared.y_test.mean()) < 0.35


def test_sensitive_attribute_excluded_from_features(frame):
    prepared = split_dataset(
        frame, "target", "sex", feature_columns=[c for c in frame.columns if c != "target"],
        config=PrepConfig(test_size=0.3, random_state=1),
    )
    assert "sex" not in prepared.feature_columns
    assert "sex" not in prepared.X_train.columns
    assert "target" not in prepared.feature_columns
    assert set(prepared.sensitive_all_test.columns) >= {"sex"}


def test_sensitive_attribute_can_be_included_explicitly(frame):
    prepared = split_dataset(
        frame, "target", "sex", feature_columns=[c for c in frame.columns if c != "target"],
        config=PrepConfig(test_size=0.3, random_state=1, include_sensitive=True),
    )
    assert "sex" in prepared.feature_columns


def test_preprocessor_imputes_and_encodes(frame):
    prepared = split_dataset(
        frame, "target", "sex", feature_columns=["age", "income_num", "job"],
        config=PrepConfig(test_size=0.3, random_state=3),
    )
    pre = build_preprocessor(prepared.numeric_features, prepared.categorical_features)
    pipeline = Pipeline([("prep", pre)])
    matrix = pipeline.fit_transform(prepared.X_train)

    assert np.isfinite(matrix).all(), "median / most-frequent imputation must remove NaNs"
    assert matrix.shape[0] == prepared.n_train


def test_unknown_categories_do_not_crash(frame):
    prepared = split_dataset(
        frame, "target", "sex", feature_columns=["age", "job"],
        config=PrepConfig(test_size=0.3, random_state=5),
    )
    pre = build_preprocessor(prepared.numeric_features, prepared.categorical_features)
    pre.fit(prepared.X_train)

    unseen = pd.DataFrame({"age": [30], "job": ["zzz"]})
    matrix = pre.transform(unseen)
    assert matrix.shape[0] == 1


def test_same_seed_gives_same_split(frame):
    kwargs = dict(feature_columns=["age", "job"], config=PrepConfig(test_size=0.3, random_state=11))
    first = split_dataset(frame, "target", "sex", **kwargs)
    second = split_dataset(frame, "target", "sex", **kwargs)
    pd.testing.assert_frame_equal(first.X_train, second.X_train)


def test_invalid_config_rejected(frame):
    with pytest.raises(ValueError):
        split_dataset(frame, "target", "sex", ["age"], PrepConfig(test_size=0.95))
    with pytest.raises(ValueError):
        split_dataset(frame, "target", "sex", ["age"], PrepConfig(scaling="magic"))


def test_imbalance_report(frame):
    report = imbalance_report(pd.Series([1, 1, 0, 0, 0, 0]))
    assert report["counts"] == {0: 4, 1: 2}
    assert report["ratio"] == pytest.approx(2.0)
    assert report["imbalanced"] is True
