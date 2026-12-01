"""End-to-end test of the CSV-upload path.

The Dataset Explorer page only wires widgets to these functions, so exercising
them here covers what "Upload CSV" actually does: parse the file, pick the
target/protected attribute, encode the label, split, train, audit and mitigate.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.bias_audit import audit_model
from src.data_loader import (
    encode_target,
    load_uploaded_csv,
    suggested_sensitive_columns,
)
from src.mitigation import apply_mitigation
from src.model_training import evaluate_bundle, train_baseline
from src.preprocessing import PrepConfig, split_dataset


def sample_csv() -> bytes:
    """Small synthetic-but-real file with a genuine male/female income gap."""
    rng = np.random.default_rng(7)
    n = 240
    sex = rng.choice(["Male", "Female"], size=n, p=[0.6, 0.4])
    department = rng.choice(["Engineering", "Sales", "Support"], size=n)
    hours = rng.integers(20, 60, size=n)
    age = rng.integers(22, 60, size=n)
    score = 0.05 * hours + np.where(sex == "Male", 0.9, 0.0) + rng.normal(0, 0.6, size=n)
    income = np.where(score > 2.2, ">50K", "<=50K")
    frame = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "department": department,
            "hours_per_week": hours,
            "income": income,
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


def test_upload_is_parsed_and_columns_are_offered() -> None:
    spec = load_uploaded_csv(io.BytesIO(sample_csv()))

    assert spec.key == "custom"
    assert spec.n_rows == 240
    assert spec.n_cols == 5
    # the page uses the last column as the default target
    assert spec.target == "income"
    assert set(spec.frame["income"].unique()) == {">50K", "<=50K"}

    candidates = suggested_sensitive_columns(spec.frame, spec.target)
    assert "sex" in candidates
    assert "department" in candidates


def test_upload_encoding_replaces_the_label_in_place() -> None:
    spec = load_uploaded_csv(io.BytesIO(sample_csv()))
    encoded = encode_target(spec.frame, "income", ">50K")

    assert encoded.shape == spec.frame.shape
    assert encoded.columns.tolist() == spec.frame.columns.tolist()
    assert set(encoded["income"].unique()) == {0, 1}
    assert int(encoded["income"].sum()) == int((spec.frame["income"] == ">50K").sum())


def test_upload_full_pipeline_trains_audits_and_mitigates() -> None:
    spec = load_uploaded_csv(io.BytesIO(sample_csv()))
    encoded = encode_target(spec.frame, "income", ">50K")

    prepared = split_dataset(
        encoded,
        "income",
        "sex",
        feature_columns=[c for c in encoded.columns if c != "income"],
        config=PrepConfig(random_state=0),
    )
    assert "sex" not in prepared.feature_columns
    assert prepared.n_test > 0

    bundle = train_baseline(prepared, "logistic_regression")
    metrics = evaluate_bundle(bundle, prepared)
    assert 0.5 <= metrics["accuracy"] <= 1.0
    assert metrics["confusion"] is not None

    audit = audit_model(bundle, prepared, "sex", "Male", dataset_label=spec.name)
    assert audit.metrics["dpd"] is not None
    assert audit.metrics["dir"] is not None
    assert len(audit.group_table) == 2

    mitigated, plan = apply_mitigation(
        "reweighing", prepared, "logistic_regression", privileged_value="Male"
    )
    assert plan is not None
    mitigated_audit = audit_model(mitigated, prepared, "sex", "Male")
    assert mitigated_audit.metrics["dpd"] is not None
    # reweighing should not make demographic parity dramatically worse
    assert abs(mitigated_audit.metrics["dpd"]) <= abs(audit.metrics["dpd"]) + 0.15


def test_upload_numeric_binary_target_is_accepted() -> None:
    frame = pd.DataFrame(
        {
            "score": [0.1, 0.4, 0.8, 0.9, 0.2, 0.6, 0.7, 0.3],
            "group": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "label": [0, 0, 1, 1, 0, 1, 1, 0],
        }
    )
    spec = load_uploaded_csv(io.BytesIO(frame.to_csv(index=False).encode("utf-8")))
    encoded = encode_target(spec.frame, "label", 1)

    assert set(encoded["label"].unique()) == {0, 1}
    prepared = split_dataset(encoded, "label", "group",
                             config=PrepConfig(test_size=0.25, random_state=0))
    assert prepared.n_train + prepared.n_test == len(encoded)
