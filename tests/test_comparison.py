"""Checks for verdicts, comparison tables, trade-off frames and insights."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bias_audit import audit_from_predictions
from src.comparison import (
    comparison_frame,
    comparison_table,
    generate_insights,
    threshold_check,
    tradeoff_frame,
    verdict,
)
from src.comparison import MitigationResult


@pytest.fixture()
def baseline_audit():
    # privileged group 'a' is accepted twice as often as 'b'
    y_true = [1, 1, 0, 0, 1, 1, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 1, 0]
    groups = ["a"] * 4 + ["b"] * 4
    return audit_from_predictions(y_true, y_pred, groups, "a", "group", "baseline")


@pytest.fixture()
def mitigated_audit():
    # the mitigated model is fairer and slightly less accurate
    y_true = [1, 1, 0, 0, 1, 1, 0, 0]
    y_pred = [1, 1, 0, 0, 1, 0, 1, 0]
    groups = ["a"] * 4 + ["b"] * 4
    return audit_from_predictions(y_true, y_pred, groups, "a", "group", "mitigated")


def test_verdict_directions():
    assert verdict("accuracy", 0.80, 0.85) == "improved"
    assert verdict("accuracy", 0.85, 0.80) == "worsened"
    assert verdict("accuracy", 0.80, 0.80) == "unchanged"
    # disparity metrics: smaller absolute value is better
    assert verdict("dpd", -0.30, -0.05) == "improved"
    assert verdict("eod", 0.10, 0.20) == "worsened"
    # DIR: closer to 1 is better, in both directions
    assert verdict("dir", 0.50, 0.90) == "improved"
    assert verdict("dir", 1.20, 0.95) == "improved"
    assert verdict("dir", 0.90, 0.60) == "worsened"


def test_verdict_handles_nan():
    assert verdict("dpd", float("nan"), 0.1) == "n/a"


def test_comparison_table_has_all_required_rows(baseline_audit, mitigated_audit):
    table = comparison_table(baseline_audit, mitigated_audit)
    metrics = set(table["key"])
    assert {"accuracy", "precision", "recall", "f1", "dpd", "dir", "eod", "eodds"} <= metrics
    acc_row = table.set_index("key").loc["accuracy"]
    assert acc_row["change"] == pytest.approx(acc_row["mitigated"] - acc_row["baseline"], abs=1e-4)


def test_comparison_frame_contains_deltas(baseline_audit, mitigated_audit):
    results = {
        "reweighing": MitigationResult(
            technique="reweighing",
            category="pre",
            bundle=SimpleNamespace(label="baseline + Reweighing"),
            audit=mitigated_audit,
        )
    }
    frame = comparison_frame(results, baseline_audit)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["technique"] == "reweighing"
    assert row["dpd_verdict"] in {"improved", "worsened", "unchanged", "n/a"}
    assert row["dpd_delta"] == pytest.approx(row["dpd"] - row["dpd_baseline"], abs=1e-3)


def test_tradeoff_frame_includes_baseline(baseline_audit, mitigated_audit):
    results = {
        "smote": MitigationResult(
            technique="smote",
            category="pre",
            bundle=SimpleNamespace(label="SMOTE"),
            audit=mitigated_audit,
        )
    }
    frame = tradeoff_frame(results, baseline_audit, "dpd")
    assert len(frame) == 2
    assert "baseline" in set(frame["technique"])
    assert frame["accuracy"].notna().all()


def test_insights_are_generated_from_numbers(baseline_audit, mitigated_audit):
    results = {
        "reweighing": MitigationResult(
            technique="reweighing",
            category="pre",
            bundle=SimpleNamespace(label="Reweighing"),
            audit=mitigated_audit,
        )
    }
    insights = generate_insights(results, baseline_audit, "dpd")
    assert len(insights) >= 2
    assert any("Reweighing" in text for text in insights)


def test_insights_without_results_ask_for_one(baseline_audit):
    insights = generate_insights({}, baseline_audit, "dpd")
    assert len(insights) == 1
    assert "No mitigation" in insights[0]


def test_threshold_check_respects_metric_direction(baseline_audit):
    # baseline DIR is 0.5 -> fails the 0.8 rule
    assert threshold_check(baseline_audit, "dir", 0.8) is False
    assert threshold_check(baseline_audit, "dpd", 0.5) is True


def test_audit_export_row_has_all_metrics(baseline_audit):
    row = baseline_audit.export_row()
    for key in ("accuracy", "dpd", "dir", "eod", "eodds", "dpd_status"):
        assert key in row


def test_audit_headline_mentions_flagged_metrics(baseline_audit):
    headline = baseline_audit.headline()
    assert "fairness metric" in headline
    assert "DPD" in headline or "DIR" in headline or "No large disparity" in headline
