"""
bias_audit.py
-------------
Turns raw fairness numbers into a readable audit.

The audit never declares a model "fair" or "unfair". It reports a
traffic-light status per metric, compares groups, and explains in plain
language what a disparity could mean — leaving the judgement to the person
reading it (fairness is context-dependent; see Ferrara 2024, §4 and §5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from src.fairness_metrics import (
    METRIC_INFO,
    FairnessReport,
    fairness_report,
    group_report,
)
from src.model_training import ModelBundle, evaluate_bundle


@dataclass
class BiasAudit:
    """Result of auditing one trained model on one sensitive attribute."""

    report: FairnessReport
    performance: Dict[str, object]
    sensitive_attribute: str
    privileged_value: str
    model_label: str
    dataset_label: str = ""
    insights: List[str] = field(default_factory=list)

    # -- conveniences ------------------------------------------------------- #
    @property
    def statuses(self) -> Dict[str, str]:
        return self.report.statuses

    @property
    def metrics(self) -> Dict[str, float]:
        return self.report.metric_values

    @property
    def group_table(self) -> pd.DataFrame:
        return self.report.groups

    @property
    def flagged(self) -> List[str]:
        return [k for k, v in self.statuses.items() if v in ("warn", "concern")]

    def headline(self) -> str:
        """One-line summary for the top of the audit page."""
        n_flag = len(self.flagged)
        if n_flag == 0:
            return "No large disparity detected by the four metrics on this split."
        names = ", ".join(METRIC_INFO[k]["short"] for k in self.flagged)
        return f"{n_flag} of 4 fairness metrics need review: {names}."

    def to_frame(self) -> pd.DataFrame:
        frame = self.report.to_frame()
        frame.insert(0, "sensitive_attribute", self.sensitive_attribute)
        frame.insert(1, "privileged_group", self.privileged_value)
        return frame

    def export_row(self) -> Dict[str, object]:
        row: Dict[str, object] = {
            "model": self.model_label,
            "dataset": self.dataset_label,
            "sensitive_attribute": self.sensitive_attribute,
            "privileged_group": self.privileged_value,
        }
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            value = self.performance.get(key)
            row[key] = None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 4)
        for key, value in self.metrics.items():
            row[key] = None if math.isnan(value) else round(value, 4)
        for key, status in self.statuses.items():
            row[f"{key}_status"] = status
        return row


# --------------------------------------------------------------------------- #
# Insight generation (all numbers come from the actual report)
# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_insights(audit: BiasAudit) -> List[str]:
    """Plain-language sentences derived from the computed metrics."""
    r = audit.report
    groups = r.groups
    priv = r.privileged_value
    out: List[str] = []

    if len(groups) >= 2:
        priv_row = groups.loc[groups["group"] == priv]
        if not priv_row.empty:
            priv_rate = float(priv_row["selection_rate"].iloc[0])
            others = groups.loc[groups["group"] != priv]
            if not others.empty:
                lowest = others.loc[others["selection_rate"].idxmin()]
                highest = others.loc[others["selection_rate"].idxmax()]
                out.append(
                    f"Positive predictions: '{priv}' {_pct(priv_rate)}, "
                    f"'{lowest['group']}' {_pct(float(lowest['selection_rate']))}, "
                    f"'{highest['group']}' {_pct(float(highest['selection_rate']))}."
                )
                if float(lowest["selection_rate"]) < priv_rate:
                    out.append(
                        f"'{lowest['group']}' is selected at "
                        f"{float(r.metric_values['dir']):.2f}x the rate of '{priv}' "
                        "(DIR). A ratio below 0.80 is the classic '80 % rule' flag."
                    )

    dpd = r.metric_values["dpd"]
    if not math.isnan(dpd):
        direction = "lower" if dpd < 0 else "higher"
        out.append(
            f"Demographic parity difference is {dpd:+.3f}: the model selects the "
            f"least-selected group {direction} than '{priv}'. "
            f"{METRIC_INFO['dpd']['fair_when']}."
        )

    eod = r.metric_values["eod"]
    if not math.isnan(eod) and abs(eod) > 0.05:
        better = "more" if eod < 0 else "less"
        out.append(
            f"Equal opportunity difference is {eod:+.3f}: among people who truly "
            f"belong to the positive class, the unprivileged group is found "
            f"{better} often than '{priv}' (true-positive-rate gap)."
        )

    eodds = r.metric_values["eodds"]
    if not math.isnan(eodds) and eodds > 0.10:
        out.append(
            f"Equalized odds difference reaches {eodds:.3f}, so either the "
            "true-positive or the false-positive rate differs notably between "
            "groups — one group is both missed and over-flagged more often."
        )

    # base rates explain a lot of the gap and should be stated explicitly
    if "base_rate" in groups.columns and len(groups) >= 2:
        br = groups["base_rate"].dropna()
        if len(br) and (br.max() - br.min()) > 0.10:
            out.append(
                f"The groups also differ in the data itself: the positive class is "
                f"{_pct(float(br.min()))}–{_pct(float(br.max()))} of each group "
                "(base rate). Some of the disparity is inherited from the data, not "
                "created by the model."
            )

    if not out:
        out.append("Not enough variation in the group metrics to describe a disparity.")
    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def audit_model(
    bundle: ModelBundle,
    prepared,
    sensitive_column: str,
    privileged_value,
    dataset_label: str = "",
    sensitive_test=None,
) -> BiasAudit:
    """Evaluate a model and audit it for one sensitive attribute.

    Any protected attribute carried through the split can be audited, not just
    the one the model was configured with (e.g. audit the same model by sex and
    by race).
    """
    if sensitive_test is None:
        if sensitive_column in getattr(prepared, "sensitive_all_test", pd.DataFrame()).columns:
            sensitive_test = prepared.sensitive_all_test[sensitive_column]
        else:
            sensitive_test = prepared.sensitive_test

    metrics = evaluate_bundle(bundle, prepared, sensitive=sensitive_test)
    report = fairness_report(
        y_true=prepared.y_test,
        y_pred=metrics["y_pred"],
        sensitive=sensitive_test,
        privileged_value=privileged_value,
        sensitive_name=sensitive_column,
    )
    audit = BiasAudit(
        report=report,
        performance=metrics,
        sensitive_attribute=sensitive_column,
        privileged_value=str(privileged_value),
        model_label=bundle.label,
        dataset_label=dataset_label,
    )
    audit.insights = build_insights(audit)
    return audit


def audit_from_predictions(
    y_true,
    y_pred,
    sensitive,
    privileged_value,
    sensitive_column: str = "sensitive attribute",
    model_label: str = "model",
) -> BiasAudit:
    """Audit directly from prediction arrays (used by tests and CSV workflows)."""
    report = fairness_report(y_true, y_pred, sensitive, privileged_value, sensitive_column)
    perf = {
        "accuracy": float(np.mean(np.asarray(y_true).astype(int) == np.asarray(y_pred).astype(int))),
        "positive_rate": float(np.mean(np.asarray(y_pred).astype(int))),
    }
    audit = BiasAudit(
        report=report,
        performance=perf,
        sensitive_attribute=sensitive_column,
        privileged_value=str(privileged_value),
        model_label=model_label,
    )
    audit.insights = build_insights(audit)
    return audit


def group_comparison_frame(
    y_true, y_pred, sensitive, privileged_value
) -> pd.DataFrame:
    """Per-group table with a 'gap vs privileged' column for every rate."""
    table = group_report(y_true, y_pred, sensitive)
    priv = table.loc[table["group"] == str(privileged_value)]
    if priv.empty:
        return table
    for col in ("selection_rate", "tpr", "fpr", "precision", "accuracy", "base_rate"):
        table[f"{col}_gap"] = (table[col] - float(priv[col].iloc[0])).round(4)
    return table
