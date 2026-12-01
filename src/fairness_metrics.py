"""
fairness_metrics.py
-------------------
Group-fairness metrics for binary classifiers.

All metrics are computed from *actual predictions* on the test split; there are
no hard-coded or simulated numbers anywhere in this file.

Definitions (a = unprivileged group, b = privileged group)
---------------------------------------------------------
Selection rate            P(Y_hat = 1 | A = g)
Demographic Parity Diff   DPD = P(Y_hat=1|A=a) - P(Y_hat=1|A=b)
Disparate Impact Ratio    DIR = P(Y_hat=1|A=a) / P(Y_hat=1|A=b)
Equal Opportunity Diff    EOD = TPR(a) - TPR(b)
Equalized Odds Diff       EOds = max(|TPR(a)-TPR(b)|, |FPR(a)-FPR(b)|)

Where the sensitive attribute has more than two categories, every non-privileged
category is compared with the privileged one and the report keeps the *worst*
(widest) disparity. That is the conservative choice recommended in practice:
an aggregate hides the group that is actually harmed.

Thresholds used for the traffic-light status are heuristics for a classroom
demo, not legal standards. The widely cited 80 % rule (DIR < 0.8) is reported
as a *flag for investigation*, never as proof of discrimination or compliance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Heuristic review bands (documented in the README and shown in the UI tooltips)
DPD_OK, DPD_WARN = 0.05, 0.10
EOD_OK, EOD_WARN = 0.05, 0.10
DIR_OK, DIR_WARN = 0.90, 0.80           # 0.80 == the "80 % rule"
EPS = 1e-12


# --------------------------------------------------------------------------- #
# Small numeric helpers
# --------------------------------------------------------------------------- #
def _safe_div(numerator: float, denominator: float) -> float:
    """Division that returns NaN instead of raising / dividing by zero."""
    if denominator is None or abs(denominator) < EPS:
        return float("nan")
    return numerator / denominator


def _as_binary(y) -> np.ndarray:
    return np.asarray(y).astype(int).ravel()


def selection_rate(y_pred, mask: Optional[np.ndarray] = None) -> float:
    """P(Y_hat = 1) overall, or inside ``mask``."""
    pred = _as_binary(y_pred)
    if mask is not None:
        pred = pred[mask]
    return float(pred.mean()) if pred.size else float("nan")


def confusion_counts(y_true, y_pred, mask: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Return TP, FP, TN, FN for a subgroup mask."""
    yt = _as_binary(y_true)
    yp = _as_binary(y_pred)
    if mask is not None:
        yt, yp = yt[mask], yp[mask]
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def true_positive_rate(y_true, y_pred, mask=None) -> float:
    c = confusion_counts(y_true, y_pred, mask)
    return _safe_div(c["tp"], c["tp"] + c["fn"])


def false_positive_rate(y_true, y_pred, mask=None) -> float:
    c = confusion_counts(y_true, y_pred, mask)
    return _safe_div(c["fp"], c["fp"] + c["tn"])


def accuracy_score_manual(y_true, y_pred, mask=None) -> float:
    yt, yp = _as_binary(y_true), _as_binary(y_pred)
    if mask is not None:
        yt, yp = yt[mask], yp[mask]
    return float((yt == yp).mean()) if yt.size else float("nan")


# --------------------------------------------------------------------------- #
# Group statistics
# --------------------------------------------------------------------------- #
def group_labels(sensitive) -> np.ndarray:
    """Sensitive attribute as a string array (NaN -> 'Unknown')."""
    return pd.Series(sensitive).astype(str).fillna("Unknown").to_numpy()


def group_report(y_true, y_pred, sensitive, positive_label_name: str = "positive") -> pd.DataFrame:
    """Per-group confusion breakdown — the core table of a fairness audit."""
    yt, yp = _as_binary(y_true), _as_binary(y_pred)
    groups = group_labels(sensitive)
    rows = []
    for group in sorted(pd.unique(groups)):
        mask = groups == group
        c = confusion_counts(yt, yp, mask)
        n = int(mask.sum())
        rows.append(
            {
                "group": group,
                "n": n,
                "share": round(n / len(groups), 4) if len(groups) else float("nan"),
                "positives_true": int((yt[mask] == 1).sum()),
                "base_rate": round(_safe_div((yt[mask] == 1).sum(), n), 4),
                "selection_rate": round(selection_rate(yp, mask), 4),
                "tpr": round(_safe_div(c["tp"], c["tp"] + c["fn"]), 4),
                "fpr": round(_safe_div(c["fp"], c["fp"] + c["tn"]), 4),
                "tnr": round(_safe_div(c["tn"], c["tn"] + c["fp"]), 4),
                "precision": round(_safe_div(c["tp"], c["tp"] + c["fp"]), 4),
                "recall": round(_safe_div(c["tp"], c["tp"] + c["fn"]), 4),
                "accuracy": round(accuracy_score_manual(yt, yp, mask), 4),
                "tp": c["tp"], "fp": c["fp"], "tn": c["tn"], "fn": c["fn"],
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Disparity metrics
# --------------------------------------------------------------------------- #
def demographic_parity_difference(y_pred, sensitive, privileged_value) -> float:
    """Signed DPD: rate(unprivileged) - rate(privileged).

    For a multi-category attribute the widest gap against the privileged group
    is returned (sign kept), so a large negative value means the unprivileged
    group is *favoured*.
    """
    groups = group_labels(sensitive)
    priv_mask = groups == str(privileged_value)
    if not priv_mask.any():
        raise ValueError(f"Privileged value '{privileged_value}' not found in the data.")
    priv_rate = selection_rate(y_pred, priv_mask)
    worst = 0.0
    found = False
    for group in pd.unique(groups):
        if str(group) == str(privileged_value):
            continue
        diff = selection_rate(y_pred, groups == group) - priv_rate
        if not math.isnan(diff):
            found = True
            if abs(diff) > abs(worst):
                worst = diff
    return float(worst) if found else float("nan")


def disparate_impact_ratio(y_pred, sensitive, privileged_value) -> float:
    """DIR = rate(unprivileged) / rate(privileged), minimum across groups."""
    groups = group_labels(sensitive)
    priv_mask = groups == str(privileged_value)
    if not priv_mask.any():
        raise ValueError(f"Privileged value '{privileged_value}' not found in the data.")
    priv_rate = selection_rate(y_pred, priv_mask)
    candidates: List[float] = []
    for group in pd.unique(groups):
        if str(group) == str(privileged_value):
            continue
        ratio = _safe_div(selection_rate(y_pred, groups == group), priv_rate)
        if not math.isnan(ratio):
            candidates.append(ratio)
    return float(min(candidates)) if candidates else float("nan")


def equal_opportunity_difference(y_true, y_pred, sensitive, privileged_value) -> float:
    """EOD = TPR(unprivileged) - TPR(privileged)."""
    groups = group_labels(sensitive)
    priv_mask = groups == str(privileged_value)
    if not priv_mask.any():
        raise ValueError(f"Privileged value '{privileged_value}' not found in the data.")
    priv_tpr = true_positive_rate(y_true, y_pred, priv_mask)
    worst = 0.0
    found = False
    for group in pd.unique(groups):
        if str(group) == str(privileged_value):
            continue
        diff = true_positive_rate(y_true, y_pred, groups == group) - priv_tpr
        if not math.isnan(diff):
            found = True
            if abs(diff) > abs(worst):
                worst = diff
    return float(worst) if found else float("nan")


def equalized_odds_difference(y_true, y_pred, sensitive, privileged_value) -> float:
    """EOds = max over groups of max(|dTPR|, |dFPR|) versus the privileged group."""
    groups = group_labels(sensitive)
    priv_mask = groups == str(privileged_value)
    if not priv_mask.any():
        raise ValueError(f"Privileged value '{privileged_value}' not found in the data.")
    priv_tpr = true_positive_rate(y_true, y_pred, priv_mask)
    priv_fpr = false_positive_rate(y_true, y_pred, priv_mask)
    worst = 0.0
    found = False
    for group in pd.unique(groups):
        if str(group) == str(privileged_value):
            continue
        mask = groups == group
        d_tpr = true_positive_rate(y_true, y_pred, mask) - priv_tpr
        d_fpr = false_positive_rate(y_true, y_pred, mask) - priv_fpr
        values = [abs(v) for v in (d_tpr, d_fpr) if not math.isnan(v)]
        if values:
            found = True
            worst = max(worst, max(values))
    return float(worst) if found else float("nan")


# --------------------------------------------------------------------------- #
# Traffic-light helpers
# --------------------------------------------------------------------------- #
def _judge(value: float, ok: float, warn: float, higher_is_better: bool = False) -> str:
    """Return 'ok' | 'warn' | 'concern' | 'unknown'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    v = abs(value)
    if higher_is_better:
        if v >= ok:
            return "ok"
        if v >= warn:
            return "warn"
        return "concern"
    if v <= ok:
        return "ok"
    if v <= warn:
        return "warn"
    return "concern"


METRIC_INFO: Dict[str, Dict[str, str]] = {
    "dpd": {
        "name": "Demographic Parity Difference",
        "short": "DPD",
        "formula": "DPD = P(Ŷ=1 | A=unprivileged) − P(Ŷ=1 | A=privileged)",
        "plain": (
            "Compares how often the model says 'yes' for each group. A value of 0 "
            "means both groups are accepted at the same rate. It ignores whether "
            "the prediction is correct, so it is a blunt but easy-to-explain measure."
        ),
        "fair_when": "≈ 0 (we flag |DPD| > 0.05)",
    },
    "dir": {
        "name": "Disparate Impact Ratio",
        "short": "DIR",
        "formula": "DIR = P(Ŷ=1 | A=unprivileged) / P(Ŷ=1 | A=privileged)",
        "plain": (
            "The unprivileged group's acceptance rate divided by the privileged "
            "group's rate. 1 means parity. Values below 0.8 trigger the '80 % rule' "
            "flag: the group is selected at less than 80 % of the reference rate."
        ),
        "fair_when": "≈ 1 (flagged when < 0.80)",
    },
    "eod": {
        "name": "Equal Opportunity Difference",
        "short": "EOD",
        "formula": "EOD = TPR(unprivileged) − TPR(privileged)",
        "plain": (
            "Among people who genuinely belong to the positive class, does the model "
            "find them equally often? TPR (recall) differences mean qualified people "
            "in one group are missed more often."
        ),
        "fair_when": "≈ 0 (we flag |EOD| > 0.05)",
    },
    "eodds": {
        "name": "Equalized Odds Difference",
        "short": "EOds",
        "formula": "EOds = max(|TPRᵃ − TPRᵇ|, |FPRᵃ − FPRᵇ|)",
        "plain": (
            "Requires both true-positive and false-positive rates to match across "
            "groups. Stricter than equal opportunity: it also penalises a group being "
            "wrongly flagged more often."
        ),
        "fair_when": "≈ 0 (we flag > 0.10)",
    },
}

# NOTE (methodological): Ferrara (2024, §5.1) describes 'equal opportunity' as
# equal TPR *and* FPR. That definition is equalized odds (Hardt et al., 2016);
# equal opportunity constrains TPR only. This toolkit implements both correctly
# and says so in the UI, because trusting the survey's wording would silently
# mislabel one metric as the other.


@dataclass
class FairnessReport:
    """Container for every fairness number produced for one model/prediction set."""

    metric_values: Dict[str, float]
    statuses: Dict[str, str]
    groups: pd.DataFrame
    privileged_value: str
    sensitive_name: str = "sensitive attribute"
    notes: List[str] = field(default_factory=list)

    @property
    def worst_metric(self) -> Optional[str]:
        """Metric that looks least fair (worst status, then largest |value|)."""
        order = {"concern": 0, "warn": 1, "ok": 2, "unknown": 3}
        ranked = sorted(
            self.metric_values.items(),
            key=lambda kv: (order.get(self.statuses.get(kv[0], "unknown"), 4),
                            -abs(kv[1]) if not math.isnan(kv[1]) else 0),
        )
        return ranked[0][0] if ranked else None

    @property
    def any_concern(self) -> bool:
        return any(s == "concern" for s in self.statuses.values())

    def to_frame(self) -> pd.DataFrame:
        """Flat table of the four headline metrics (exportable)."""
        rows = []
        for key, meta in METRIC_INFO.items():
            value = self.metric_values.get(key, float("nan"))
            rows.append(
                {
                    "metric": meta["name"],
                    "short": meta["short"],
                    "value": None if math.isnan(value) else round(value, 4),
                    "status": self.statuses.get(key, "unknown"),
                    "fair_when": meta["fair_when"],
                }
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, object]:
        return {
            "sensitive_attribute": self.sensitive_name,
            "privileged_group": self.privileged_value,
            "metrics": {k: (None if math.isnan(v) else round(v, 4))
                        for k, v in self.metric_values.items()},
            "status": dict(self.statuses),
            "notes": list(self.notes),
        }


def fairness_report(
    y_true,
    y_pred,
    sensitive,
    privileged_value,
    sensitive_name: str = "sensitive attribute",
) -> FairnessReport:
    """Compute all four disparities plus the per-group table.

    Parameters
    ----------
    y_true, y_pred : array-like of 0/1 labels
    sensitive : array-like sensitive attribute (any dtype)
    privileged_value : which category is treated as the reference (privileged) group
    """
    groups = group_labels(sensitive)
    if str(privileged_value) not in set(groups):
        raise ValueError(
            f"Privileged group '{privileged_value}' is not present in the sensitive "
            f"attribute. Available groups: {sorted(set(groups))}."
        )

    values = {
        "dpd": demographic_parity_difference(y_pred, groups, privileged_value),
        "dir": disparate_impact_ratio(y_pred, groups, privileged_value),
        "eod": equal_opportunity_difference(y_true, y_pred, groups, privileged_value),
        "eodds": equalized_odds_difference(y_true, y_pred, groups, privileged_value),
    }
    statuses = {
        "dpd": _judge(values["dpd"], DPD_OK, DPD_WARN),
        "dir": _judge(values["dir"], DIR_OK, DIR_WARN, higher_is_better=True),
        "eod": _judge(values["eod"], EOD_OK, EOD_WARN),
        "eodds": _judge(values["eodds"], EOD_OK, EOD_WARN),
    }

    notes: List[str] = []
    n_groups = len(pd.unique(groups))
    if n_groups > 2:
        notes.append(
            f"'{sensitive_name}' has {n_groups} groups. Each is compared with the "
            f"privileged group '{privileged_value}'; the widest gap is reported."
        )

    # A tiny group can produce an extreme rate and dominate the 'worst group'
    # aggregation. Say so explicitly instead of letting it pass silently.
    group_table = group_report(y_true, y_pred, groups)
    small = group_table.loc[group_table["n"] < 30, "group"].tolist()
    if small:
        notes.append(
            "Small groups (< 30 test rows): " + ", ".join(map(str, small))
            + ". Their rates are statistically unstable and can dominate the "
            "worst-group value; treat them as indicative only."
        )
    if math.isnan(values["dir"]):
        notes.append(
            "DIR is undefined because the privileged group received no positive "
            "predictions (division by zero)."
        )
    if values["dir"] < DIR_WARN:
        notes.append(
            "DIR below 0.80 is the classic '80 % rule' flag. Treat it as a signal to "
            "investigate, not as legal proof of discrimination."
        )

    return FairnessReport(
        metric_values=values,
        statuses=statuses,
        groups=group_table,
        privileged_value=str(privileged_value),
        sensitive_name=sensitive_name,
        notes=notes,
    )

