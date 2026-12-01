"""
mitigation.py
-------------
Three families of bias mitigation, all producing *real* predictions.

Pre-processing (changes the training data)
    * Reweighing                  – Kamiran & Calders (2012)
    * Random oversampling         – duplicate minority rows (imbalanced-learn)
    * Random undersampling        – drop majority rows (imbalanced-learn)
    * SMOTE                       – synthetic minority rows (imbalanced-learn)

In-processing (changes the training objective)
    * Exponentiated Gradient + Demographic Parity  – Agarwal et al. (2018)
    * Exponentiated Gradient + Equalized Odds

Post-processing (changes the decision threshold, model untouched)
    * ThresholdOptimizer (Fairlearn) with equalized-odds / demographic-parity
    * Group-aware threshold adjustment (transparent, hand-written fallback)

Every technique carries a short explanation, how it works, its limitations and
a recommended use case, because choosing a mitigation is a policy decision and
the user should be able to justify it.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.model_training import (
    ModelBundle,
    train_baseline,
    train_group_threshold,
    train_reduction,
    train_threshold_optimizer,
)
from src.preprocessing import PreparedData

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Technique catalogue (text shown in the UI)
# --------------------------------------------------------------------------- #
TECHNIQUES: Dict[str, Dict[str, str]] = {
    "reweighing": {
        "label": "Reweighing",
        "category": "pre",
        "explain": (
            "Some groups appear with the positive outcome far more often than their "
            "overall share would suggest. Reweighing assigns each training row a "
            "weight so that, after weighting, the sensitive attribute and the label "
            "become statistically independent."
        ),
        "how": (
            "w(a, y) = (n_a · n_y) / (n · n_ay) for each (group, label) cell, "
            "normalised to mean 1, then passed as sample_weight to the classifier."
        ),
        "limits": (
            "It equalises the *training* distribution, not the decisions. It cannot "
            "create information that is not in the data, and it only helps when the "
            "bias enters through label imbalance."
        ),
        "use_when": "You want a cheap, model-agnostic fix and must keep all rows.",
    },
    "random_over": {
        "label": "Random oversampling",
        "category": "pre",
        "explain": (
            "Duplicates random rows from under-represented (group, label) "
            "combinations in the training set until the classes are balanced."
        ),
        "how": "imbalanced-learn RandomOverSampler on the training split only.",
        "limits": (
            "Duplicates carry no new information and can cause overfitting; the test "
            "set is untouched, so the reported gains are not leakage."
        ),
        "use_when": "The minority class is small and you want the simplest fix.",
    },
    "random_under": {
        "label": "Random undersampling",
        "category": "pre",
        "explain": (
            "Removes random rows from the over-represented combinations so the "
            "training set becomes balanced."
        ),
        "how": "imbalanced-learn RandomUnderSampler on the training split only.",
        "limits": "Throws data away, which can hurt accuracy and stability on small data.",
        "use_when": "Training is slow and data is plentiful.",
    },
    "smote": {
        "label": "SMOTE",
        "category": "pre",
        "explain": (
            "Creates synthetic minority rows by interpolating between a minority row "
            "and its nearest minority neighbours."
        ),
        "how": "imbalanced-learn SMOTE (k = 5) applied after encoding, before the classifier.",
        "limits": (
            "Interpolation can invent unrealistic combinations (especially for "
            "one-hot encoded categories) and may amplify noise."
        ),
        "use_when": "The minority class is small and continuous features dominate.",
    },
    "exp_gradient_dp": {
        "label": "Exponentiated Gradient — Demographic Parity",
        "category": "in",
        "explain": (
            "Trains the model under an explicit fairness constraint: the average "
            "prediction must be (almost) the same for every sensitive group."
        ),
        "how": (
            "Fairlearn ExponentiatedGradient solves a sequence of weighted "
            "classification problems and returns a randomised mixture of predictors "
            "that satisfies P(Ŷ=1|A=a) ≈ P(Ŷ=1|A=b) within ε."
        ),
        "limits": (
            "Ignores correctness, so it can equalise acceptance rates at the cost of "
            "accuracy; the returned model is a mixture and is slower to train."
        ),
        "use_when": "Parity of decisions is a stated policy requirement.",
    },
    "exp_gradient_eo": {
        "label": "Exponentiated Gradient — Equalized Odds",
        "category": "in",
        "explain": (
            "Trains the model so that both true-positive and false-positive rates "
            "match across groups — the strictest common fairness constraint."
        ),
        "how": "Fairlearn ExponentiatedGradient with the EqualizedOdds constraint.",
        "limits": (
            "Often the largest accuracy cost, and impossible to satisfy exactly when "
            "group base rates differ a lot (Chouldechova, 2017)."
        ),
        "use_when": "Both missed positives and false alarms matter equally.",
    },
    "threshold_optimizer": {
        "label": "ThresholdOptimizer — Equalized Odds",
        "category": "post",
        "explain": (
            "Keeps the trained model and only moves the decision threshold per "
            "sensitive group, choosing thresholds that equalise TPR and FPR."
        ),
        "how": (
            "Fairlearn ThresholdOptimizer (prefit) picks group-specific thresholds "
            "by optimising balanced accuracy subject to the equalized-odds constraint."
        ),
        "limits": (
            "Needs the sensitive attribute at prediction time, which may be "
            "unacceptable or illegal in production; thresholds are estimated on data "
            "and can be noisy for small groups."
        ),
        "use_when": "The model is already deployed and cannot be retrained.",
    },
    "group_threshold": {
        "label": "Group-aware threshold adjustment (DP)",
        "category": "post",
        "explain": (
            "A transparent, hand-written post-processor: each group gets its own "
            "threshold so that every group is predicted positive at the privileged "
            "group's rate."
        ),
        "how": (
            "The privileged threshold is tuned on training data; every other group's "
            "threshold is the quantile of its scores that reproduces that selection "
            "rate (demographic-parity targeting)."
        ),
        "limits": (
            "Targets parity, so it can lower accuracy in groups whose scores are "
            "systematically different; still requires group labels at prediction time."
        ),
        "use_when": "You want an explainable threshold rule you can defend line by line.",
    },
}

CATEGORY_LABELS = {"pre": "Pre-processing", "in": "In-processing", "post": "Post-processing"}


def available_techniques(category: Optional[str] = None) -> List[str]:
    """Technique keys, optionally filtered by category."""
    return [k for k, v in TECHNIQUES.items() if category is None or v["category"] == category]


# --------------------------------------------------------------------------- #
# Pre-processing: reweighing
# --------------------------------------------------------------------------- #
def reweighing_weights(y, sensitive) -> np.ndarray:
    """Kamiran & Calders (2012) reweighing weights, normalised to mean 1.

    w(a, y) = (n_a * n_y) / (n * n_ay)
    """
    y = pd.Series(np.asarray(y).astype(int), name="y")
    a = pd.Series(np.asarray(sensitive).astype(str), name="a")
    if len(y) != len(a):
        raise ValueError("y and sensitive must have the same length.")
    if y.nunique() < 2:
        raise ValueError("Reweighing needs both classes present in the training data.")

    df = pd.DataFrame({"y": y, "a": a})
    n = len(df)
    n_a = df["a"].value_counts()
    n_y = df["y"].value_counts()
    n_ay = df.groupby(["a", "y"]).size()

    weights = df.apply(
        lambda r: (n_a[r["a"]] * n_y[r["y"]]) / (n * n_ay[(r["a"], r["y"])]),
        axis=1,
    )
    weights = weights.to_numpy(dtype=float)
    return weights / weights.mean()


@dataclass
class MitigationPlan:
    """How a technique will be applied to the prepared data."""

    technique: str
    prepared: PreparedData
    sample_weight: Optional[np.ndarray] = None
    description: str = ""


def make_plan(technique: str, prepared: PreparedData) -> MitigationPlan:
    """Prepare the training data / weights required by a pre-processing technique.

    In-processing and post-processing techniques do not modify the data, so the
    plan simply passes it through.
    """
    if technique not in TECHNIQUES:
        raise ValueError(f"Unknown technique '{technique}'.")

    category = TECHNIQUES[technique]["category"]

    if category != "pre":
        return MitigationPlan(technique, prepared, None, "no data change")

    if technique == "reweighing":
        weights = reweighing_weights(prepared.y_train, prepared.sensitive_train)
        return MitigationPlan(
            technique,
            prepared,
            weights,
            f"Sample weights computed for {len(weights)} training rows "
            f"(range {weights.min():.2f}–{weights.max():.2f}).",
        )

    # resampling techniques are applied inside the model pipeline
    modified = copy.copy(prepared)
    modified.config = copy.copy(prepared.config)
    modified.config.sampler = technique
    return MitigationPlan(
        technique,
        modified,
        None,
        f"{TECHNIQUES[technique]['label']} applied to the training split only.",
    )


# --------------------------------------------------------------------------- #
# Post-processing: group-aware thresholds
# --------------------------------------------------------------------------- #
@dataclass
class GroupThresholdOptimizer:
    """Equalise selection rates across groups with a per-group threshold.

    Deliberately simple and inspectable: one threshold per group, chosen so that
    each group is predicted positive at the privileged group's rate.
    """

    target_gap: float = 0.01
    thresholds_: Dict[str, float] = field(default_factory=dict)
    privileged_value: str = ""
    privileged_rate_: float = 0.0
    default_threshold_: float = 0.5
    target_rate_: float = 0.5

    def fit(self, proba, y, groups, privileged_value: str) -> "GroupThresholdOptimizer":
        """Choose one common selection rate r and a per-group threshold for it.

        Every group is predicted positive at rate ≈ r, which satisfies
        demographic parity exactly. r is chosen from a grid to maximise overall
        balanced accuracy, so the fairness fix costs as little performance as
        this simple post-processor can manage.
        """
        proba = np.asarray(proba, dtype=float).ravel()
        y = np.asarray(y).astype(int).ravel()
        groups = np.asarray(pd.Series(groups).astype(str))

        self.privileged_value = str(privileged_value)
        if not (groups == self.privileged_value).any():
            raise ValueError(f"Privileged group '{privileged_value}' not found.")

        best_rate, best_score = 0.5, -1.0
        for rate in np.linspace(0.05, 0.95, 37):
            preds = self._predict_at_rate(proba, groups, float(rate))
            score = _balanced_accuracy(y, preds)
            if score > best_score:
                best_rate, best_score = float(rate), score

        self.target_rate_ = best_rate
        self.thresholds_ = {
            str(g): float(np.quantile(proba[groups == g], 1.0 - best_rate))
            for g in np.unique(groups)
        }
        self.default_threshold_ = self.thresholds_.get(self.privileged_value, 0.5)
        self.privileged_rate_ = float(
            (proba[groups == self.privileged_value] >= self.default_threshold_).mean()
        )
        return self

    @staticmethod
    def _predict_at_rate(proba: np.ndarray, groups: np.ndarray, rate: float) -> np.ndarray:
        """Thresholds that make every group positive at roughly ``rate``."""
        out = np.zeros(len(proba), dtype=int)
        for g in np.unique(groups):
            mask = groups == g
            thr = float(np.quantile(proba[mask], 1.0 - rate))
            out[mask] = (proba[mask] >= thr).astype(int)
        return out

    def predict(self, proba, groups) -> np.ndarray:
        proba = np.asarray(proba, dtype=float).ravel()
        groups = np.asarray(pd.Series(groups).astype(str))
        out = np.zeros(len(proba), dtype=int)
        for g in np.unique(groups):
            mask = groups == g
            thr = self.thresholds_.get(str(g), self.default_threshold_)
            out[mask] = (proba[mask] >= thr).astype(int)
        return out

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "group": list(self.thresholds_.keys()),
                "decision threshold": [round(v, 4) for v in self.thresholds_.values()],
                "target selection rate": round(self.target_rate_, 4),
            }
        )


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """(TPR + TNR) / 2 for a binary prediction."""
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    return 0.5 * (tpr + tnr)


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def apply_mitigation(
    technique: str,
    prepared: PreparedData,
    model_key: str,
    model_params: Optional[Dict] = None,
    privileged_value=None,
    eps: float = 0.01,
) -> Tuple[ModelBundle, MitigationPlan]:
    """Train a mitigated model for *technique* and return it with its plan."""
    plan = make_plan(technique, prepared)
    category = TECHNIQUES[technique]["category"]

    if category == "pre":
        bundle = train_baseline(
            plan.prepared,
            model_key,
            model_params,
            sample_weight=plan.sample_weight,
            label_suffix=f" + {TECHNIQUES[technique]['label']}",
        )
        bundle.meta["mitigation"] = technique
        return bundle, plan

    if technique == "exp_gradient_dp":
        bundle = train_reduction(
            plan.prepared, model_key, model_params,
            constraint="demographic_parity", eps=eps,
        )
        bundle.meta["mitigation"] = technique
        return bundle, plan

    if technique == "exp_gradient_eo":
        bundle = train_reduction(
            plan.prepared, model_key, model_params,
            constraint="equalized_odds", eps=eps,
        )
        bundle.meta["mitigation"] = technique
        return bundle, plan

    if technique == "threshold_optimizer":
        bundle = train_threshold_optimizer(
            plan.prepared, model_key, model_params, constraint="equalized_odds"
        )
        bundle.meta["mitigation"] = technique
        return bundle, plan

    if technique == "group_threshold":
        bundle = train_group_threshold(
            plan.prepared, model_key, model_params, privileged_value=privileged_value
        )
        bundle.meta["mitigation"] = technique
        return bundle, plan

    raise ValueError(f"Technique '{technique}' is not implemented.")

