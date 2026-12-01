"""
model_training.py
-----------------
Baseline model training, evaluation and model persistence.

Two lightweight, CPU-only classifiers are supported (as required by the
project brief):

* Logistic Regression  — interpretable linear baseline, coefficients are
  readable as feature importances.
* Random Forest        — non-linear baseline, exposes Gini importances.

Every model is trained behind the *same* preprocessor + split, which is what
makes baseline-vs-mitigated comparisons scientifically meaningful.

The :class:`ModelBundle` wrapper gives all model types (plain sklearn pipeline,
Fairlearn ``ExponentiatedGradient``, Fairlearn ``ThresholdOptimizer``) a single
``predict(X, sensitive=...)`` interface, so pages never branch on model type.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import PreparedData, build_pipeline, build_preprocessor

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CATALOG: Dict[str, Dict[str, object]] = {
    "logistic_regression": {
        "label": "Logistic Regression",
        "blurb": "Fast, interpretable linear model. Coefficients act as feature importances.",
        "defaults": {"C": 1.0, "max_iter": 1000, "class_weight": None},
    },
    "random_forest": {
        "label": "Random Forest",
        "blurb": "Ensemble of decision trees. Captures non-linear patterns and interactions.",
        "defaults": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 5,
                     "class_weight": None},
    },
}

CLASS_WEIGHT_OPTIONS = {"none": None, "balanced": "balanced"}


# --------------------------------------------------------------------------- #
# Estimator factory
# --------------------------------------------------------------------------- #
def build_estimator(key: str, params: Optional[Dict] = None, random_state: int = 42):
    """Create an *unfitted* scikit-learn estimator from the catalogue."""
    if key not in MODEL_CATALOG:
        raise ValueError(f"Unknown model '{key}'. Choose from {list(MODEL_CATALOG)}")
    p = dict(MODEL_CATALOG[key]["defaults"])  # type: ignore[arg-type]
    p.update({k: v for k, v in (params or {}).items() if v is not None})

    if key == "logistic_regression":
        return LogisticRegression(
            C=float(p["C"]),
            max_iter=int(p["max_iter"]),
            class_weight=p.get("class_weight") or None,
            random_state=random_state,
            solver="lbfgs",
        )
    return RandomForestClassifier(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]) if p.get("max_depth") else None,
        min_samples_leaf=int(p["min_samples_leaf"]),
        class_weight=p.get("class_weight") or None,
        random_state=random_state,
        n_jobs=-1,
    )


# --------------------------------------------------------------------------- #
# Unified model wrapper
# --------------------------------------------------------------------------- #
@dataclass
class ModelBundle:
    """A trained model plus everything needed to predict from raw feature frames.

    ``kind`` is one of:
      * ``"pipeline"``  — sklearn / imblearn pipeline (baseline + preprocessing
        + optional resampling)
      * ``"reduction"`` — Fairlearn in-processing estimator on pre-encoded data
      * ``"postproc"``  — Fairlearn threshold optimizer wrapping a pipeline
      * ``"custom"``    — group-aware threshold post-processor
    """

    key: str
    label: str
    kind: str
    pipeline: Any = None           # fitted sklearn/imblearn pipeline (kinds: pipeline, postproc, custom)
    preprocessor: Any = None       # fitted ColumnTransformer (kind: reduction)
    estimator: Any = None          # fitted estimator on encoded data (kind: reduction)
    post_processor: Any = None     # ThresholdOptimizer or custom object
    sampler: str = "none"
    meta: Dict[str, object] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trained_at: str = ""

    # -- prediction -------------------------------------------------------- #
    def predict(self, X: pd.DataFrame, sensitive=None) -> np.ndarray:
        """Hard 0/1 predictions from raw feature rows."""
        if self.kind == "postproc":
            return np.asarray(
                self.post_processor.predict(X, sensitive_features=_as_str(sensitive))
            ).astype(int).ravel()
        if self.kind == "custom":
            proba = self.pipeline.predict_proba(X)[:, 1]
            return self.post_processor.predict(proba, sensitive).astype(int)
        if self.kind == "reduction":
            Xt = self.preprocessor.transform(X)
            return np.asarray(self.estimator.predict(Xt)).astype(int).ravel()
        return np.asarray(self.pipeline.predict(X)).astype(int).ravel()

    def predict_proba(self, X: pd.DataFrame, sensitive=None) -> Optional[np.ndarray]:
        """Probability of the positive class, when the model provides one."""
        try:
            if self.kind == "reduction":
                Xt = self.preprocessor.transform(X)
                if hasattr(self.estimator, "predict_proba"):
                    return np.asarray(self.estimator.predict_proba(Xt))[:, 1]
                return None
            if self.kind in ("pipeline", "postproc", "custom"):
                if hasattr(self.pipeline, "predict_proba"):
                    return np.asarray(self.pipeline.predict_proba(X))[:, 1]
                return None
        except Exception as exc:  # noqa: BLE001 - proba is optional
            logger.warning("predict_proba failed for %s: %s", self.label, exc)
        return None

    def describe(self) -> Dict[str, object]:
        return {
            "model": self.label,
            "kind": self.kind,
            "sampler": self.sampler,
            "fit_seconds": round(self.fit_seconds, 2),
            "trained_at": self.trained_at,
            **{k: v for k, v in self.meta.items() if not isinstance(v, (list, dict))},
        }


def _as_str(values) -> np.ndarray:
    return pd.Series(values).astype(str).to_numpy()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_baseline(
    prepared: PreparedData,
    model_key: str,
    params: Optional[Dict] = None,
    sample_weight: Optional[np.ndarray] = None,
    label_suffix: str = "",
) -> ModelBundle:
    """Fit preprocessing + estimator on the training split.

    ``sample_weight`` is used by the reweighing mitigation (pre-processing):
    it changes how much each training row matters without resampling.
    """
    estimator = build_estimator(model_key, params, prepared.config.random_state)
    pipeline = build_pipeline(
        preprocessor=build_preprocessor(
            prepared.numeric_features,
            prepared.categorical_features,
            prepared.config.scaling,
            prepared.config.encoding,
        ),
        estimator=estimator,
        sampler=prepared.config.sampler,
        random_state=prepared.config.random_state,
    )

    start = time.perf_counter()
    if sample_weight is not None:
        pipeline.fit(prepared.X_train, prepared.y_train, model__sample_weight=sample_weight)
    else:
        pipeline.fit(prepared.X_train, prepared.y_train)
    elapsed = time.perf_counter() - start

    label = str(MODEL_CATALOG[model_key]["label"]) + label_suffix
    logger.info("Trained %s in %.2fs", label, elapsed)
    return ModelBundle(
        key=model_key,
        label=label,
        kind="pipeline",
        pipeline=pipeline,
        sampler=prepared.config.sampler,
        fit_seconds=elapsed,
        trained_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        meta={"n_train": prepared.n_train, "n_features": len(prepared.feature_columns)},
    )


def train_reduction(
    prepared: PreparedData,
    model_key: str,
    params: Optional[Dict] = None,
    constraint: str = "demographic_parity",
    eps: float = 0.01,
    max_iter: int = 50,
) -> ModelBundle:
    """In-processing mitigation: Fairlearn Exponentiated Gradient.

    The sensitive attribute is passed as a *constraint*, not as a feature, so the
    model never gets to use the protected attribute directly.
    """
    from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient

    constraints = {
        "demographic_parity": DemographicParity,
        "equalized_odds": EqualizedOdds,
    }
    if constraint not in constraints:
        raise ValueError(f"Unsupported constraint '{constraint}'.")
    if eps <= 0:
        raise ValueError("eps must be > 0.")

    preprocessor = build_preprocessor(
        prepared.numeric_features,
        prepared.categorical_features,
        prepared.config.scaling,
        prepared.config.encoding,
    )
    X_train_enc = preprocessor.fit_transform(prepared.X_train)
    estimator = build_estimator(model_key, params, prepared.config.random_state)

    eg = ExponentiatedGradient(
        estimator=estimator,
        constraints=constraints[constraint](),
        eps=eps,
        max_iter=max_iter,
    )

    start = time.perf_counter()
    eg.fit(X_train_enc, prepared.y_train, sensitive_features=_as_str(prepared.sensitive_train))
    elapsed = time.perf_counter() - start

    label = f"Exponentiated Gradient ({MODEL_CATALOG[model_key]['label']}, {constraint.replace('_', ' ')})"
    logger.info("Trained %s in %.2fs", label, elapsed)
    return ModelBundle(
        key=model_key,
        label=label,
        kind="reduction",
        preprocessor=preprocessor,
        estimator=eg,
        fit_seconds=elapsed,
        trained_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        meta={"constraint": constraint, "eps": eps, "max_iter": max_iter},
    )


def train_threshold_optimizer(
    prepared: PreparedData,
    model_key: str,
    params: Optional[Dict] = None,
    constraint: str = "equalized_odds",
    objective: str = "balanced_accuracy_score",
) -> ModelBundle:
    """Post-processing mitigation: Fairlearn ThresholdOptimizer (prefit)."""
    from fairlearn.postprocessing import ThresholdOptimizer

    base = train_baseline(prepared, model_key, params, label_suffix=" + threshold post-processing")

    start = time.perf_counter()
    optimizer = ThresholdOptimizer(
        estimator=base.pipeline,
        constraints=constraint,
        objective=objective,
        prefit=True,
        predict_method="predict_proba",
    )
    optimizer.fit(
        prepared.X_train,
        prepared.y_train,
        sensitive_features=_as_str(prepared.sensitive_train),
    )
    elapsed = time.perf_counter() - start

    base.kind = "postproc"
    base.post_processor = optimizer
    base.label = str(MODEL_CATALOG[model_key]["label"]) + f" + ThresholdOptimizer ({constraint.replace('_', ' ')})"
    base.meta.update({"constraint": constraint, "objective": objective})
    base.fit_seconds += elapsed
    return base


def train_group_threshold(
    prepared: PreparedData,
    model_key: str,
    params: Optional[Dict] = None,
    target_gap: float = 0.01,
    privileged_value=None,
) -> ModelBundle:
    """Post-processing by group-aware threshold adjustment (transparent fallback).

    For each sensitive group we search a decision threshold so that the group's
    *selection rate* matches the privileged group's rate as closely as possible.
    It is a simple, explainable implementation of demographic-parity
    post-processing, useful when Fairlearn's optimizer is unavailable.
    """
    from src.mitigation import GroupThresholdOptimizer

    base = train_baseline(prepared, model_key, params, label_suffix=" + group thresholds")
    proba_train = base.predict_proba(prepared.X_train)
    if proba_train is None:
        raise ValueError("The selected model does not expose probabilities.")

    optimizer = GroupThresholdOptimizer(target_gap=target_gap)
    optimizer.fit(
        proba_train,
        prepared.y_train.to_numpy(),
        _as_str(prepared.sensitive_train),
        privileged_value=str(privileged_value) if privileged_value is not None
        else str(pd.Series(prepared.sensitive_train).astype(str).mode().iloc[0]),
    )

    base.kind = "custom"
    base.post_processor = optimizer
    base.label = str(MODEL_CATALOG[model_key]["label"]) + " + Group thresholds (DP)"
    base.meta.update({"constraint": "demographic_parity", "thresholds": optimizer.thresholds_})
    return base


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_predictions(y_true, y_pred, y_proba=None) -> Dict[str, object]:
    """Standard ML metrics for one prediction set (binary, positive = 1)."""
    yt = np.asarray(y_true).astype(int).ravel()
    yp = np.asarray(y_pred).astype(int).ravel()

    result: Dict[str, object] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "confusion": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
        "n": int(len(yt)),
        "positive_rate": float(yp.mean()),
    }

    if y_proba is not None and len(np.unique(yt)) > 1:
        proba = np.asarray(y_proba, dtype=float).ravel()
        result["roc_auc"] = float(roc_auc_score(yt, proba))
        fpr, tpr, _ = roc_curve(yt, proba)
        result["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        try:
            result["log_loss"] = float(log_loss(yt, proba, labels=[0, 1]))
        except Exception:  # noqa: BLE001
            result["log_loss"] = float("nan")
    else:
        result["roc_auc"] = float("nan")
        result["roc_curve"] = None
        result["log_loss"] = float("nan")

    return result


def evaluate_bundle(
    bundle: ModelBundle, prepared: PreparedData, sensitive=None
) -> Dict[str, object]:
    """Evaluate a bundle on the held-out test split.

    ``sensitive`` lets the caller evaluate on a protected attribute other than
    the one used for training (needed by post-processing models, which take the
    attribute at prediction time).
    """
    if sensitive is None:
        sensitive = prepared.sensitive_test
    y_pred = bundle.predict(prepared.X_test, sensitive=sensitive)
    y_proba = bundle.predict_proba(prepared.X_test, sensitive=sensitive)
    metrics = evaluate_predictions(prepared.y_test, y_pred, y_proba)
    metrics["y_pred"] = y_pred
    metrics["y_proba"] = y_proba
    return metrics


def metrics_table(metrics: Dict[str, object]) -> pd.DataFrame:
    """Human-readable performance table."""
    rows = [
        ("Accuracy", metrics.get("accuracy")),
        ("Precision", metrics.get("precision")),
        ("Recall", metrics.get("recall")),
        ("F1-score", metrics.get("f1")),
        ("ROC-AUC", metrics.get("roc_auc")),
    ]
    return pd.DataFrame(
        {
            "metric": [r[0] for r in rows],
            "value": [None if r[1] is None or (isinstance(r[1], float) and np.isnan(r[1]))
                      else round(float(r[1]), 4) for r in rows],
        }
    )


def feature_importance(bundle: ModelBundle, top_n: int = 15) -> pd.DataFrame:
    """Feature importances (coefficients for LR, Gini for RF), if available."""
    if bundle.kind != "pipeline":
        return pd.DataFrame(columns=["feature", "importance"])

    model = bundle.pipeline.named_steps.get("model") if hasattr(bundle.pipeline, "named_steps") else None
    prep = bundle.pipeline.named_steps.get("prep") if hasattr(bundle.pipeline, "named_steps") else None
    if model is None or prep is None:
        return pd.DataFrame(columns=["feature", "importance"])

    try:
        names = list(prep.get_feature_names_out())
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=["feature", "importance"])

    values = None
    if hasattr(model, "coef_"):
        values = np.ravel(model.coef_)
    elif hasattr(model, "feature_importances_"):
        values = np.ravel(model.feature_importances_)

    if values is None or len(values) != len(names):
        return pd.DataFrame(columns=["feature", "importance"])

    frame = pd.DataFrame({"feature": names, "importance": values})
    frame["abs_importance"] = frame["importance"].abs()
    return (
        frame.sort_values("abs_importance", ascending=False)
        .head(top_n)
        .drop(columns="abs_importance")
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_bundle(bundle: ModelBundle, filename: str) -> Path:
    """Persist a trained model to ``models/`` with joblib."""
    path = MODEL_DIR / filename
    joblib.dump(bundle, path)
    logger.info("Saved model bundle to %s", path)
    return path


def list_saved_models() -> List[str]:
    return sorted(p.name for p in MODEL_DIR.glob("*.joblib"))
