"""
preprocessing.py
----------------
Reusable, leakage-safe data preparation for FairLens.

Key ideas
---------
* Every transformation that *learns* from the data (imputers, scalers,
  encoders) lives inside a scikit-learn ``ColumnTransformer`` that is fitted
  **only on the training split**. Nothing is fitted on the test set, so test
  metrics are honest.
* The sensitive attribute is preserved separately for fairness analysis and is
  **not** used as a model feature unless the user explicitly opts in.
* Class-imbalance inspection and optional resampling are supported.
* The same split (same seed, same test size) is reused for baseline and all
  mitigation methods, which is what makes the before/after comparison valid.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

logger = logging.getLogger(__name__)

SCALERS = {"standard": "Standard (z-score)", "minmax": "Min–Max (0–1)", "none": "None"}
ENCODINGS = {"onehot": "One-Hot", "ordinal": "Ordinal (integer codes)"}
SAMPLERS = {
    "none": "None",
    "random_over": "Random oversampling",
    "random_under": "Random undersampling",
    "smote": "SMOTE (synthetic minority oversampling)",
}


# --------------------------------------------------------------------------- #
# Configuration / containers
# --------------------------------------------------------------------------- #
@dataclass
class PrepConfig:
    """User-selectable preprocessing options."""

    test_size: float = 0.25
    random_state: int = 42
    scaling: str = "standard"
    encoding: str = "onehot"
    include_sensitive: bool = False
    sampler: str = "none"
    drop_duplicates: bool = True

    def validate(self) -> "PrepConfig":
        if not 0.05 <= self.test_size <= 0.5:
            raise ValueError("Test size must be between 0.05 and 0.50.")
        if self.scaling not in SCALERS:
            raise ValueError(f"Unknown scaling method: {self.scaling}")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"Unknown encoding method: {self.encoding}")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"Unknown sampler: {self.sampler}")
        return self


@dataclass
class PreparedData:
    """Everything downstream modules need, produced from one deterministic split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    sensitive_train: pd.Series
    sensitive_test: pd.Series
    feature_columns: List[str]
    numeric_features: List[str]
    categorical_features: List[str]
    config: PrepConfig
    sensitive_columns: List[str] = field(default_factory=list)
    sensitive_all_train: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitive_all_test: pd.DataFrame = field(default_factory=pd.DataFrame)
    dropped_duplicates: int = 0
    dropped_missing_target: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def n_train(self) -> int:
        return int(len(self.X_train))

    @property
    def n_test(self) -> int:
        return int(len(self.X_test))

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "item": ["Train rows", "Test rows", "Features used", "Numeric",
                         "Categorical", "Test size", "Random seed", "Scaling",
                         "Encoding", "Sampler", "Duplicates removed"],
                # one dtype per column: numbers and labels would otherwise mix
                # and fail Arrow serialisation when the table is rendered
                "value": [
                    str(v) for v in (
                        self.n_train, self.n_test, len(self.feature_columns),
                        len(self.numeric_features), len(self.categorical_features),
                        f"{self.config.test_size:.0%}", self.config.random_state,
                        SCALERS[self.config.scaling], ENCODINGS[self.config.encoding],
                        SAMPLERS[self.config.sampler], self.dropped_duplicates,
                    )
                ],
            }
        )


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_dataframe(
    frame: pd.DataFrame,
    target: str,
    sensitive_columns: Sequence[str],
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int], List[str]]:
    """Basic hygiene: de-duplicate, drop rows without a target, drop empty columns.

    Returns ``(clean_frame, stats, notes)``. Sensitive columns are never dropped,
    even if they contain missing values (they are imputed only for display).
    """
    notes: List[str] = []
    stats = {"duplicates": 0, "missing_target": 0}

    df = frame.copy()

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        stats["duplicates"] = before - len(df)
        if stats["duplicates"]:
            notes.append(f"Removed {stats['duplicates']} duplicate rows.")

    before = len(df)
    df = df.loc[df[target].notna()]
    stats["missing_target"] = before - len(df)
    if stats["missing_target"]:
        notes.append(
            f"Dropped {stats['missing_target']} rows with a missing target value."
        )

    # columns that are entirely empty and are not needed downstream
    empty = [
        c for c in df.columns
        if c != target and c not in sensitive_columns and df[c].isna().all()
    ]
    if empty:
        df = df.drop(columns=empty)
        notes.append(f"Dropped all-empty columns: {', '.join(empty)}.")

    return df.reset_index(drop=True), stats, notes


# --------------------------------------------------------------------------- #
# Feature typing / preprocessing pipeline
# --------------------------------------------------------------------------- #
def infer_feature_types(
    X: pd.DataFrame, max_categories: int = 40
) -> Tuple[List[str], List[str]]:
    """Split columns into numeric and categorical feature lists."""
    numeric, categorical = [], []
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 2:
            numeric.append(col)
        elif pd.api.types.is_bool_dtype(series):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) <= 2:
            # binary numeric flag -> keep numeric, it is already 0/1
            numeric.append(col)
        else:
            categorical.append(col)

    # safety: a categorical column with absurd cardinality would explode one-hot
    for col in list(categorical):
        if X[col].nunique(dropna=True) > max_categories:
            logger.warning("Column %s has high cardinality; keeping as category.", col)
    return numeric, categorical


def _make_scaler(scaling: str):
    if scaling == "standard":
        return StandardScaler()
    if scaling == "minmax":
        return MinMaxScaler()
    return "passthrough"


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    scaling: str = "standard",
    encoding: str = "onehot",
) -> ColumnTransformer:
    """Build the (unfitted) sklearn preprocessor.

    * numeric  -> median imputation (+ optional scaling)
    * category -> most-frequent imputation + one-hot / ordinal encoding
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    scaler = _make_scaler(scaling)
    if scaler != "passthrough":
        numeric_steps.append(("scaler", scaler))

    numeric_pipe = Pipeline(numeric_steps) if numeric_features else "drop"

    if encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=0.005, sparse_output=False)
    else:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=-1)

    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    ) if categorical_features else "drop"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_features)),
            ("cat", categorical_pipe, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_sampler(sampler: str, random_state: int = 42):
    """Return an imbalanced-learn sampler (or ``None`` for no resampling)."""
    if sampler == "none":
        return None
    try:
        from imblearn.over_sampling import RandomOverSampler, SMOTE
        from imblearn.under_sampling import RandomUnderSampler
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "imbalanced-learn is required for resampling. Install it with "
            "`pip install imbalanced-learn`."
        ) from exc

    if sampler == "random_over":
        return RandomOverSampler(random_state=random_state)
    if sampler == "random_under":
        return RandomUnderSampler(random_state=random_state)
    if sampler == "smote":
        return SMOTE(random_state=random_state, k_neighbors=5)
    raise ValueError(f"Unknown sampler: {sampler}")


def build_pipeline(
    preprocessor: ColumnTransformer,
    estimator,
    sampler: str = "none",
    random_state: int = 42,
):
    """Assemble preprocessor (+ sampler) + estimator.

    Uses ``imblearn.pipeline.Pipeline`` when a sampler is requested, because the
    sampler must be applied *after* preprocessing and *only* on training data.
    """
    sampler_obj = make_sampler(sampler, random_state)
    if sampler_obj is None:
        return Pipeline([("prep", preprocessor), ("model", estimator)])

    from imblearn.pipeline import Pipeline as ImbPipeline

    return ImbPipeline(
        [("prep", preprocessor), ("sampler", sampler_obj), ("model", estimator)]
    )


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_dataset(
    frame: pd.DataFrame,
    target: str,
    sensitive_column: str,
    feature_columns: Optional[Sequence[str]] = None,
    config: Optional[PrepConfig] = None,
    y_binary: Optional[pd.Series] = None,
) -> PreparedData:
    """Clean, encode-plan and split the data with one reproducible seed.

    Parameters
    ----------
    frame : the cleaned dataframe (must contain ``target`` + ``sensitive_column``)
    target : name of the (already 0/1 encoded) target column
    sensitive_column : sensitive attribute used for the fairness analysis
    feature_columns : columns offered to the model. The target is always removed;
      the sensitive column is removed unless ``config.include_sensitive`` is True.
    y_binary : optional pre-computed 0/1 target series (overrides ``frame[target]``)
    """
    config = (config or PrepConfig()).validate()

    y = (y_binary if y_binary is not None else frame[target]).astype(int)
    y.name = target

    sensitive = frame[sensitive_column]
    if sensitive.isna().any():
        sensitive = sensitive.astype(str).fillna("Unknown")

    # every candidate protected attribute is carried through the *same* split,
    # so the audit page can switch attribute without re-splitting the data
    sensitive_columns = [
        c for c in frame.columns
        if c != target and 2 <= frame[c].nunique(dropna=True) <= 12
    ]
    if sensitive_column not in sensitive_columns:
        sensitive_columns.insert(0, sensitive_column)
    sensitive_all = frame[sensitive_columns].copy()
    for col in sensitive_all.columns:
        if sensitive_all[col].isna().any():
            sensitive_all[col] = sensitive_all[col].astype(str).fillna("Unknown")

    if feature_columns is None:
        feature_columns = [c for c in frame.columns if c != target]
    features = [c for c in feature_columns if c != target]
    if sensitive_column in features and not config.include_sensitive:
        features = [c for c in features if c != sensitive_column]
        logger.info("Sensitive attribute '%s' withheld from features.", sensitive_column)

    if not features:
        raise ValueError("No feature columns left after excluding target/sensitive attribute.")

    X = frame[features].copy()

    # one index-based stratified split, reused for features, labels and every
    # sensitive attribute -> baseline and mitigation always see identical rows
    indices = np.arange(len(frame))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    s_train, s_test = sensitive.iloc[train_idx], sensitive.iloc[test_idx]
    sens_all_train = sensitive_all.iloc[train_idx]
    sens_all_test = sensitive_all.iloc[test_idx]

    numeric, categorical = infer_feature_types(X_train)

    notes: List[str] = []
    if not config.include_sensitive:
        notes.append(
            f"'{sensitive_column}' is withheld from the model features to prevent "
            "the model from using the protected attribute directly."
        )
    if config.sampler != "none":
        notes.append(
            f"{SAMPLERS[config.sampler]} is applied only to the training split, "
            "so the test set stays untouched."
        )

    return PreparedData(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        sensitive_train=s_train.reset_index(drop=True),
        sensitive_test=s_test.reset_index(drop=True),
        feature_columns=features,
        numeric_features=numeric,
        categorical_features=categorical,
        config=config,
        sensitive_columns=sensitive_columns,
        sensitive_all_train=sens_all_train.reset_index(drop=True),
        sensitive_all_test=sens_all_test.reset_index(drop=True),
        notes=notes,
    )


# --------------------------------------------------------------------------- #
# Imbalance analysis
# --------------------------------------------------------------------------- #
def imbalance_report(y: pd.Series) -> Dict[str, object]:
    """Class-balance summary for the training data."""
    counts = y.value_counts().sort_index()
    total = int(counts.sum())
    minority = int(counts.min()) if len(counts) else 0
    majority = int(counts.max()) if len(counts) else 0
    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "shares": {int(k): round(v / total, 4) for k, v in counts.items()},
        "majority": majority,
        "minority": minority,
        "ratio": round(majority / minority, 3) if minority else float("nan"),
        "imbalanced": bool(minority and majority / minority > 1.5),
        "total": total,
    }


def group_imbalance_report(y: pd.Series, sensitive: pd.Series) -> pd.DataFrame:
    """Per-sensitive-group class balance (base-rate differences)."""
    df = pd.DataFrame({"y": y.values, "group": sensitive.astype(str).values})
    out = (
        df.groupby("group")["y"]
        .agg(n="size", positives="sum", positive_rate="mean")
        .reset_index()
    )
    out["positive_rate"] = out["positive_rate"].round(4)
    return out

