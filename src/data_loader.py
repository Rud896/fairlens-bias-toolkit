"""
data_loader.py
--------------
Dataset module for FairLens.

Responsibilities
----------------
1. Download (once) and cache the three benchmark datasets used by the project:

   * Adult Income (UCI)   -> income classification, sensitive: sex, race
   * COMPAS (ProPublica)  -> recidivism prediction, sensitive: race
   * German Credit (UCI)  -> credit risk, sensitive: age, sex

2. Expose them through a single, uniform :class:`DatasetSpec` object so that the
   rest of the application never needs dataset-specific code.

3. Provide dataset *inspection* helpers (shape, class distribution, sensitive
   attribute distribution, missing values, preview) used by the Dataset
   Explorer page.

4. Allow a user to upload their own CSV, mapping columns to target / sensitive
   attribute manually.

Nothing in this module fabricates data: if a download fails, an
:class:`DatasetUnavailable` error is raised with an actionable message and the
UI falls back to CSV upload.
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
for _d in (DATA_DIR, RAW_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Remote sources (public, free for academic use)
# --------------------------------------------------------------------------- #
ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/master/"
    "compas-scores-two-years.csv"
)
GERMAN_URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"


class DatasetUnavailable(RuntimeError):
    """Raised when a dataset cannot be downloaded or parsed."""


# --------------------------------------------------------------------------- #
# Specification object
# --------------------------------------------------------------------------- #
@dataclass
class DatasetSpec:
    """Everything the application needs to know about a loaded dataset."""

    key: str
    name: str
    description: str
    frame: pd.DataFrame
    target: str
    sensitive_attributes: List[str]
    privileged_values: Dict[str, object]
    positive_label: int
    target_labels: Dict[int, str] = field(default_factory=lambda: {0: "0", 1: "1"})
    citation: str = ""
    ethics_note: str = ""
    source_url: str = ""

    # -- derived helpers ---------------------------------------------------- #
    @property
    def n_rows(self) -> int:
        return int(self.frame.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.frame.shape[1])

    @property
    def feature_columns(self) -> List[str]:
        """All columns except the target (sensitive attributes may be features)."""
        return [c for c in self.frame.columns if c != self.target]

    def sensitive_frame(self, column: str) -> pd.Series:
        """Sensitive attribute as a clean string series (NaN -> 'Unknown')."""
        s = self.frame[column]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(str)
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            # numeric sensitive attribute -> keep as-is, caller decides binning
            return s.astype("float")
        return s.astype(str).fillna("Unknown")

    def privileged_value(self, column: str) -> object:
        """Default 'privileged' category for a sensitive column."""
        return self.privileged_values.get(column)

    def summary(self) -> pd.DataFrame:
        """Compact dataset summary used by the UI."""
        return pd.DataFrame(
            {
                "property": [
                    "Rows",
                    "Columns",
                    "Target column",
                    "Sensitive attributes",
                    "Positive class",
                    "Missing cells",
                ],
                "value": [
                    self.n_rows,
                    self.n_cols,
                    self.target,
                    ", ".join(self.sensitive_attributes),
                    f"{self.positive_label} ({self.target_labels.get(self.positive_label, '')})",
                    int(self.frame.isna().sum().sum()),
                ],
            }
        )


# --------------------------------------------------------------------------- #
# Internal download helper
# --------------------------------------------------------------------------- #
def _download(url: str, destination: Path, timeout: int = 60) -> Path:
    """Download *url* to *destination* once; return the cached path."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    import requests  # imported lazily so unit tests do not need network

    logger.info("Downloading %s -> %s", url, destination.name)
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        raise DatasetUnavailable(
            f"Could not download {url}. Check your internet connection, or upload "
            f"your own CSV file from the Dataset Explorer page. ({exc})"
        ) from exc

    destination.write_bytes(response.content)
    return destination


# --------------------------------------------------------------------------- #
# Individual loaders
# --------------------------------------------------------------------------- #
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]


def load_adult() -> DatasetSpec:
    """Load the UCI Adult Income dataset (48 842 rows)."""
    path = _download(ADULT_URL, RAW_DIR / "adult.data")
    frame = pd.read_csv(path, header=None, names=ADULT_COLUMNS, na_values=["?"],
                        skipinitialspace=True)

    # tidy strings, drop the test-split separator row if present
    for col in frame.select_dtypes(include="object"):
        frame[col] = frame[col].str.strip()
    frame = frame.dropna(subset=["income"])

    frame["income"] = frame["income"].map({"<=50K": 0, ">50K": 1})
    frame = frame.dropna(subset=["income"])
    frame["income"] = frame["income"].astype(int)

    # keep the raw string labels as the sensitive attributes; the numeric
    # versions live in the target only.
    return DatasetSpec(
        key="adult",
        name="Adult Income (UCI)",
        description=(
            "Census income data used to predict whether a person earns more than "
            "$50K/year. The classic fairness benchmark: a model trained on this "
            "data typically predicts the high-income label far more often for men "
            "than for women, and for White than for Black respondents."
        ),
        frame=frame,
        target="income",
        sensitive_attributes=["sex", "race"],
        privileged_values={"sex": "Male", "race": "White"},
        positive_label=1,
        target_labels={0: "<=50K", 1: ">50K"},
        citation="Becker, B. & Kohavi, R. (1996). Adult. UCI Machine Learning Repository.",
        source_url="https://archive.ics.uci.edu/dataset/2/adult",
    )


COMPAS_FEATURES = [
    "age", "sex", "race", "priors_count", "days_b_screening_arrest",
    "c_charge_degree", "juv_fel_count", "juv_misd_count", "juv_other_count",
    "two_year_recid",
]


def load_compas() -> DatasetSpec:
    """Load the ProPublica COMPAS two-year recidivism dataset."""
    path = _download(COMPAS_URL, RAW_DIR / "compas-scores-two-years.csv")
    raw = pd.read_csv(path)

    missing = [c for c in COMPAS_FEATURES if c not in raw.columns]
    if missing:
        raise DatasetUnavailable(
            f"COMPAS file is missing expected columns: {missing}"
        )

    frame = raw[COMPAS_FEATURES].copy()

    # Standard ProPublica filtering (see their analysis notebook): screening
    # window, ordinary traffic offences removed, charge degree in {F, M}.
    keep = (
        raw["days_b_screening_arrest"].between(-30, 30)
        & (raw["is_recid"] != -1)
        & (raw["c_charge_degree"] != "O")
        & (raw["score_text"] != "N/A")
    )
    frame = frame.loc[keep].reset_index(drop=True)
    frame = frame.dropna(subset=["two_year_recid", "race", "sex"])
    frame["two_year_recid"] = frame["two_year_recid"].astype(int)

    return DatasetSpec(
        key="compas",
        name="COMPAS Recidivism (ProPublica)",
        description=(
            "Risk scores and outcomes for defendants in Broward County, Florida. "
            "Used here to study racial disparities in recidivism prediction: "
            "Black defendants are flagged as high risk at roughly twice the rate "
            "of White defendants for comparable outcomes."
        ),
        frame=frame,
        target="two_year_recid",
        sensitive_attributes=["race", "sex"],
        privileged_values={"race": "Caucasian", "sex": "Male"},
        positive_label=1,
        target_labels={0: "No recidivism", 1: "Recidivated within 2 years"},
        citation=(
            "Angwin, J., Larson, J., Mattu, S. & Kirchner, L. (2016). Machine Bias. "
            "ProPublica. Data: github.com/propublica/compas-analysis"
        ),
        ethics_note=(
            "ETHICAL DISCLAIMER: COMPAS is historically controversial. Several "
            "independent audits found racially disparate error rates. This project "
            "uses it only to demonstrate bias-detection methodology. It must not be "
            "used to build, justify or validate real criminal-justice decisions."
        ),
        source_url="https://github.com/propublica/compas-analysis",
    )


GERMAN_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_commitment", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class",
]

GERMAN_AGE_BINS = [0, 25, 200]
GERMAN_AGE_LABELS = ["<=25", ">25"]

GERMAN_PERSONAL_STATUS = {
    "A91": "Male", "A92": "Female", "A93": "Male", "A94": "Male", "A95": "Female",
}


def _parse_german(raw_bytes: bytes) -> pd.DataFrame:
    """Parse the statlog German credit file (space separated, no header)."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    rows = [line.split() for line in text.splitlines() if line.strip()]
    rows = [r for r in rows if len(r) == len(GERMAN_COLUMNS)]
    if not rows:
        raise DatasetUnavailable("The German Credit file could not be parsed.")
    return pd.DataFrame(rows, columns=GERMAN_COLUMNS)


def load_german() -> DatasetSpec:
    """Load the UCI Statlog German Credit dataset (1 000 rows)."""
    archive = _download(GERMAN_URL, RAW_DIR / "german_credit.zip")
    try:
        with zipfile.ZipFile(archive) as zf:
            member = next(n for n in zf.namelist() if n.endswith("german.data"))
            raw_bytes = zf.read(member)
    except Exception as exc:  # noqa: BLE001
        raise DatasetUnavailable(f"Could not read the German Credit archive: {exc}") from exc

    frame = _parse_german(raw_bytes)

    numeric_cols = ["duration", "credit_amount", "installment_commitment",
                    "residence_since", "age", "existing_credits", "num_dependents"]
    for col in numeric_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    # class: 1 = good credit (paid), 2 = bad credit
    frame["credit_risk"] = (frame["class"] == "2").astype(int)  # 1 = bad risk

    # sensitive attributes: age band and sex (derived from personal_status)
    frame["age_group"] = pd.cut(
        frame["age"], bins=GERMAN_AGE_BINS, labels=GERMAN_AGE_LABELS, right=True
    ).astype(str)
    frame["sex"] = frame["personal_status"].map(GERMAN_PERSONAL_STATUS).fillna("Unknown")

    frame = frame.drop(columns=["class"])
    frame = frame.dropna(subset=["credit_risk"])

    return DatasetSpec(
        key="german",
        name="German Credit (UCI Statlog)",
        description=(
            "1 000 loan applications labelled good/bad credit risk. Used for a "
            "finance-domain fairness experiment: applicants aged 25 or younger are "
            "rejected more often, and the encoded personal-status field makes a "
            "male/female comparison possible."
        ),
        frame=frame,
        target="credit_risk",
        sensitive_attributes=["age_group", "sex"],
        privileged_values={"age_group": ">25", "sex": "Male"},
        positive_label=1,
        target_labels={0: "Good credit", 1: "Bad credit"},
        citation=(
            "Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning "
            "Repository (original: Hans Hofmann, Institut für Statistik, Universität Hamburg)."
        ),
        source_url="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
    )


LOADERS = {"adult": load_adult, "compas": load_compas, "german": load_german}

DATASET_CATALOGUE = {
    "adult": {
        "label": "Adult Income (UCI)",
        "task": "Income > $50K?",
        "sensitive": "Gender, Race",
        "size": "~48.8k rows x 15 cols",
        "why": "Classic benchmark used by Fairlearn and AIF360 tutorials",
    },
    "compas": {
        "label": "COMPAS (ProPublica)",
        "task": "Re-offend within 2 years?",
        "sensitive": "Race",
        "size": "~6k rows (after standard filters)",
        "why": "The case behind 'Machine Bias'; disparate FPR/TPR",
    },
    "german": {
        "label": "German Credit (UCI)",
        "task": "Good / bad credit risk",
        "sensitive": "Age, Gender",
        "size": "1k rows x 22 cols",
        "why": "Finance-domain check that the toolkit generalises",
    },
}


# short alias used by the UI
DATASET_CATALOG = DATASET_CATALOGUE


def load_builtin(key: str, sample: Optional[int] = None, random_state: int = 42) -> DatasetSpec:
    """Load a built-in dataset by key, optionally subsampling rows for speed."""
    if key not in LOADERS:
        raise DatasetUnavailable(
            f"Unknown dataset '{key}'. Available: {', '.join(LOADERS)}"
        )
    spec = LOADERS[key]()
    if sample and spec.n_rows > sample:
        spec.frame = spec.frame.sample(n=sample, random_state=random_state).reset_index(
            drop=True
        )
        logger.info("Subsampled %s to %d rows", key, sample)
    return spec


def load_uploaded_csv(uploaded_file, **kwargs) -> DatasetSpec:
    """Build a :class:`DatasetSpec` from a user-supplied CSV upload.

    ``uploaded_file`` may be a Streamlit ``UploadedFile`` (with ``.read()``)
    or a path. The target / sensitive columns are filled in later by the UI.
    """
    if hasattr(uploaded_file, "read"):
        raw = uploaded_file.read()
        frame = pd.read_csv(io.BytesIO(raw))
    else:
        frame = pd.read_csv(uploaded_file)

    if frame.empty:
        raise DatasetUnavailable("The uploaded CSV is empty.")

    frame.columns = [str(c).strip() for c in frame.columns]

    return DatasetSpec(
        key="custom",
        name="Uploaded dataset",
        description="User-uploaded CSV file. All results are computed from your data.",
        frame=frame,
        target=frame.columns[-1],
        sensitive_attributes=[],
        privileged_values={},
        positive_label=1,
        target_labels={0: "Negative", 1: "Positive"},
    )


# --------------------------------------------------------------------------- #
# Inspection helpers (Dataset Explorer page)
# --------------------------------------------------------------------------- #
def describe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Column-wise data-quality profile."""
    rows = []
    for col in frame.columns:
        series = frame[col]
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_%": round(100 * series.isna().mean(), 2),
                "unique": int(series.nunique(dropna=True)),
                "example": str(series.dropna().iloc[0]) if series.notna().any() else "",
            }
        )
    return pd.DataFrame(rows)


def class_distribution(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Counts and shares of the target column."""
    counts = frame[target].value_counts(dropna=False).sort_index()
    share = (counts / counts.sum()).round(4)
    return pd.DataFrame(
        {"class": counts.index.astype(str), "count": counts.values, "share": share.values}
    )


def sensitive_distribution(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Counts and shares of a sensitive attribute."""
    counts = frame[column].astype(str).value_counts(dropna=False)
    share = (counts / counts.sum()).round(4)
    return pd.DataFrame(
        {"group": counts.index, "count": counts.values, "share": share.values}
    )


def binarise_sensitive(series: pd.Series, privileged_value, threshold=None) -> pd.Series:
    """Return a boolean series: True where the row belongs to the privileged group.

    * categorical column -> equality test against ``privileged_value``
    * numeric column     -> threshold comparison (``>= threshold``)
    """
    if threshold is not None:
        return (pd.to_numeric(series, errors="coerce") >= threshold).fillna(False)
    return series.astype(str) == str(privileged_value)


def group_labels(series: pd.Series, privileged_value, threshold=None) -> pd.Series:
    """Human-readable 'privileged' / 'unprivileged' grouping (per other group)."""
    is_priv = binarise_sensitive(series, privileged_value, threshold)
    return is_priv.map({True: "privileged", False: "unprivileged"})


def coerce_target(frame: pd.DataFrame, target: str, positive_label) -> pd.Series:
    """Return a 0/1 integer target series given the chosen positive label."""
    series = frame[target]
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and numeric.nunique() <= 10:
        values = sorted(numeric.unique())
        if len(values) == 2 and set(values) != {0, 1}:
            # binary numeric encoding that is not 0/1: map the chosen label to 1
            return (numeric == float(positive_label)).astype(int)
        return (numeric == float(positive_label)).astype(int)
    return (series.astype(str) == str(positive_label)).astype(int)


def encode_target(frame: pd.DataFrame, target: str, positive_label) -> pd.DataFrame:
    """Return a copy of the frame whose target column is 0/1 encoded *in place*.

    Encoding in place (rather than adding a second column) guarantees the raw
    label can never leak into the feature matrix as a perfect predictor.
    """
    df = frame.copy()
    df[target] = coerce_target(df, target, positive_label)
    return df


def suggested_sensitive_columns(frame: pd.DataFrame, target: str, max_unique: int = 12) -> List[str]:
    """Columns that make plausible sensitive attributes (low cardinality)."""
    out = []
    for col in frame.columns:
        if col == target:
            continue
        nunique = frame[col].nunique(dropna=True)
        if 2 <= nunique <= max_unique:
            out.append(col)
    return out


def load_dataset(key: str, sample: Optional[int] = None, random_state: int = 42) -> DatasetSpec:
    """Public entry point used by the UI."""
    return load_builtin(key, sample=sample, random_state=random_state)
