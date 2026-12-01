"""
app.py — FairLens home page.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import ui
from src.data_loader import DATASET_CATALOG
from src.fairness_metrics import METRIC_INFO
from src.mitigation import CATEGORY_LABELS, TECHNIQUES

ui.setup_page("Overview", "⚖️")

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
ui.hero(
    "FairLens",
    "A bias detection &amp; mitigation toolkit for machine-learning models. Load a real "
    "benchmark dataset, train a classifier, measure how fairly it treats different "
    "groups, apply a mitigation technique, and see the accuracy–fairness trade-off "
    "with numbers computed from your own experiment.",
    eyebrow="Academic ML project · end-to-end toolkit",
)

ui.tiles(
    [
        {"label": "Datasets", "value": len(DATASET_CATALOG), "note": "Adult · COMPAS · German Credit"},
        {"label": "Fairness metrics", "value": len(METRIC_INFO), "note": "DPD · DIR · EOD · Equalized Odds"},
        {"label": "Mitigation methods", "value": len(TECHNIQUES), "note": "Pre · In · Post-processing"},
        {"label": "Models", "value": 2, "note": "Logistic Regression · Random Forest"},
    ]
)

# --------------------------------------------------------------------------- #
# Problem statement
# --------------------------------------------------------------------------- #
st.markdown("## The problem")
left, right = st.columns([1.15, 1], gap="large")

with left:
    st.markdown(
        """
Machine-learning models learn from historical data, and historical data carries
historical inequality. A model can therefore reproduce or amplify unequal
treatment of people grouped by gender, race, or age — **even when the protected
attribute is never used as a feature**, because other columns act as proxies.

Hiring, lending, admissions and recidivism-risk tools have all been shown to
behave differently across groups. The difficulty is not only *fixing* this: it is
first **measuring** it honestly, and then understanding what a fix costs.
"""
    )
    ui.callout(
        "<b>FairLens answers three questions:</b> how is the model behaving for each "
        "group, how large is the disparity on standard fairness metrics, and what "
        "happens to accuracy when we reduce it?",
        kind="info",
    )

with right:
    ui.card(
        "Why a toolkit and not one script",
        "Fairness has no single definition. Demographic parity, equal opportunity and "
        "equalized odds can point in different directions on the same model. FairLens "
        "computes all of them side by side, so a disagreement between metrics is "
        "visible instead of hidden.",
    )
    ui.card(
        "Honest by design",
        "Every number on every page is computed from the dataset you loaded and the "
        "model you trained. There are no stored results, no demo charts, and no "
        "'fair / unfair' verdict — the toolkit reports disparities and lets you judge.",
    )

# --------------------------------------------------------------------------- #
# Workflow
# --------------------------------------------------------------------------- #
st.markdown("## Workflow")
ui.workflow_steps(
    [
        ("Load data", "Adult, COMPAS, German Credit, or your own CSV"),
        ("Pick a protected attribute", "gender, race, age — you choose the reference group"),
        ("Train a baseline", "Logistic Regression or Random Forest behind one split"),
        ("Audit the bias", "DPD, DIR, equal opportunity, equalized odds per group"),
        ("Mitigate", "reweighing, SMOTE, exponentiated gradient, threshold tuning"),
        ("Compare", "before/after table, trade-off chart, automatic insights"),
        ("Export", "CSV metrics, JSON experiment record, Markdown summary"),
    ]
)

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
st.markdown("## What is inside")
f1, f2, f3 = st.columns(3, gap="large")

with f1:
    ui.card("Dataset explorer", "Row/column counts, class balance, missing values, group "
                               "distribution, data preview and column configuration.")
    ui.card("Model training", "Configurable preprocessing (scaling, encoding, sampler, "
                             "split) with accuracy, precision, recall, F1, ROC-AUC, "
                             "confusion matrix, ROC curve and feature importances.")
    ui.card("Bias audit", "All four fairness metrics with review bands, per-group "
                          "breakdown, and an explanation of what each disparity means.")

with f2:
    ui.card("Mitigation engine", "Three pre-processing methods, two constrained-training "
                                 "methods and two threshold post-processors — each with "
                                 "how-it-works, limitations and when to use it.")
    ui.card("Comparison & insights", "Baseline vs mitigated tables, group-level charts, a "
                                     "fairness–accuracy scatter plot and sentences "
                                     "generated from the actual deltas.")
    ui.card("Report & export", "Download metrics, comparison, group tables, an experiment "
                               "JSON and a Markdown summary ready for your report.")

with f3:
    ui.card("NLP bias lab (optional)", "WEAT-style gender association on GloVe vectors, "
                                       "per-word career/family scores, and a hard-debiasing "
                                       "demonstration.")
    ui.card("Reproducible", "One random seed drives the split, the models, the sampler and "
                            "the threshold search, so results can be re-run exactly.")
    ui.card("Runs on a laptop", "CPU only, pinned dependencies, no GPU and no external "
                                "account required after the datasets are cached.")

# --------------------------------------------------------------------------- #
# Datasets + metrics
# --------------------------------------------------------------------------- #
st.markdown("## Benchmark datasets")
dataset_frame = pd.DataFrame(
    [
        {
            "Dataset": meta["label"],
            "Task": meta["task"],
            "Sensitive attribute": meta["sensitive"],
            "Size": meta["size"],
            "Why this dataset": meta["why"],
        }
        for meta in DATASET_CATALOG.values()
    ]
)
ui.show_df(dataset_frame)

st.markdown("## Fairness metrics")
metric_frame = pd.DataFrame(
    [
        {
            "Metric": info["name"],
            "Formula": info["formula"],
            "Fair when": info["fair_when"],
        }
        for info in METRIC_INFO.values()
    ]
)
ui.show_df(metric_frame)

ui.callout(
    "<b>Note on equal opportunity vs equalized odds.</b> Ferrara (2024, §5.1) describes "
    "equal opportunity as equal TPR <i>and</i> FPR; that is the definition of equalized "
    "odds (Hardt et al., 2016). Equal opportunity constrains the true-positive rate only. "
    "FairLens implements both correctly and keeps them separate.",
    kind="warn",
)

st.markdown("## Mitigation techniques")
mitigation_frame = pd.DataFrame(
    [
        {
            "Technique": info["label"],
            "Stage": CATEGORY_LABELS[info["category"]],
            "How it works": info["how"],
        }
        for info in TECHNIQUES.values()
    ]
)
ui.show_df(mitigation_frame)

# --------------------------------------------------------------------------- #
# Quick start
# --------------------------------------------------------------------------- #
st.markdown("## Start here")
c1, c2, c3 = st.columns(3)
with c1:
    ui.page_link("pages/1_Dataset_Explorer.py", label="1 · Load a dataset", icon="📊")
with c2:
    ui.page_link("pages/2_Model_Training.py", label="2 · Train a model", icon="🧪")
with c3:
    ui.page_link("pages/3_Bias_Audit.py", label="3 · Audit the bias", icon="🔍")

with st.expander("Recommended demo path (5 minutes)"):
    st.markdown(
        """
1. **Dataset Explorer** → Adult Income, sensitive attribute `sex`, 10 000 rows → *Confirm*.
2. **Model Training** → keep defaults, train *Logistic Regression* and *Random Forest*.
3. **Bias Audit** → note the selection-rate gap and which metrics are flagged.
4. **Bias Mitigation** → apply *Reweighing*, then *Exponentiated Gradient — Demographic Parity*.
5. **Comparison & Insights** → move the fairness-metric selector and read the trade-off.
6. **Report & Export** → download the comparison table and the Markdown summary.
        """
    )

ui.callout(
    "<b>Ethics.</b> COMPAS results are shown for teaching purposes only. Fairness metrics "
    "are diagnostics, not certificates: a model that passes every band can still be unjust "
    "in ways these metrics cannot see.",
    kind="danger",
)

ui.footer()
