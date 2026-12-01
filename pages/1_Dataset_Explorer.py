"""
1_Dataset_Explorer.py
---------------------
Load a benchmark dataset or your own CSV, inspect its quality, and configure the
target / protected attribute for the rest of the workflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import ui
from src.data_loader import (
    DATASET_CATALOG,
    DatasetUnavailable,
    class_distribution,
    describe_frame,
    encode_target,
    load_dataset,
    load_uploaded_csv,
    sensitive_distribution,
    suggested_sensitive_columns,
)
from src import visualizations as viz

ui.setup_page("Dataset Explorer", "📊")
ui.page_header(
    "Dataset Explorer",
    "Load one of the three public benchmarks, or upload your own CSV. Inspect the "
    "class balance, missing values and group distribution before training anything.",
    eyebrow="Step 1 of 7",
)
ui.show_flash()

BENCHMARK_KEYS = list(DATASET_CATALOG.keys())
SAMPLE_CHOICES = {"2 000 rows (fast)": 2000, "5 000 rows": 5000, "10 000 rows (default)": 10000,
                  "25 000 rows": 25000, "All rows": None}


# --------------------------------------------------------------------------- #
# Sidebar: data source
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Data source")
    source = st.radio("Where should the data come from?",
                      ["Benchmark dataset", "Upload CSV"], label_visibility="collapsed")

    load_clicked = False
    if source == "Benchmark dataset":
        key = st.selectbox(
            "Dataset", BENCHMARK_KEYS,
            format_func=lambda k: DATASET_CATALOG[k]["label"],
        )
        st.caption(DATASET_CATALOG[key]["why"])
        sample_label = st.selectbox(
            "Rows to load", list(SAMPLE_CHOICES),
            index=list(SAMPLE_CHOICES).index("10 000 rows (default)"),
        )
        load_clicked = st.button("Load dataset", type="primary", **ui.wide())
        uploaded = None
    else:
        uploaded = st.file_uploader("CSV file", type=["csv"])
        key = "custom"
        load_clicked = st.button("Load CSV", type="primary", disabled=uploaded is None,
                                 **ui.wide())
        sample_label = "All rows"
        st.caption("The file is parsed locally. Nothing is uploaded anywhere.")

# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
if load_clicked:
    try:
        if source == "Benchmark dataset":
            spec = load_dataset(key, sample=SAMPLE_CHOICES[sample_label])
        else:
            if uploaded is None:
                st.error("Choose a CSV file first.")
                st.stop()
            spec = load_uploaded_csv(uploaded)

        st.session_state["dataset_spec"] = spec
        st.session_state["dataset_key"] = spec.key
        st.session_state["dataset_label"] = spec.name
        st.session_state["frame"] = spec.frame
        st.session_state["dataset_source"] = source
        ui.flash(
            f"Loaded **{spec.name}** — {spec.n_rows:,} rows × {spec.n_cols} columns."
        )
    except DatasetUnavailable as exc:
        st.error(str(exc))
        st.info(
            "You can still continue: open **Upload CSV** in the sidebar and load your "
            "own file with a binary target column."
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the dataset: {exc}")
    else:
        # rerun so the sidebar summary reflects the dataset just loaded
        st.rerun()

spec = st.session_state.get("dataset_spec")
if spec is None:
    st.markdown("### Nothing loaded yet")
    ui.callout(
        "Pick a dataset in the sidebar and press <b>Load dataset</b>. The three "
        "benchmark datasets are downloaded once from their public sources and cached "
        "in <code>data/raw/</code>, so later runs work offline.",
    )
    ui.show_df(pd.DataFrame(
        [{"Dataset": m["label"], "Task": m["task"], "Sensitive": m["sensitive"],
          "Size": m["size"]} for m in DATASET_CATALOG.values()]
    ))
    ui.footer()
    st.stop()

frame: pd.DataFrame = st.session_state["frame"]

# --------------------------------------------------------------------------- #
# Description
# --------------------------------------------------------------------------- #
st.markdown(f"### {spec.name}")
st.write(spec.description)
if spec.citation:
    st.caption(f"Source: {spec.citation}")
if spec.ethics_note:
    ui.callout(spec.ethics_note, kind="danger")

class_counts = frame[spec.target].astype(str).value_counts() if spec.target in frame else pd.Series(dtype=int)
missing = int(frame.isna().sum().sum())
sensitive_candidates = suggested_sensitive_columns(frame, spec.target)

ui.tiles([
    {"label": "Rows", "value": f"{spec.n_rows:,}"},
    {"label": "Columns", "value": spec.n_cols},
    {"label": "Missing cells", "value": f"{missing:,}"},
    {"label": "Classes", "value": len(class_counts)},
])

# --------------------------------------------------------------------------- #
# Defaults for the configuration widgets
# --------------------------------------------------------------------------- #
default_target = spec.target if spec.target in frame.columns else frame.columns[-1]
default_sensitive = next(
    (c for c in spec.sensitive_attributes if c in frame.columns),
    sensitive_candidates[0] if sensitive_candidates else frame.columns[0],
)
target_options = list(frame.columns)
sensitive_options = sensitive_candidates or list(frame.columns)

# --------------------------------------------------------------------------- #
# Column configuration
# --------------------------------------------------------------------------- #
st.markdown("## Column configuration")
st.caption(
    "These choices flow through the whole workflow: the model never sees the target, "
    "and the protected attribute is only used for the fairness analysis unless you "
    "explicitly include it as a feature."
)

c1, c2 = st.columns(2, gap="large")
with c1:
    target_col = st.selectbox(
        "Target column (what the model predicts)",
        target_options,
        index=target_options.index(default_target),
        help="The label column. It must be binary, or be reducible to binary.",
    )
    target_values = [v for v in pd.unique(frame[target_col].dropna())]
    positive_options = target_values[:20] if len(target_values) <= 20 else target_values[:20]
    default_positive = spec.positive_label if spec.positive_label in target_values else positive_options[0]
    positive_label = st.selectbox(
        "Positive class (the outcome the model should predict)",
        positive_options,
        index=positive_options.index(default_positive) if default_positive in positive_options else 0,
        help="All other values are treated as the negative class.",
    )

with c2:
    sensitive_col = st.selectbox(
        "Protected attribute (sensitive attribute)",
        sensitive_options,
        index=sensitive_options.index(default_sensitive) if default_sensitive in sensitive_options else 0,
        help="Low-cardinality columns are offered: gender, race, age band, etc.",
    )
    groups = sorted(pd.Series(frame[sensitive_col]).astype(str).dropna().unique().tolist())
    default_privileged = spec.privileged_values.get(sensitive_col, groups[0])
    privileged_value = st.selectbox(
        "Reference (privileged) group",
        groups,
        index=groups.index(default_privileged) if default_privileged in groups else 0,
        help="Every other group is compared against this one when computing disparities.",
    )

feature_default = [c for c in frame.columns if c != target_col]
feature_cols = st.multiselect(
    "Feature columns offered to the model",
    feature_default,
    default=feature_default,
    help="The protected attribute is removed automatically unless you opt in during training.",
)

with st.expander("Preview the data"):
    ui.show_df(frame.head(15), height=340)

d1, d2 = st.columns(2, gap="large")
with d1:
    st.markdown("**Class distribution**")
    ui.show_fig(viz.class_balance(class_distribution(frame, target_col)))
with d2:
    st.markdown(f"**Group distribution — {sensitive_col}**")
    ui.show_fig(viz.sensitive_breakdown(sensitive_distribution(frame, sensitive_col), sensitive_col))

with st.expander("Data quality report (per column)", expanded=False):
    ui.show_df(describe_frame(frame), height=420)

# --------------------------------------------------------------------------- #
# Confirm
# --------------------------------------------------------------------------- #
st.markdown("## Confirm the setup")
problems = []
if target_col == sensitive_col:
    problems.append("The target and the protected attribute must be different columns.")
if sensitive_col in feature_cols:
    st.info("The protected attribute is in the feature list — it will be withheld at "
            "training time unless you enable it explicitly.")
if len(groups) < 2:
    problems.append(f"'{sensitive_col}' has fewer than two groups, so no disparity can be measured.")
if not feature_cols:
    problems.append("Select at least one feature column.")

n_classes = frame[target_col].nunique(dropna=True)
if n_classes > 2:
    st.warning(
        f"The target has {n_classes} distinct values. It will be binarised as "
        f"'{positive_label}' = 1 and everything else = 0."
    )

for problem in problems:
    st.error(problem)

if st.button("Confirm and continue →", type="primary", disabled=bool(problems)):
    encoded = encode_target(frame, target_col, positive_label)
    if encoded[target_col].nunique() < 2:
        st.error("After encoding, the target has only one class. Choose another positive class.")
        st.stop()

    ui.clear_workflow(keep_dataset=False)
    st.session_state.update({
        "dataset_label": spec.name,
        "dataset_key": spec.key,
        "dataset_spec": spec,
        "frame": frame,                 # raw values, for inspection
        "model_frame": encoded,         # target replaced by 0/1 in place
        "target_col": target_col,
        "target_name": target_col,
        "positive_label": positive_label,
        "sensitive_col": sensitive_col,
        "privileged_value": str(privileged_value),
        "feature_cols": feature_cols,
        "sensitive_options": groups,
    })
    st.success(
        f"Ready: target **{target_col}** (positive = {positive_label}), protected "
        f"attribute **{sensitive_col}** (reference = {privileged_value})."
    )
    ui.page_link("pages/2_Model_Training.py", label="Next: train a baseline model →")

ui.footer()
