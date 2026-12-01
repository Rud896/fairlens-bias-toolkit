"""
2_Model_Training.py
-------------------
Configure preprocessing, train the baseline classifiers and evaluate them with
standard ML metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src import ui
from src import visualizations as viz
from src.bias_audit import audit_model
from src.model_training import (
    CLASS_WEIGHT_OPTIONS,
    MODEL_CATALOG,
    evaluate_bundle,
    feature_importance,
    metrics_table,
    save_bundle,
    train_baseline,
)
from src.preprocessing import (
    ENCODINGS,
    SAMPLERS,
    SCALERS,
    PrepConfig,
    group_imbalance_report,
    imbalance_report,
    split_dataset,
)

ui.setup_page("Model Training", "🧪")
ui.page_header(
    "Model Training",
    "One deterministic split, reusable preprocessing, two lightweight classifiers. "
    "Baseline and every mitigation later reuse this exact split, which is what makes "
    "the before/after comparison valid.",
    eyebrow="Step 2 of 7",
)

if not ui.require(
    ["model_frame", "target_col", "sensitive_col"],
    "No dataset configured yet. Load a dataset and confirm the columns first.",
    hint_page="pages/1_Dataset_Explorer.py",
):
    ui.footer()
    st.stop()

ui.show_flash()

frame = st.session_state["model_frame"]
target_col = st.session_state["target_col"]
sensitive_col = st.session_state["sensitive_col"]
privileged = st.session_state["privileged_value"]
feature_default = [c for c in st.session_state.get("feature_cols", []) if c in frame.columns]
if not feature_default:
    feature_default = [c for c in frame.columns if c != target_col]

# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Preprocessing")
    test_size = st.slider("Test set size", 0.10, 0.40, 0.25, 0.05)
    seed = int(st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1))
    scaling = st.selectbox("Numerical scaling", list(SCALERS),
                           format_func=lambda k: SCALERS[k])
    encoding = st.selectbox("Categorical encoding", list(ENCODINGS),
                            format_func=lambda k: ENCODINGS[k])
    sampler = st.selectbox(
        "Training-time class balancing", list(SAMPLERS),
        format_func=lambda k: SAMPLERS[k],
        help="Applied only to the training split. SMOTE and resampling also appear as "
             "mitigation options later — here they are just a preprocessing choice.",
    )
    include_sensitive = st.checkbox(
        "Use the protected attribute as a feature", value=False,
        help="Off by default: using it directly is usually disallowed or bad practice.",
    )

    st.markdown("### Models")
    model_keys = st.multiselect(
        "Models to train",
        list(MODEL_CATALOG.keys()),
        default=list(MODEL_CATALOG.keys()),
        format_func=lambda k: MODEL_CATALOG[k]["label"],
    )

    with st.expander("Model hyper-parameters"):
        lr_c = st.slider("Logistic Regression — C (inverse regularisation)", 0.01, 10.0, 1.0, 0.01)
        rf_estimators = st.slider("Random Forest — trees", 50, 500, 200, 50)
        rf_depth = st.slider("Random Forest — max depth", 2, 30, 12, 1)
        rf_leaf = st.slider("Random Forest — min samples per leaf", 1, 50, 5, 1)
        class_weight_label = st.selectbox("Class weight", list(CLASS_WEIGHT_OPTIONS),
                                          format_func=lambda k: "none" if k == "none" else "balanced")

    features = st.multiselect(
        "Features", feature_default, default=feature_default,
        help="Change this to test whether a feature acts as a proxy for the protected attribute.",
    )
    train_clicked = st.button("Train models", type="primary", **ui.wide(),
                              disabled=not model_keys)

params = {
    "logistic_regression": {"C": lr_c, "max_iter": 1000,
                            "class_weight": CLASS_WEIGHT_OPTIONS[class_weight_label]},
    "random_forest": {"n_estimators": rf_estimators, "max_depth": rf_depth,
                      "min_samples_leaf": rf_leaf,
                      "class_weight": CLASS_WEIGHT_OPTIONS[class_weight_label]},
}

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
if train_clicked:
    try:
        config = PrepConfig(
            test_size=test_size, random_state=seed, scaling=scaling,
            encoding=encoding, include_sensitive=include_sensitive, sampler=sampler,
        )
        with st.spinner("Splitting, fitting preprocessing and training models …"):
            prepared = split_dataset(
                frame, target_col, sensitive_col, feature_columns=features, config=config
            )
            bundles, audits = {}, {}
            for key in model_keys:
                bundle = train_baseline(prepared, key, params.get(key))
                audits[key] = audit_model(
                    bundle, prepared, sensitive_col, privileged,
                    dataset_label=st.session_state.get("dataset_label", ""),
                )
                bundles[key] = bundle
                save_bundle(
                    bundle,
                    f"{st.session_state.get('dataset_key', 'data')}_{key}_"
                    f"{sensitive_col}_{seed}.joblib",
                )

        st.session_state.update({
            "prep_config": config,
            "prepared": prepared,
            "baseline_models": bundles,
            "audits": audits,
            "audit_context": (sensitive_col, str(privileged)),
            "active_model": model_keys[0],
            "active_model_label": MODEL_CATALOG[model_keys[0]]["label"],
            "model_params": params,
            "mitigation_results": {},
        })
        ui.flash(f"Trained {len(bundles)} model(s) on {prepared.n_train:,} rows "
                 f"and evaluated on {prepared.n_test:,} held-out rows.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Training failed: {exc}")
        st.exception(exc)
    else:
        # rerun so the sidebar summary reflects the trained model
        st.rerun()

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
prepared = st.session_state.get("prepared")
bundles = st.session_state.get("baseline_models") or {}
if prepared is None or not bundles:
    st.markdown("### Not trained yet")
    ui.callout(
        "Choose at least one model in the sidebar and press <b>Train models</b>. "
        "Training takes a few seconds per model on the default sample size.",
    )
    st.markdown("**How the split is built**")
    ui.workflow_steps([
        ("Clean", "drop rows without a target, remove exact duplicates"),
        ("Split", "stratified train/test split with one fixed seed"),
        ("Encode", "median/ most-frequent imputation, one-hot or ordinal"),
        ("Fit", "preprocessing is fitted only on the training half"),
    ])
    ui.footer()
    st.stop()

ui.tiles([
    {"label": "Train rows", "value": f"{prepared.n_train:,}"},
    {"label": "Test rows", "value": f"{prepared.n_test:,}"},
    {"label": "Features", "value": len(prepared.feature_columns)},
    {"label": "Protected attribute", "value": sensitive_col,
     "note": f"reference group: {privileged}"},
])

for note in prepared.notes:
    ui.callout(note)
if prepared.dropped_duplicates:
    st.caption(f"{prepared.dropped_duplicates} duplicate rows were removed before splitting.")

st.markdown("## Evaluation")
tabs = st.tabs([MODEL_CATALOG[k]["label"] for k in bundles])
for tab, key in zip(tabs, bundles):
    bundle = bundles[key]
    metrics = evaluate_bundle(bundle, prepared)
    audit = st.session_state.get("audits", {}).get(key)
    with tab:
        st.caption(MODEL_CATALOG[key]["blurb"])
        ui.tiles([
            {"label": "Accuracy", "value": ui.fmt(metrics["accuracy"])},
            {"label": "Precision", "value": ui.fmt(metrics["precision"])},
            {"label": "Recall", "value": ui.fmt(metrics["recall"])},
            {"label": "F1-score", "value": ui.fmt(metrics["f1"])},
            {"label": "ROC-AUC", "value": ui.fmt(metrics["roc_auc"])},
        ])

        left, right = st.columns([1, 1], gap="large")
        with left:
            ui.show_fig(viz.confusion_heatmap(metrics))
        with right:
            ui.show_fig(viz.roc_curve_chart(metrics, MODEL_CATALOG[key]["label"]))

        importance = feature_importance(bundle)
        if not importance.empty:
            st.markdown("**Feature importances**")
            ui.show_fig(viz.feature_importance_chart(importance))
            top = importance.iloc[0]
            st.caption(
                f"Strongest signal: `{top['feature']}` ({top['importance']:.3f}). If this "
                "column is a proxy for the protected attribute, part of the disparity may "
                "come from it."
            )
        else:
            st.info("Feature importances are not available for this model type.")

        if audit is not None:
            st.markdown("**First fairness check** (details on the Bias Audit page)")
            ui.show_df(audit.report.to_frame(), height=210)
            ui.page_link("pages/3_Bias_Audit.py", label="Open the full bias audit →")

st.markdown("## Data balance")
b1, b2 = st.columns(2, gap="large")
with b1:
    imb = imbalance_report(prepared.y_train)
    ui.tiles([
        {"label": "Positive share", "value": ui.fmt(imb["shares"].get(1, float("nan")), pct=True)},
        {"label": "Majority / minority", "value": f"{imb['ratio']:.2f}×"},
        {"label": "Imbalanced?", "value": "yes" if imb["imbalanced"] else "no"},
    ])
    st.caption(
        "Class imbalance is not the same as group unfairness: balancing the label can "
        "still leave (or widen) a gap between protected groups."
    )
with b2:
    rates = group_imbalance_report(prepared.y_train, prepared.sensitive_train)
    ui.show_fig(viz.group_base_rates(rates))

with st.expander("Preprocessing summary"):
    ui.show_df(prepared.summary())

ui.footer()
