"""
7_Report_Export.py
------------------
Download everything the experiment produced: metrics, comparison, group tables,
trade-off data, an experiment JSON, chart HTML files and a Markdown summary.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import ui
from src import visualizations as viz
from src.bias_audit import audit_model
from src.comparison import tradeoff_frame
from src.mitigation import TECHNIQUES
from src.model_training import MODEL_CATALOG, list_saved_models
from src.report_generator import (
    chart_html,
    comparison_csv,
    experiment_json,
    group_table_csv,
    metrics_csv,
    summary_markdown,
    tradeoff_csv,
)

ui.setup_page("Report & Export", "📄")
ui.page_header(
    "Report & Export",
    "A consistent snapshot of the experiment: what was trained, how it was split, what "
    "the audit found, what changed after mitigation, and the files to hand in.",
    eyebrow="Step 7 of 7",
)

if not ui.require(
    ["prepared", "baseline_models"],
    "Train a baseline model first — the report is generated from your experiment.",
    hint_page="pages/2_Model_Training.py",
):
    ui.footer()
    st.stop()

prepared = st.session_state["prepared"]
bundles = st.session_state["baseline_models"]
results = st.session_state.get("mitigation_results", {})
sensitive = st.session_state.get("audit_sensitive", st.session_state["sensitive_col"])
privileged = st.session_state.get("audit_privileged", st.session_state["privileged_value"])
dataset_label = st.session_state.get("dataset_label", "dataset")
baseline_key = st.session_state.get("active_model", list(bundles)[0])

baseline_audit = audit_model(
    bundles[baseline_key], prepared, sensitive, privileged, dataset_label=dataset_label
)

stamp = datetime.now().strftime("%Y%m%d-%H%M")
slug = f"{st.session_state.get('dataset_key', 'data')}-{sensitive}".lower().replace(" ", "-")

# --------------------------------------------------------------------------- #
# Experiment card
# --------------------------------------------------------------------------- #
st.markdown("## Experiment")
ui.tiles([
    {"label": "Dataset", "value": dataset_label},
    {"label": "Protected attribute", "value": sensitive, "note": f"reference: {privileged}"},
    {"label": "Train / test", "value": f"{prepared.n_train:,} / {prepared.n_test:,}"},
    {"label": "Seed", "value": prepared.config.random_state},
    {"label": "Techniques run", "value": len(results)},
])

setup_frame = pd.DataFrame(
    {
        "setting": ["Target column", "Positive class", "Model", "Features",
                    "Scaling", "Encoding", "Sampler", "Test size"],
        "value": [
            st.session_state.get("target_col", "—"),
            str(st.session_state.get("positive_label", "—")),
            MODEL_CATALOG.get(baseline_key, {}).get("label", baseline_key),
            len(prepared.feature_columns),
            prepared.config.scaling,
            prepared.config.encoding,
            prepared.config.sampler,
            f"{prepared.config.test_size:.0%}",
        ],
    }
)
ui.show_df(setup_frame)

st.markdown("### Baseline performance and fairness")
ui.show_df(baseline_audit.report.to_frame())
ui.show_df(baseline_audit.group_table[["group", "n", "base_rate", "selection_rate",
                                       "tpr", "fpr", "precision", "accuracy"]])

if results:
    st.markdown("### Mitigation results")
    ui.show_df(pd.DataFrame([r.to_row() for r in results.values()]))

# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
st.markdown("## Downloads")

all_audits = {"baseline": baseline_audit}
for key, result in results.items():
    all_audits[TECHNIQUES[key]["label"]] = result.audit

summary_md = summary_markdown(
    dataset_label, sensitive, privileged, baseline_audit, results,
    fairness_metric=st.session_state.get("fairness_metric", "dpd"), prepared=prepared,
)

d1, d2, d3 = st.columns(3, gap="large")
with d1:
    st.markdown("**Metrics**")
    st.download_button(
        "Metrics CSV (all models)",
        metrics_csv(all_audits), f"fairlens-metrics-{slug}.csv", "text/csv",
        **ui.wide(),
    )
    st.download_button(
        "Group table CSV (baseline)",
        group_table_csv(baseline_audit), f"fairlens-groups-{slug}.csv", "text/csv",
        **ui.wide(),
    )
    if results:
        st.download_button(
            "Comparison CSV (baseline vs mitigated)",
            comparison_csv(baseline_audit, results), f"fairlens-comparison-{slug}.csv",
            "text/csv", **ui.wide(),
        )

with d2:
    st.markdown("**Report files**")
    st.download_button(
        "Markdown summary",
        summary_md.encode("utf-8"), f"fairlens-summary-{slug}.md", "text/markdown",
        **ui.wide(),
    )
    st.download_button(
        "Experiment JSON (full record)",
        experiment_json(dataset_label, sensitive, privileged, baseline_audit, results,
                        prepared=prepared,
                        extra={"tool_version": "1.0.0", "generated": stamp}),
        f"fairlens-experiment-{slug}.json", "application/json", **ui.wide(),
    )
    if results:
        st.download_button(
            "Trade-off CSV",
            tradeoff_csv(baseline_audit, results,
                         st.session_state.get("fairness_metric", "dpd")),
            f"fairlens-tradeoff-{slug}.csv", "text/csv", **ui.wide(),
        )

with d3:
    st.markdown("**Charts (HTML, interactive)**")
    st.download_button(
        "Fairness status chart",
        chart_html(viz.fairness_metric_bars(baseline_audit)),
        f"fairlens-fairness-{slug}.html", "text/html", **ui.wide(),
    )
    st.download_button(
        "Group rates chart",
        chart_html(viz.group_rate_comparison(baseline_audit)),
        f"fairlens-groups-chart-{slug}.html", "text/html", **ui.wide(),
    )
    if results:
        metric = st.session_state.get("fairness_metric", "dpd")
        st.download_button(
            "Trade-off chart",
            chart_html(viz.tradeoff_scatter(tradeoff_frame(results, baseline_audit, metric), metric)),
            f"fairlens-tradeoff-{slug}.html", "text/html", **ui.wide(),
        )

# --------------------------------------------------------------------------- #
# Markdown preview
# --------------------------------------------------------------------------- #
st.markdown("## Report preview")
with st.expander("Generated Markdown summary", expanded=False):
    st.markdown(summary_md)
st.code(summary_md[:3000], language="markdown")

# --------------------------------------------------------------------------- #
# Saved models + notes
# --------------------------------------------------------------------------- #
st.markdown("## Saved models")
saved = list_saved_models()
if saved:
    st.caption("Trained bundles are written to `models/` with joblib so a run can be "
               "reloaded without retraining.")
    st.code("\n".join(saved), language="text")
else:
    st.caption("No model files found in `models/` yet.")

ui.callout(
    "<b>Reproducibility.</b> Keep the seed, test size, feature list and preprocessing "
    "settings in the report. Any change to them changes the numbers, and a comparison is "
    "only valid when baseline and mitigation share the split.",
)
ui.callout(
    "<b>What this report is not.</b> It is not a fairness certification. It documents one "
    "model, one protected attribute, one split and four metrics. Other attributes, "
    "intersectional groups and other metrics can tell a different story.",
    kind="warn",
)

ui.footer()
