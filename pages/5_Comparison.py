"""
5_Comparison.py
---------------
Before/after comparison across every mitigation, plus the fairness–accuracy
trade-off and automatic insights.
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
from src.comparison import (
    METRIC_LABELS,
    MitigationResult,
    comparison_frame,
    comparison_table,
    generate_insights,
    summary_table,
    threshold_check,
    tradeoff_frame,
)
from src.fairness_metrics import METRIC_INFO
from src.mitigation import TECHNIQUES

ui.setup_page("Comparison & Insights", "📈")
ui.page_header(
    "Comparison & Insights",
    "Put every technique on the same axes. Fairness gains are real only if you also "
    "see what they cost: the trade-off chart is the core deliverable of this project.",
    eyebrow="Step 5 of 7",
)

if not ui.require(
    ["prepared", "baseline_models"],
    "Train a baseline model first.",
    hint_page="pages/2_Model_Training.py",
):
    ui.footer()
    st.stop()

prepared = st.session_state["prepared"]
bundles = st.session_state["baseline_models"]
results: dict[str, MitigationResult] = st.session_state.get("mitigation_results", {})
sensitive = st.session_state.get("audit_sensitive", st.session_state["sensitive_col"])
privileged = st.session_state.get("audit_privileged", st.session_state["privileged_value"])
baseline_key = st.session_state.get("active_model", list(bundles)[0])

baseline_audit = audit_model(
    bundles[baseline_key], prepared, sensitive, privileged,
    dataset_label=st.session_state.get("dataset_label", ""),
)

if not results:
    ui.callout(
        "No mitigation has been applied yet, so there is nothing to compare. "
        "Apply at least one technique first — that is where the interesting numbers are.",
        kind="warn",
    )
    ui.page_link("pages/4_Bias_Mitigation.py", label="Go to Bias Mitigation →")
    ui.footer()
    st.stop()

# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #
c1, c2, c3 = st.columns([1, 1, 1.4], gap="large")
with c1:
    fairness_metric = st.selectbox(
        "Fairness metric on the X-axis", ["dpd", "dir", "eod", "eodds"],
        format_func=lambda k: METRIC_INFO[k]["short"],
    )
with c2:
    threshold = st.number_input(
        "Review threshold for this metric", min_value=0.0, max_value=1.0,
        value=0.05 if fairness_metric != "dir" else 0.80, step=0.01,
        help="A method 'meets' the threshold when the disparity stays inside it.",
    )
with c3:
    st.caption(
        f"Comparing on protected attribute **{sensitive}** (reference group "
        f"**{privileged}**), model **{baseline_audit.model_label}**."
    )

tradeoff = tradeoff_frame(results, baseline_audit, fairness_metric)
comparison_all = comparison_frame(results, baseline_audit)

# --------------------------------------------------------------------------- #
# Headline tiles
# --------------------------------------------------------------------------- #
best_acc = tradeoff.loc[tradeoff["accuracy"].idxmax()]
improved = tradeoff.loc[tradeoff["technique"] != "baseline"]
best_fair = improved.loc[improved["disparity"].idxmin()] if not improved.empty else None

ui.tiles([
    {"label": "Baseline accuracy", "value": ui.fmt(baseline_audit.performance.get("accuracy")),
     "note": f"{METRIC_INFO[fairness_metric]['short']} {ui.fmt(baseline_audit.metrics.get(fairness_metric), 3)}"},
    {"label": "Highest accuracy", "value": ui.fmt(best_acc["accuracy"]),
     "note": str(best_acc["label"])},
    {"label": "Lowest disparity", "value": ui.fmt(best_fair["disparity"], 3) if best_fair is not None else "–",
     "note": str(best_fair["label"]) if best_fair is not None else ""},
    {"label": "Techniques compared", "value": len(results)},
])

# --------------------------------------------------------------------------- #
# Trade-off
# --------------------------------------------------------------------------- #
st.markdown("## Fairness–accuracy trade-off")
ui.show_fig(viz.tradeoff_scatter(tradeoff, fairness_metric))

ui.callout(
    "Read the chart like this: moving left means fairer on the chosen metric, moving up "
    "means more accurate. A point that is both left and up dominates the baseline. "
    "There is usually no single 'best' point — the acceptable trade-off is a decision, "
    "not a computation.",
)

ui.show_df(tradeoff)

st.markdown("### Summary")
summary = summary_table(results, baseline_audit, fairness_metric)
ui.show_df(summary, hide_index=True)

st.markdown("### Change per technique")
ui.show_fig(viz.metric_delta_heatmap(comparison_all))

# --------------------------------------------------------------------------- #
# Detail for one technique
# --------------------------------------------------------------------------- #
st.markdown("## Before vs after in detail")
selected = st.selectbox(
    "Technique", list(results), format_func=lambda k: TECHNIQUES[k]["label"]
)
result = results[selected]
mitigated_audit = result.audit

table = comparison_table(baseline_audit, mitigated_audit)
st.markdown(f"**Baseline ({baseline_audit.model_label}) vs {TECHNIQUES[selected]['label']}**")
ui.show_df(table)

d1, d2 = st.columns(2, gap="large")
with d1:
    ui.show_fig(viz.group_before_after(baseline_audit, mitigated_audit))
with d2:
    ui.show_fig(viz.before_after_metrics(baseline_audit, mitigated_audit))

d3, d4 = st.columns(2, gap="large")
with d3:
    ui.show_fig(viz.before_after_accuracy(baseline_audit, mitigated_audit))
with d4:
    ui.show_fig(viz.tpr_fpr_before_after(baseline_audit, mitigated_audit))

# --------------------------------------------------------------------------- #
# Insights
# --------------------------------------------------------------------------- #
st.markdown("## Automatic insights")
for insight in generate_insights(results, baseline_audit, fairness_metric):
    st.markdown(f"- {insight}")

meets = threshold_check(mitigated_audit, fairness_metric, threshold)
ui.callout(
    f"<b>{TECHNIQUES[selected]['label']}</b> "
    f"{'meets' if meets else 'does not meet'} the {METRIC_INFO[fairness_metric]['short']} "
    f"threshold of {threshold:.2f} on this test split "
    f"(value {ui.fmt(mitigated_audit.metrics.get(fairness_metric), 3)}).",
    kind="ok" if meets else "warn",
)

st.markdown("### How to present this")
st.markdown(
    """
1. Report the baseline disparity **and** its performance.
2. Report what the mitigation changed on the *same* test split.
3. State the cost explicitly (accuracy, F1, or recall lost).
4. Say which metric you prioritised and why that matches the deployment context.
5. Note that the test split is finite: differences smaller than ~1–2 points may not
   survive resampling.
    """
)

ui.page_link("pages/6_NLP_Bias_Lab.py", label="Next: NLP bias lab (optional) →")
ui.footer()
