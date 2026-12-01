"""
3_Bias_Audit.py
---------------
The dedicated bias-audit page: all four metrics, per-group comparison, and a
traffic-light review status for each metric.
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
from src.fairness_metrics import METRIC_INFO
from src.model_training import MODEL_CATALOG

ui.setup_page("Bias Audit", "🔍")
ui.page_header(
    "Bias Audit",
    "Who gets the positive prediction, who gets it correctly, and how far apart are "
    "the groups? Every metric below is computed on the held-out test split.",
    eyebrow="Step 3 of 7",
)

if not ui.require(
    ["prepared", "baseline_models"],
    "No trained model yet. Train a baseline model first.",
    hint_page="pages/2_Model_Training.py",
):
    ui.footer()
    st.stop()

prepared = st.session_state["prepared"]
bundles = st.session_state["baseline_models"]

# --------------------------------------------------------------------------- #
# Audit configuration
# --------------------------------------------------------------------------- #
c1, c2, c3 = st.columns([1, 1, 1.2], gap="large")
with c1:
    model_key = st.selectbox(
        "Model to audit", list(bundles),
        format_func=lambda k: MODEL_CATALOG.get(k, {}).get("label", k),
    )
with c2:
    sensitive_options = [c for c in prepared.sensitive_columns]
    default_sensitive = st.session_state.get("sensitive_col", sensitive_options[0])
    sensitive_col = st.selectbox(
        "Protected attribute", sensitive_options,
        index=sensitive_options.index(default_sensitive) if default_sensitive in sensitive_options else 0,
        help="Any low-cardinality column carried through the same split can be audited.",
    )
with c3:
    groups = sorted(prepared.sensitive_all_test[sensitive_col].astype(str).unique().tolist())
    default_priv = st.session_state.get("privileged_value", groups[0])
    privileged = st.selectbox(
        "Reference (privileged) group", groups,
        index=groups.index(default_priv) if default_priv in groups else 0,
        help="Disparities are measured relative to this group.",
    )

bundle = bundles[model_key]
audit = audit_model(
    bundle, prepared, sensitive_col, privileged,
    dataset_label=st.session_state.get("dataset_label", ""),
)

st.session_state["audits"] = {**st.session_state.get("audits", {}), model_key: audit}
st.session_state["audit_context"] = (sensitive_col, str(privileged))
st.session_state["audit_sensitive"] = sensitive_col
st.session_state["audit_privileged"] = str(privileged)

st.caption(
    f"Model **{bundle.label}** · dataset **{st.session_state.get('dataset_label', '—')}** · "
    f"{prepared.n_test:,} test rows · privileged group `{privileged}`"
)

# --------------------------------------------------------------------------- #
# Headline
# --------------------------------------------------------------------------- #
st.markdown("## Fairness status")
ui.callout(f"<b>{audit.headline()}</b> {audit.model_label} on '{sensitive_col}'.")

metrics = audit.metrics
tile_specs = []
for key in ("dpd", "dir", "eod", "eodds"):
    tile_specs.append({
        "label": METRIC_INFO[key]["short"],
        "value": ui.fmt(metrics.get(key), digits=3),
        "note": ui.STATUS_TEXT.get(audit.statuses.get(key), ""),
    })
ui.tiles(tile_specs)

left, right = st.columns([1.1, 1], gap="large")
with left:
    ui.show_fig(viz.fairness_metric_bars(audit))
with right:
    ui.show_fig(viz.group_rate_comparison(audit))

st.markdown("## Metric detail")
ui.show_df(audit.report.to_frame())

for key, info in METRIC_INFO.items():
    status = audit.statuses.get(key, "unknown")
    value = metrics.get(key)
    label = f"{info['short']} — {info['name']}: {ui.fmt(value, digits=3)}  ·  {ui.STATUS_TEXT.get(status, '')}"
    with st.expander(label):
        st.markdown(f"**Formula.** `{info['formula']}`")
        st.markdown(f"**In plain language.** {info['plain']}")
        st.markdown(f"**Review band.** {info['fair_when']}")
        if key in ("dpd", "eod", "eodds") and value == value and value < 0:
            st.info(
                "The value is negative, so the unprivileged group is on the lower side "
                "of this comparison (it receives fewer positive predictions, or is found "
                "less often among true positives)."
            )
        elif key == "dir" and value == value and value < 1:
            st.info("Below 1.0: the unprivileged group is selected at a lower rate.")

# --------------------------------------------------------------------------- #
# Group-level analysis
# --------------------------------------------------------------------------- #
st.markdown("## Group-level analysis")
st.caption(
    f"Privileged group = `{privileged}`. 'Selection rate' is the share of the group the "
    "model predicts positive; TPR/FPR are computed against the true labels."
)

from src.bias_audit import group_comparison_frame  # local import keeps page fast

group_frame = group_comparison_frame(
    prepared.y_test, audit.performance["y_pred"],
    prepared.sensitive_all_test[sensitive_col], privileged,
)
display_cols = ["group", "n", "share", "base_rate", "selection_rate", "tpr", "fpr",
                "precision", "recall", "accuracy", "selection_rate_gap", "tpr_gap"]
ui.show_df(group_frame[[c for c in display_cols if c in group_frame.columns]])

g1, g2 = st.columns(2, gap="large")
with g1:
    ui.show_fig(viz.group_error_rates(audit))
with g2:
    ui.show_fig(viz.group_base_rates(group_frame))

# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
st.markdown("## What this means")
for insight in audit.insights:
    st.markdown(f"- {insight}")

if audit.report.notes:
    for note in audit.report.notes:
        ui.callout(note, kind="warn")

ui.callout(
    "<b>Read this as a diagnostic, not a verdict.</b> These bands (|DPD| ≤ 0.05, DIR ≥ 0.80, "
    "|EOD| ≤ 0.05, |EOds| ≤ 0.10) are project conveniences. Whether a disparity is "
    "acceptable depends on the domain, the law, the data collection process and who bears "
    "the cost of an error. A model inside every band can still be unfair in ways these "
    "metrics cannot see.",
    kind="warn",
)

with st.expander("Why the metrics can disagree"):
    st.markdown(
        """
Each metric encodes a different idea of fairness:

* **Demographic parity** ignores ground truth entirely — it only asks whether the
  acceptance rate is equal.
* **Equal opportunity** asks whether qualified people are found equally often (TPR).
* **Equalized odds** additionally requires equal false-positive rates.

When groups have different base rates, equalized odds and demographic parity generally
cannot both hold at the same time (Chouldechova, 2017; Kleinberg et al., 2017). Choosing
a metric is therefore a policy decision, not a technical one.
        """
    )

with st.expander("Statistical caution"):
    st.markdown(
        """
Small groups produce unstable rates: a 30-row group can move by 10 points because of a
handful of predictions. Always look at the group size column, and prefer larger samples
or confidence intervals before drawing strong conclusions. FairLens reports raw rates
without intervals, which is a documented limitation.
        """
    )

ui.page_link("pages/4_Bias_Mitigation.py", label="Next: mitigate the bias →")
ui.footer()
