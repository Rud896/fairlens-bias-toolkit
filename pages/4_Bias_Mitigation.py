"""
4_Bias_Mitigation.py
--------------------
Choose a mitigation technique, apply it (real training / real thresholds) and see
the immediate before/after effect.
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
from src import visualizations as viz
from src.bias_audit import audit_model
from src.comparison import MitigationResult, comparison_table
from src.mitigation import CATEGORY_LABELS, TECHNIQUES, apply_mitigation, available_techniques
from src.model_training import MODEL_CATALOG

ui.setup_page("Bias Mitigation", "🛠️")
ui.page_header(
    "Bias Mitigation",
    "Three families of techniques: change the training data, change the training "
    "objective, or change the decision threshold. Each one is really trained and "
    "really evaluated — the numbers are never simulated.",
    eyebrow="Step 4 of 7",
)

if not ui.require(
    ["prepared", "baseline_models"],
    "Train a baseline model before applying mitigation.",
    hint_page="pages/2_Model_Training.py",
):
    ui.footer()
    st.stop()

prepared = st.session_state["prepared"]
bundles = st.session_state["baseline_models"]
results: dict[str, MitigationResult] = st.session_state.get("mitigation_results", {})

audit_sensitive = st.session_state.get("audit_sensitive", st.session_state["sensitive_col"])
audit_privileged = st.session_state.get("audit_privileged", st.session_state["privileged_value"])
baseline_key = st.session_state.get("active_model", list(bundles)[0])
baseline_bundle = bundles[baseline_key]
baseline_audit = audit_model(
    baseline_bundle, prepared, audit_sensitive, audit_privileged,
    dataset_label=st.session_state.get("dataset_label", ""),
)

# --------------------------------------------------------------------------- #
# Context strip
# --------------------------------------------------------------------------- #
ui.tiles([
    {"label": "Baseline model", "value": MODEL_CATALOG.get(baseline_key, {}).get("label", baseline_key)},
    {"label": "Accuracy", "value": ui.fmt(baseline_audit.performance.get("accuracy"))},
    {"label": "DPD", "value": ui.fmt(baseline_audit.metrics.get("dpd"), 3)},
    {"label": "DIR", "value": ui.fmt(baseline_audit.metrics.get("dir"), 3)},
    {"label": "Audited on", "value": audit_sensitive, "note": f"reference: {audit_privileged}"},
])

st.caption(
    "The protected attribute is passed to a mitigation only as a constraint or a "
    "post-processing input — never as a model feature."
)

# --------------------------------------------------------------------------- #
# Technique selection
# --------------------------------------------------------------------------- #
st.markdown("## Choose a technique")
category_tabs = st.tabs([CATEGORY_LABELS[c] for c in ("pre", "in", "post")])
chosen_technique = None

for tab, category in zip(category_tabs, ("pre", "in", "post")):
    with tab:
        options = available_techniques(category)
        technique = st.radio(
            "Technique", options,
            format_func=lambda k: TECHNIQUES[k]["label"],
            label_visibility="collapsed", key=f"technique_{category}",
        )
        info = TECHNIQUES[technique]
        st.markdown(f"**{info['label']}** — {info['explain']}")
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.caption(f"**How it works.** {info['how']}")
        with col_b:
            st.caption(f"**When to use it.** {info['use_when']}")
        ui.callout(f"<b>Limitations.</b> {info['limits']}", kind="warn")

        if st.button(f"Apply {info['label']}", type="primary", key=f"apply_{technique}"):
            chosen_technique = technique

# technique-specific options
model_key = st.selectbox(
    "Model to mitigate", list(bundles),
    format_func=lambda k: MODEL_CATALOG.get(k, {}).get("label", k),
    help="The technique is applied to this trained configuration.",
)
eps = st.slider(
    "Constraint strength ε (in-processing only)", 0.005, 0.100, 0.010, 0.005,
    help="Smaller ε = tighter fairness constraint, usually larger accuracy cost.",
)

if chosen_technique:
    with st.spinner(f"Training with {TECHNIQUES[chosen_technique]['label']} …"):
        try:
            bundle, plan = apply_mitigation(
                chosen_technique, prepared, model_key,
                st.session_state.get("model_params", {}).get(model_key),
                privileged_value=audit_privileged, eps=eps,
            )
            mitigated_audit = audit_model(
                bundle, prepared, audit_sensitive, audit_privileged,
                dataset_label=st.session_state.get("dataset_label", ""),
            )
            results[chosen_technique] = MitigationResult(
                technique=chosen_technique,
                category=TECHNIQUES[chosen_technique]["category"],
                bundle=bundle,
                audit=mitigated_audit,
                plan_note=plan.description,
                fit_seconds=bundle.fit_seconds,
                extra=dict(bundle.meta),
            )
            st.session_state["mitigation_results"] = results
            st.success(f"{TECHNIQUES[chosen_technique]['label']} applied and evaluated.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Mitigation failed: {exc}")
            st.exception(exc)

if not results:
    st.markdown("### No mitigation applied yet")
    st.caption("Pick one technique above and press its apply button.")
    st.markdown("**Suggested first run** — Reweighing, then Exponentiated Gradient — "
                "Demographic Parity, so you can compare a data-level and a model-level fix.")
    ui.footer()
    st.stop()

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
st.markdown("## Applied techniques")
ui.show_df(pd.DataFrame([r.to_row() for r in results.values()]))

selected = st.selectbox(
    "Inspect a result", list(results),
    format_func=lambda k: TECHNIQUES[k]["label"],
)
result = results[selected]
mitigated_audit = result.audit

ui.tiles([
    {"label": "Accuracy", "value": ui.fmt(mitigated_audit.performance.get("accuracy")),
     "note": f"baseline {ui.fmt(baseline_audit.performance.get('accuracy'))}"},
    {"label": "DPD", "value": ui.fmt(mitigated_audit.metrics.get("dpd"), 3),
     "note": f"baseline {ui.fmt(baseline_audit.metrics.get('dpd'), 3)}"},
    {"label": "DIR", "value": ui.fmt(mitigated_audit.metrics.get("dir"), 3),
     "note": f"baseline {ui.fmt(baseline_audit.metrics.get('dir'), 3)}"},
    {"label": "EOD", "value": ui.fmt(mitigated_audit.metrics.get("eod"), 3),
     "note": f"baseline {ui.fmt(baseline_audit.metrics.get('eod'), 3)}"},
    {"label": "EOds", "value": ui.fmt(mitigated_audit.metrics.get("eodds"), 3),
     "note": f"baseline {ui.fmt(baseline_audit.metrics.get('eodds'), 3)}"},
])

if result.plan_note:
    st.caption(result.plan_note)

st.markdown("### Baseline vs mitigated")
table = comparison_table(baseline_audit, mitigated_audit)
ui.show_df(table)

c1, c2 = st.columns(2, gap="large")
with c1:
    ui.show_fig(viz.before_after_metrics(baseline_audit, mitigated_audit))
with c2:
    ui.show_fig(viz.before_after_accuracy(baseline_audit, mitigated_audit))

c3, c4 = st.columns(2, gap="large")
with c3:
    ui.show_fig(viz.group_before_after(baseline_audit, mitigated_audit))
with c4:
    ui.show_fig(viz.tpr_fpr_before_after(baseline_audit, mitigated_audit))

# technique-specific details
optimizer = getattr(result.bundle, "post_processor", None)
if selected == "group_threshold" and optimizer is not None and hasattr(optimizer, "summary"):
    st.markdown("### Group decision thresholds")
    ui.show_df(optimizer.summary())
    st.caption(
        "Every group is predicted positive at the same target rate, which is how this "
        "post-processor satisfies demographic parity. The thresholds differ because the "
        "models' scores are distributed differently across groups."
    )

with st.expander("What changed, in words"):
    for insight in mitigated_audit.insights:
        st.markdown(f"- {insight}")
    st.markdown(
        f"**Technique.** {TECHNIQUES[selected]['explain']}  \n"
        f"**Limitations.** {TECHNIQUES[selected]['limits']}"
    )

ui.page_link("pages/5_Comparison.py", label="Next: compare all techniques and the trade-off →")
ui.footer()
