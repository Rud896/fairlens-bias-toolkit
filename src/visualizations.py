"""
visualizations.py
-----------------
Every chart in FairLens. All figures are built from real computed values passed
in by the caller — no chart contains placeholder data.

Style: a single consistent theme (deep navy + slate neutrals, restrained
accents) so that the eight pages look like one product.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.bias_audit import BiasAudit
from src.fairness_metrics import METRIC_INFO

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
NAVY = "#0b1f3a"
BLUE = "#2563eb"
LIGHT_BLUE = "#93c5fd"
TEAL = "#0d9488"
AMBER = "#f59e0b"
RED = "#dc2626"
GREEN = "#059669"
PINK = "#db2777"
SLATE = "#64748b"
GRID = "rgba(148,163,184,0.25)"
SURFACE = "#ffffff"

CATEGORY_COLORS = {"Baseline": SLATE, "Pre-processing": TEAL,
                   "In-processing": BLUE, "Post-processing": AMBER}

STATUS_COLORS = {"ok": GREEN, "warn": AMBER, "concern": RED, "unknown": SLATE}
STATUS_LABELS = {"ok": "Within band", "warn": "Review", "concern": "Needs attention",
                 "unknown": "Not computable"}

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"


def apply_theme(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    """Apply the FairLens look to any plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family=FONT, size=13, color=NAVY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        # room for the title *and* the horizontal legend above the plot area
        margin=dict(l=10, r=10, t=74 if legend else 46, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        hoverlabel=dict(bgcolor=NAVY, font=dict(color="white", family=FONT)),
        colorway=[BLUE, TEAL, AMBER, RED, LIGHT_BLUE, SLATE],
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False,
                     tickfont=dict(size=12, color=SLATE))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False,
                     tickfont=dict(size=12, color=SLATE))
    return fig


def _empty(message: str, height: int = 240) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=SLATE))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_theme(fig, height=height, legend=False)


# --------------------------------------------------------------------------- #
# Fairness / audit charts
# --------------------------------------------------------------------------- #
def fairness_metric_bars(audit: BiasAudit, height: int = 320) -> go.Figure:
    """The four headline disparities as bars, coloured by status."""
    frame = audit.report.to_frame()
    labels, values, colors, texts = [], [], [], []
    for _, row in frame.iterrows():
        value = row["value"]
        # DIR lives on a 0..1+ scale; show its distance from 1 for comparability
        if row["short"] == "DIR":
            plot_value = None if value is None else abs(float(value) - 1.0)
            text = "n/a" if value is None else f"DIR = {value:.3f}"
        else:
            plot_value = value
            text = "n/a" if value is None else f"{float(value):+.3f}"
        labels.append(row["short"])
        values.append(0 if plot_value is None else abs(float(plot_value)))
        colors.append(STATUS_COLORS.get(row["status"], SLATE))
        texts.append(text)

    fig = go.Figure(
        go.Bar(x=labels, y=values, marker_color=colors, text=texts,
               textposition="outside", cliponaxis=False,
               hovertemplate="%{x}<br>magnitude %{y:.3f}<br>%{text}<extra></extra>")
    )
    fig.update_layout(title="Disparity magnitude (0 = parity)", yaxis_title="|value|")
    return apply_theme(fig, height=height, legend=False)


def group_rate_comparison(audit: BiasAudit, height: int = 340) -> go.Figure:
    """Selection rate per group against the privileged reference."""
    table = audit.group_table
    if table.empty:
        return _empty("No groups to plot.")
    colors = [BLUE if g == audit.privileged_value else TEAL for g in table["group"]]
    fig = go.Figure(
        go.Bar(
            x=table["group"], y=table["selection_rate"], marker_color=colors,
            text=[f"{v * 100:.1f}%" for v in table["selection_rate"]],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>positive rate %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(title="Positive prediction rate by group",
                      yaxis_title="P(ŷ = positive)", yaxis_range=[0, 1])
    return apply_theme(fig, height=height, legend=False)


def group_error_rates(audit: BiasAudit, height: int = 360) -> go.Figure:
    """TPR and FPR side by side for every group."""
    table = audit.group_table
    if table.empty:
        return _empty("No groups to plot.")
    fig = go.Figure()
    fig.add_bar(name="TPR (recall)", x=table["group"], y=table["tpr"], marker_color=BLUE,
                text=[f"{v * 100:.0f}%" for v in table["tpr"]], textposition="outside")
    fig.add_bar(name="FPR", x=table["group"], y=table["fpr"], marker_color=AMBER,
                text=[f"{v * 100:.0f}%" for v in table["fpr"]], textposition="outside")
    fig.update_layout(title="True- and false-positive rates by group", barmode="group",
                      yaxis_title="rate", yaxis_range=[0, 1.1])
    return apply_theme(fig, height=height)


def before_after_metrics(
    baseline: BiasAudit, mitigated: BiasAudit, height: int = 380
) -> go.Figure:
    """Grouped bars: disparity values before vs after mitigation."""
    keys = ["dpd", "eod", "eodds"]
    labels = [METRIC_INFO[k]["short"] for k in keys]
    base = [abs(baseline.metrics.get(k, float("nan"))) for k in keys]
    mit = [abs(mitigated.metrics.get(k, float("nan"))) for k in keys]

    fig = go.Figure()
    fig.add_bar(name="Baseline", x=labels, y=base, marker_color=SLATE,
                text=[f"{v:.3f}" for v in base], textposition="outside")
    fig.add_bar(name="Mitigated", x=labels, y=mit, marker_color=TEAL,
                text=[f"{v:.3f}" for v in mit], textposition="outside")
    base_dir = baseline.metrics.get("dir", float("nan"))
    mit_dir = mitigated.metrics.get("dir", float("nan"))
    fig.add_annotation(
        text=f"DIR: {base_dir:.3f} → {mit_dir:.3f} (target ≈ 1.0)",
        xref="paper", yref="paper", x=1, y=1.12, showarrow=False,
        font=dict(size=12, color=SLATE), xanchor="right",
    )
    fig.update_layout(title="Fairness disparities before vs after", barmode="group",
                      yaxis_title="|disparity|")
    return apply_theme(fig, height=height)


def before_after_accuracy(baseline: BiasAudit, mitigated: BiasAudit, height: int = 320) -> go.Figure:
    """Accuracy/ F1/ recall before vs after."""
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    base = [float(baseline.performance.get(m, float("nan"))) for m in metrics]
    mit = [float(mitigated.performance.get(m, float("nan"))) for m in metrics]

    fig = go.Figure()
    fig.add_bar(name="Baseline", x=labels, y=base, marker_color=SLATE,
                text=[f"{v:.3f}" for v in base], textposition="outside")
    fig.add_bar(name="Mitigated", x=labels, y=mit, marker_color=BLUE,
                text=[f"{v:.3f}" for v in mit], textposition="outside")
    fig.update_layout(title="Performance before vs after", barmode="group",
                      yaxis_title="score", yaxis_range=[0, 1.1])
    return apply_theme(fig, height=height)


def confusion_heatmap(metrics: Dict[str, object], labels: Sequence[str] = ("Negative", "Positive"),
                      height: int = 320) -> go.Figure:
    """2x2 confusion matrix as an annotated heatmap."""
    cm = metrics.get("confusion")
    if not cm:
        return _empty("No confusion matrix available.")
    z = np.array(cm)
    annotations = [[f"{labels[0] if i == 0 else labels[1]}<br><b>{int(z[i][j])}</b>"
                    for j in range(2)] for i in range(2)]
    fig = go.Figure(
        go.Heatmap(
            z=z, text=annotations, texttemplate="%{text}",
            colorscale=[[0, "#f8fafc"], [1, BLUE]], showscale=False, xgap=4, ygap=4,
            hovertemplate="actual %{y} / predicted %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion matrix",
        xaxis_title="Predicted", yaxis_title="Actual",
        xaxis=dict(tickvals=[0, 1], ticktext=list(labels)),
        yaxis=dict(tickvals=[0, 1], ticktext=list(labels), autorange="reversed"),
    )
    return apply_theme(fig, height=height, legend=False)


def roc_curve_chart(metrics: Dict[str, object], label: str = "Model", height: int = 320) -> go.Figure:
    """ROC curve from the stored fpr/tpr arrays."""
    curve = metrics.get("roc_curve")
    if not curve:
        return _empty("ROC curve is not available for this model.")
    auc = metrics.get("roc_auc", float("nan"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(color=GRID, dash="dash")))
    fig.add_trace(
        go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", name=f"{label} (AUC {auc:.3f})",
                   line=dict(color=BLUE, width=3), fill="tozeroy",
                   fillcolor="rgba(37,99,235,0.10)")
    )
    fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    return apply_theme(fig, height=height)


def feature_importance_chart(frame: pd.DataFrame, height: int = 360) -> go.Figure:
    """Horizontal bars of the top feature importances."""
    if frame is None or frame.empty:
        return _empty("Feature importances are not available for this model.")
    data = frame.iloc[::-1]
    colors = [BLUE if v >= 0 else RED for v in data["importance"]]
    fig = go.Figure(
        go.Bar(
            x=data["importance"], y=data["feature"], orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(title="Top feature importances", xaxis_title="importance")
    return apply_theme(fig, height=height, legend=False)


# --------------------------------------------------------------------------- #
# Comparison / trade-off charts
# --------------------------------------------------------------------------- #
def tradeoff_scatter(
    frame: pd.DataFrame, fairness_metric: str = "dpd", height: int = 420
) -> go.Figure:
    """Accuracy (y) against disparity (x) for baseline + every mitigation."""
    if frame is None or frame.empty:
        return _empty("Run at least one mitigation to plot the trade-off.")

    short = METRIC_INFO.get(fairness_metric, {}).get("short", fairness_metric)
    fig = go.Figure()
    for category, group in frame.groupby("category", sort=False):
        fig.add_trace(
            go.Scatter(
                x=group["disparity"], y=group["accuracy"], mode="markers+text",
                name=category, text=group["label"], textposition="top center",
                textfont=dict(size=10, color=SLATE),
                marker=dict(size=13, color=CATEGORY_COLORS.get(category, BLUE),
                            line=dict(width=2, color="white")),
                hovertemplate=("%{text}<br>accuracy %{y:.4f}<br>" + short + " %{x:.4f}<extra></extra>"),
            )
        )
    fig.add_annotation(
        text="← fairer      accuracy →", xref="paper", yref="paper",
        x=0.01, y=1.12, showarrow=False, font=dict(size=11, color=SLATE),
    )
    fig.update_layout(
        title=f"Fairness–accuracy trade-off ({short} vs accuracy)",
        xaxis_title=f"|{short}| (smaller is fairer)", yaxis_title="Accuracy",
    )
    return apply_theme(fig, height=height)


def metric_delta_heatmap(frame: pd.DataFrame, height: int = 340) -> go.Figure:
    """Signed change of each metric per technique (after − before)."""
    if frame is None or frame.empty:
        return _empty("Run a mitigation to compare deltas.")

    metrics = ["accuracy", "f1", "dpd", "eod", "eodds"]
    labels = ["Accuracy", "F1", "DPD", "EOD", "EOds"]
    z, text = [], []
    for _, row in frame.iterrows():
        values = [row.get(f"{m}_delta") for m in metrics]
        z.append([np.nan if v is None else float(v) for v in values])
        text.append(["n/a" if v is None else f"{float(v):+.3f}" for v in values])

    fig = go.Figure(
        go.Heatmap(
            z=z, x=labels, y=frame["label"], text=text, texttemplate="%{text}",
            colorscale=[[0, RED], [0.5, "#f8fafc"], [1, GREEN]],
            zmid=0, showscale=False, xgap=3, ygap=3,
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(title="Change after mitigation (green = better)")
    return apply_theme(fig, height=max(220, 90 + 40 * len(frame)), legend=False)


def group_before_after(baseline: BiasAudit, mitigated: BiasAudit, height: int = 360) -> go.Figure:
    """Positive-prediction rate per group, before vs after mitigation."""
    base = baseline.group_table.set_index("group")
    mit = mitigated.group_table.set_index("group")
    groups = [g for g in base.index if g in mit.index]
    if not groups:
        return _empty("No shared groups between the two models.")

    fig = go.Figure()
    fig.add_bar(name="Baseline", x=groups, y=[base.loc[g, "selection_rate"] for g in groups],
                marker_color=SLATE, text=[f"{base.loc[g, 'selection_rate'] * 100:.0f}%" for g in groups],
                textposition="outside")
    fig.add_bar(name="Mitigated", x=groups, y=[mit.loc[g, "selection_rate"] for g in groups],
                marker_color=TEAL, text=[f"{mit.loc[g, 'selection_rate'] * 100:.0f}%" for g in groups],
                textposition="outside")
    fig.update_layout(title="Group selection rates: before vs after", barmode="group",
                      yaxis_title="P(ŷ = positive)", yaxis_range=[0, 1.15])
    return apply_theme(fig, height=height)


def tpr_fpr_before_after(baseline: BiasAudit, mitigated: BiasAudit, height: int = 360) -> go.Figure:
    """TPR and FPR per group for both models (2×2 panel grid)."""
    base = baseline.group_table.set_index("group")
    mit = mitigated.group_table.set_index("group")
    groups = [g for g in base.index if g in mit.index]
    if not groups:
        return _empty("No shared groups between the two models.")

    fig = make_subplots(rows=1, cols=2, subplot_titles=("True positive rate", "False positive rate"))
    for col, metric in ((1, "tpr"), (2, "fpr")):
        fig.add_trace(
            go.Bar(name="Baseline", x=groups, y=[base.loc[g, metric] for g in groups],
                   marker_color=SLATE, showlegend=(col == 1)),
            row=1, col=col,
        )
        fig.add_trace(
            go.Bar(name="Mitigated", x=groups, y=[mit.loc[g, metric] for g in groups],
                   marker_color=BLUE, showlegend=(col == 1)),
            row=1, col=col,
        )
    fig.update_layout(barmode="group", title="Error rates by group: before vs after")
    apply_theme(fig, height=height)
    fig.update_yaxes(range=[0, 1.1])
    return fig


def class_balance(frame: pd.DataFrame, height: int = 280) -> go.Figure:
    """Class distribution of the loaded dataset."""
    if frame is None or frame.empty:
        return _empty("No class distribution to plot.")
    fig = go.Figure(
        go.Bar(x=frame["class"].astype(str), y=frame["count"],
               marker_color=[TEAL, BLUE][: len(frame)],
               text=frame["count"], textposition="outside",
               hovertemplate="class %{x}<br>%{y} rows<extra></extra>")
    )
    fig.update_layout(title="Target class distribution", xaxis_title="class", yaxis_title="rows")
    return apply_theme(fig, height=height, legend=False)


def sensitive_breakdown(frame: pd.DataFrame, column: str, height: int = 280) -> go.Figure:
    """Distribution of one sensitive attribute."""
    if frame is None or frame.empty:
        return _empty("No group distribution to plot.")
    fig = go.Figure(
        go.Bar(x=frame["group"], y=frame["count"], marker_color=BLUE,
               text=frame["count"], textposition="outside",
               hovertemplate="%{x}<br>%{y} rows<extra></extra>")
    )
    fig.update_layout(title=f"Distribution of '{column}'", xaxis_title="group", yaxis_title="rows")
    return apply_theme(fig, height=height, legend=False)


def group_base_rates(frame: pd.DataFrame, height: int = 300) -> go.Figure:
    """Base rate (share of true positives) per group — context for any audit."""
    if frame is None or frame.empty:
        return _empty("No base rates to plot.")
    # the audit table calls it base_rate, the training-time imbalance table
    # calls the same quantity positive_rate
    column = "base_rate" if "base_rate" in frame.columns else "positive_rate"
    if column not in frame.columns:
        return _empty("No base rates to plot.")
    fig = go.Figure(
        go.Bar(x=frame["group"], y=frame[column], marker_color=LIGHT_BLUE,
               text=[f"{v * 100:.1f}%" for v in frame[column]], textposition="outside",
               hovertemplate="%{x}<br>base rate %{y:.3f}<extra></extra>")
    )
    fig.update_layout(title="Positive-class base rate by group",
                      yaxis_title="P(y = positive)", yaxis_range=[0, 1])
    return apply_theme(fig, height=height, legend=False)


# --------------------------------------------------------------------------- #
# NLP charts
# --------------------------------------------------------------------------- #
def weat_before_after(before: Dict[str, float], after: Dict[str, float], height: int = 340) -> go.Figure:
    """WEAT-style effect size for each concept pair, before vs after debiasing."""
    concepts = list(before.keys())
    fig = go.Figure()
    fig.add_bar(name="Original embedding", x=concepts,
                y=[before[c] for c in concepts], marker_color=AMBER,
                text=[f"{before[c]:+.3f}" for c in concepts], textposition="outside")
    fig.add_bar(name="After hard debiasing", x=concepts,
                y=[after.get(c, float("nan")) for c in concepts], marker_color=TEAL,
                text=[f"{after.get(c, float('nan')):+.3f}" for c in concepts], textposition="outside")
    fig.add_hline(y=0, line=dict(color=SLATE, width=1))
    fig.update_layout(title="WEAT-style effect size (0 = no association)",
                      barmode="group", yaxis_title="effect size d")
    return apply_theme(fig, height=height)


def association_bars(frame: pd.DataFrame, column: str = "score", height: int = 380,
                     title: str = "Gender association per word") -> go.Figure:
    """Diverging bars for the signed score s(w) = cos(w, male) − cos(w, female).

    Negative = closer to the female terms, positive = closer to the male terms.
    The two sides are drawn as separate traces so the legend names the direction
    instead of leaving the colours to be guessed (an earlier build labelled the
    axis the wrong way round, so male and female read reversed).
    """
    if frame is None or frame.empty:
        return _empty("No association data to plot.")
    data = frame.dropna(subset=[column]).sort_values(column)
    if data.empty:
        return _empty("No association data to plot.")
    female = data[data[column] < 0]
    male = data[data[column] >= 0]

    fig = go.Figure()
    fig.add_bar(
        name="Female-leaning", x=female[column], y=female["word"], orientation="h",
        marker_color=PINK,
        hovertemplate="%{y}<br>s = %{x:+.4f}<br>closer to female terms<extra></extra>",
    )
    fig.add_bar(
        name="Male-leaning", x=male[column], y=male["word"], orientation="h",
        marker_color=BLUE,
        hovertemplate="%{y}<br>s = %{x:+.4f}<br>closer to male terms<extra></extra>",
    )
    fig.add_vline(x=0, line=dict(color=SLATE, width=1))
    fig.update_layout(
        title=title,
        xaxis_title="female-leaning   ←   0   →   male-leaning",
        yaxis=dict(categoryorder="array", categoryarray=data["word"].tolist()),
    )
    # one row per word, so the chart has to grow with the vocabulary
    return apply_theme(fig, height=max(height, 70 + 24 * len(data)))


def embedding_scatter(
    words: List[str], vectors: np.ndarray, groups: List[str], height: int = 420
) -> go.Figure:
    """2-D PCA projection of selected word vectors, coloured by category."""
    if vectors is None or len(vectors) < 3:
        return _empty("Not enough words for a projection.")
    try:
        from sklearn.decomposition import PCA

        coords = PCA(n_components=2, random_state=42).fit_transform(vectors)
    except Exception:  # noqa: BLE001
        return _empty("Projection could not be computed.")

    frame = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "word": words, "category": groups})
    palette = {"male terms": BLUE, "female terms": PINK, "career": TEAL,
               "family": AMBER, "other": SLATE}
    colors = {k: v for k, v in palette.items() if k in set(groups)}
    fig = px.scatter(frame, x="x", y="y", color="category", text="word",
                     color_discrete_map=colors,
                     category_orders={"category": list(palette)})
    fig.update_traces(textposition="top center", marker=dict(size=9))
    fig.update_layout(title="Word-vector neighbourhood (PCA)")
    return apply_theme(fig, height=height)
