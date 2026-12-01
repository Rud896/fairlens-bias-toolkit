"""
report_generator.py
-------------------
Export helpers: metrics CSV, comparison CSV, chart HTML, experiment JSON and a
Markdown experiment summary.

Everything is generated from the objects the user actually produced in the
session, so a downloaded report always matches what is on screen.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from src.bias_audit import BiasAudit
from src.comparison import (
    FAIRNESS_METRICS,
    PERFORMANCE_METRICS,
    MitigationResult,
    comparison_frame,
    generate_insights,
    tradeoff_frame,
)
from src.fairness_metrics import METRIC_INFO
from src.mitigation import CATEGORY_LABELS, TECHNIQUES


def _bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def metrics_csv(audits: Dict[str, BiasAudit]) -> bytes:
    """All headline metrics, one row per model."""
    rows = [a.export_row() for a in audits.values()]
    return _bytes(pd.DataFrame(rows))


def group_table_csv(audit: BiasAudit) -> bytes:
    """Per-group breakdown of one audit."""
    frame = audit.group_table.copy()
    frame.insert(0, "sensitive_attribute", audit.sensitive_attribute)
    frame.insert(1, "privileged_group", audit.privileged_value)
    return _bytes(frame)


def comparison_csv(baseline: BiasAudit, results: Dict[str, MitigationResult]) -> bytes:
    """Baseline vs every mitigation technique."""
    if not results:
        return _bytes(pd.DataFrame())
    return _bytes(comparison_frame(results, baseline))


def tradeoff_csv(baseline: BiasAudit, results: Dict[str, MitigationResult],
                 fairness_metric: str = "dpd") -> bytes:
    return _bytes(tradeoff_frame(results, baseline, fairness_metric))


def chart_html(fig) -> str:
    """Self-contained HTML file for a plotly figure (works offline)."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True)


def experiment_json(
    dataset_label: str,
    sensitive: str,
    privileged: str,
    baseline: Optional[BiasAudit],
    results: Dict[str, MitigationResult],
    prepared=None,
    extra: Optional[Dict] = None,
) -> bytes:
    """Machine-readable record of the whole experiment."""
    payload: Dict[str, object] = {
        "tool": "FairLens",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_label,
        "sensitive_attribute": sensitive,
        "privileged_group": privileged,
        "split": None,
        "baseline": baseline.export_row() if baseline else None,
        "mitigations": [
            {
                "technique": key,
                "label": TECHNIQUES[key]["label"],
                "category": CATEGORY_LABELS[TECHNIQUES[key]["category"]],
                "performance": {
                    m: _num(r.audit.performance.get(m)) for m in PERFORMANCE_METRICS
                },
                "fairness": {m: _num(r.audit.metrics.get(m)) for m in FAIRNESS_METRICS},
                "status": dict(r.audit.statuses),
            }
            for key, r in results.items()
        ],
        **(extra or {}),
    }
    if prepared is not None:
        payload["split"] = {
            "n_train": prepared.n_train,
            "n_test": prepared.n_test,
            "test_size": prepared.config.test_size,
            "random_state": prepared.config.random_state,
            "scaling": prepared.config.scaling,
            "encoding": prepared.config.encoding,
            "sampler": prepared.config.sampler,
            "features": prepared.feature_columns,
        }
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else round(f, 4)


def summary_markdown(
    dataset_label: str,
    sensitive: str,
    privileged: str,
    baseline: Optional[BiasAudit],
    results: Dict[str, MitigationResult],
    fairness_metric: str = "dpd",
    prepared=None,
) -> str:
    """A ready-to-paste experiment summary for the project report."""
    lines: List[str] = []
    lines.append(f"# FairLens experiment summary\n")
    lines.append(f"*Generated {datetime.now():%Y-%m-%d %H:%M}*\n")

    lines.append("## Setup\n")
    lines.append(f"- **Dataset:** {dataset_label}")
    lines.append(f"- **Protected attribute:** {sensitive}")
    lines.append(f"- **Privileged (reference) group:** {privileged}")
    if prepared is not None:
        lines.append(
            f"- **Split:** {prepared.n_train} train / {prepared.n_test} test rows, "
            f"test size {prepared.config.test_size:.0%}, seed {prepared.config.random_state}"
        )
        lines.append(
            f"- **Preprocessing:** {prepared.config.scaling} scaling, "
            f"{prepared.config.encoding} encoding, sampler: {prepared.config.sampler}"
        )
        lines.append(f"- **Features:** {len(prepared.feature_columns)}")
    lines.append("")

    if baseline is not None:
        lines.append("## Baseline model\n")
        lines.append(f"**{baseline.model_label}**\n")
        lines.append(
            f"- Accuracy {baseline.performance.get('accuracy', float('nan')):.4f}, "
            f"F1 {baseline.performance.get('f1', float('nan')):.4f}, "
            f"ROC-AUC {baseline.performance.get('roc_auc', float('nan')):.4f}"
        )
        for key in FAIRNESS_METRICS:
            value = baseline.metrics.get(key, float("nan"))
            lines.append(
                f"- {METRIC_INFO[key]['name']}: {value:.4f} "
                f"({baseline.statuses.get(key, 'unknown')})"
            )
        lines.append("")

        lines.append("### Group breakdown\n")
        lines.append(baseline.group_table.to_markdown(index=False))
        lines.append("")

    if results:
        lines.append("## Mitigation results\n")
        lines.append(comparison_frame(results, baseline).to_markdown(index=False) if baseline else "")
        lines.append("")
        lines.append("## Insights\n")
        for insight in generate_insights(results, baseline, fairness_metric):
            lines.append(f"- {insight}")
        lines.append("")
    else:
        lines.append("## Mitigation results\n\nNo mitigation has been run yet.\n")

    lines.append("## Fairness notes\n")
    lines.append(
        "- Thresholds (|DPD| ≤ 0.05, DIR ≥ 0.80, |EOD| ≤ 0.05, |EOds| ≤ 0.10) are "
        "review bands for this project, not legal standards."
    )
    lines.append(
        "- Equal opportunity constrains the true-positive rate only; equalized odds "
        "constrains TPR and FPR (Hardt et al., 2016)."
    )
    lines.append(
        "- A metric passing its band does not prove the model is fair: fairness is "
        "context-dependent and different metrics can conflict."
    )
    return "\n".join(lines)
