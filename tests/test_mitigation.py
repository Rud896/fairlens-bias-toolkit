"""
Checks for the mitigation engine.

The reweighing fixture is verifiable by hand:

    y      = [1, 1, 1, 0, 0, 0, 1, 0]
    group  = [a, a, a, a, b, b, b, b]
    n = 8, n_a = 4/4, n_y(1=4, 0=4), n_ay: (a,1)=3 (a,0)=1 (b,1)=1 (b,0)=3
    w(a,1) = (4*4)/(8*3) = 0.6667      w(a,0) = (4*4)/(8*1) = 2.0
    w(b,1) = 2.0                       w(b,0) = 0.6667
"""

import numpy as np
import pandas as pd
import pytest

from src.mitigation import (
    GroupThresholdOptimizer,
    TECHNIQUES,
    available_techniques,
    make_plan,
    reweighing_weights,
)
from src.preprocessing import PrepConfig, split_dataset


@pytest.fixture()
def reweigh_fixture():
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    groups = np.array(["a"] * 4 + ["b"] * 4)
    return y, groups


def test_reweighing_weights_match_the_formula(reweigh_fixture):
    y, groups = reweigh_fixture
    weights = reweighing_weights(y, groups)

    assert weights[0] == pytest.approx(2 / 3)   # (a, 1)
    assert weights[3] == pytest.approx(2.0)     # (a, 0)
    assert weights[6] == pytest.approx(2.0)     # (b, 1)
    assert weights[7] == pytest.approx(2 / 3)   # (b, 0)
    assert weights.mean() == pytest.approx(1.0)


def test_reweighing_equalises_cell_totals(reweigh_fixture):
    y, groups = reweigh_fixture
    weights = reweighing_weights(y, groups)

    cells = {}
    for value, group, weight in zip(y, groups, weights):
        cells[(group, value)] = cells.get((group, value), 0.0) + weight

    totals = list(cells.values())
    assert max(totals) - min(totals) < 1e-9, "weighted (group, label) mass must be equal"
    assert all(np.isclose(t, totals[0]) for t in totals)


def test_reweighing_rejects_single_class():
    with pytest.raises(ValueError):
        reweighing_weights([1, 1, 1], ["a", "b", "a"])


def test_technique_catalogue_is_complete():
    assert set(available_techniques("pre")) == {
        "reweighing", "random_over", "random_under", "smote"
    }
    assert set(available_techniques("in")) == {"exp_gradient_dp", "exp_gradient_eo"}
    assert set(available_techniques("post")) == {"threshold_optimizer", "group_threshold"}
    for info in TECHNIQUES.values():
        for field in ("label", "category", "explain", "how", "limits", "use_when"):
            assert info[field]


@pytest.fixture()
def prepared():
    frame = pd.DataFrame({
        "x1": np.linspace(0, 1, 40),
        "x2": np.tile([0, 1], 20),
        "sex": ["M", "F"] * 20,
        "target": ([1] * 14 + [0] * 6) + ([1] * 8 + [0] * 12),
    })
    return split_dataset(
        frame, "target", "sex",
        feature_columns=["x1", "x2"],
        config=PrepConfig(test_size=0.25, random_state=4),
    )


def test_plan_for_reweighing_returns_training_weights(prepared):
    plan = make_plan("reweighing", prepared)
    assert plan.sample_weight is not None
    assert len(plan.sample_weight) == prepared.n_train


def test_plan_for_sampler_sets_pipeline_sampler(prepared):
    plan = make_plan("smote", prepared)
    assert plan.prepared.config.sampler == "smote"
    assert plan.sample_weight is None
    # the original object must not be mutated
    assert prepared.config.sampler == "none"


def test_plan_for_in_processing_does_not_touch_data(prepared):
    plan = make_plan("exp_gradient_dp", prepared)
    assert plan.prepared is prepared
    assert plan.sample_weight is None


def test_group_threshold_optimizer_equalises_selection_rates():
    proba = np.array([0.90, 0.80, 0.20, 0.10, 0.60, 0.40, 0.30, 0.20])
    groups = np.array(["p"] * 4 + ["u"] * 4)
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])

    optimizer = GroupThresholdOptimizer().fit(proba, y, groups, "p")
    pred = optimizer.predict(proba, groups)

    rate_p = pred[groups == "p"].mean()
    rate_u = pred[groups == "u"].mean()
    assert abs(rate_p - rate_u) <= 0.05
    assert set(optimizer.thresholds_) == {"p", "u"}
    assert "target selection rate" in optimizer.summary().columns


def test_group_threshold_optimizer_rejects_unknown_privileged():
    with pytest.raises(ValueError):
        GroupThresholdOptimizer().fit([0.5, 0.5], [1, 0], ["a", "b"], "zzz")


def test_preprocessing_mitigation_trains_a_real_model(prepared):
    from src.mitigation import apply_mitigation
    from src.model_training import evaluate_bundle

    bundle, plan = apply_mitigation("reweighing", prepared, "logistic_regression", {})
    metrics = evaluate_bundle(bundle, prepared)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["y_pred"]) == prepared.n_test
    assert "Reweighing" in bundle.label


def test_post_processing_mitigation_trains_a_real_model():
    """Group thresholds really equalise selection rates on unseen rows."""
    from src.mitigation import apply_mitigation
    from src.model_training import evaluate_bundle

    rng = np.random.default_rng(0)
    n = 600
    scores = rng.normal(size=n)
    sex = np.array(["M", "F"] * (n // 2))
    # the label depends on the score, and men have an easier threshold in the data
    target = ((scores + 0.6 * (sex == "M") + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    frame = pd.DataFrame({"score": scores, "sex": sex, "target": target})

    big = split_dataset(
        frame, "target", "sex", feature_columns=["score"],
        config=PrepConfig(test_size=0.3, random_state=2),
    )

    bundle, _ = apply_mitigation(
        "group_threshold", big, "logistic_regression", {}, privileged_value="M"
    )
    metrics = evaluate_bundle(bundle, big)
    assert len(metrics["y_pred"]) == big.n_test

    pred = metrics["y_pred"]
    group = big.sensitive_test.to_numpy()
    gap = abs(pred[group == "M"].mean() - pred[group == "F"].mean())
    assert gap <= 0.08, f"post-processing should target parity, gap was {gap:.3f}"
