"""
Hand-computed checks for the fairness metrics.

The fixture below is small enough to verify with a pen:

    group 'male'   : 3 positives, 3 negatives, predictions [1,1,1, 0,0,0]
                     -> TP=3 FN=0 FP=0 TN=3, selection rate 3/6 = 0.5,
                        TPR = 1.0, FPR = 0.0
    group 'female' : 3 positives, 3 negatives, predictions [1,0,0, 1,0,0]
                     -> TP=1 FN=2 FP=1 TN=2, selection rate 2/6 = 0.3333,
                        TPR = 1/3, FPR = 1/3
"""

import math

import pytest

from src.fairness_metrics import (
    accuracy_score_manual,
    confusion_counts,
    demographic_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    fairness_report,
    false_positive_rate,
    group_report,
    selection_rate,
    true_positive_rate,
)

Y_TRUE = [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
Y_PRED_MALE = [1, 1, 1, 0, 0, 0]
Y_PRED_FEMALE = [1, 0, 0, 1, 0, 0]
Y_PRED = Y_PRED_MALE + Y_PRED_FEMALE
GROUPS = ["male"] * 6 + ["female"] * 6


def test_confusion_counts_per_group():
    male = confusion_counts(Y_TRUE, Y_PRED, [g == "male" for g in GROUPS])
    female = confusion_counts(Y_TRUE, Y_PRED, [g == "female" for g in GROUPS])
    assert male == {"tp": 3, "fp": 0, "tn": 3, "fn": 0}
    assert female == {"tp": 1, "fp": 1, "tn": 2, "fn": 2}


def test_selection_and_error_rates():
    male_mask = [g == "male" for g in GROUPS]
    female_mask = [g == "female" for g in GROUPS]
    assert selection_rate(Y_PRED, male_mask) == pytest.approx(0.5)
    assert selection_rate(Y_PRED, female_mask) == pytest.approx(2 / 6)
    assert true_positive_rate(Y_TRUE, Y_PRED, female_mask) == pytest.approx(1 / 3)
    assert false_positive_rate(Y_TRUE, Y_PRED, female_mask) == pytest.approx(1 / 3)
    assert accuracy_score_manual(Y_TRUE, Y_PRED, female_mask) == pytest.approx(3 / 6)


def test_demographic_parity_difference_is_signed():
    # female (unprivileged) 0.3333 - male (privileged) 0.5
    dpd = demographic_parity_difference(Y_PRED, GROUPS, "male")
    assert dpd == pytest.approx(-1 / 6, abs=1e-9)


def test_disparate_impact_ratio():
    # (2/6) / (3/6) = 2/3
    assert disparate_impact_ratio(Y_PRED, GROUPS, "male") == pytest.approx(2 / 3)


def test_equal_opportunity_difference():
    # TPR_female 1/3 - TPR_male 1.0
    assert equal_opportunity_difference(Y_TRUE, Y_PRED, GROUPS, "male") == pytest.approx(-2 / 3)


def test_equalized_odds_difference():
    # max(|1/3 - 1|, |1/3 - 0|) = 2/3
    assert equalized_odds_difference(Y_TRUE, Y_PRED, GROUPS, "male") == pytest.approx(2 / 3)


def test_group_report_shape_and_values():
    table = group_report(Y_TRUE, Y_PRED, GROUPS)
    assert list(table["group"]) == ["female", "male"]
    female = table.set_index("group").loc["female"]
    assert female["n"] == 6
    assert female["tp"] == 1 and female["fp"] == 1 and female["tn"] == 2 and female["fn"] == 2
    assert female["selection_rate"] == pytest.approx(round(2 / 6, 4))
    assert female["tpr"] == pytest.approx(round(1 / 3, 4))


def test_report_statuses_and_flags():
    report = fairness_report(Y_TRUE, Y_PRED, GROUPS, "male", sensitive_name="gender")
    assert report.metric_values["dpd"] == pytest.approx(-1 / 6, abs=1e-9)
    assert report.metric_values["dir"] == pytest.approx(2 / 3)
    # |DPD| 0.167 > 0.10 -> concern, DIR 0.667 < 0.80 -> concern
    assert report.statuses["dpd"] == "concern"
    assert report.statuses["dir"] == "concern"
    assert report.any_concern is True
    assert report.privileged_value == "male"


def test_perfect_parity_gives_zero_disparity():
    # each group sees exactly the same labels and predictions
    y_true = [1, 1, 0, 0] * 4
    y_pred = [1, 1, 0, 0] * 4
    groups = ["a"] * 8 + ["b"] * 8
    report = fairness_report(y_true, y_pred, groups, "a")
    assert report.metric_values["dpd"] == pytest.approx(0.0)
    assert report.metric_values["dir"] == pytest.approx(1.0)
    assert report.metric_values["eod"] == pytest.approx(0.0)
    assert report.metric_values["eodds"] == pytest.approx(0.0)
    assert report.statuses["dpd"] == "ok"


def test_multicategory_attribute_uses_worst_gap():
    # three groups: privileged 'a' at 1.0, 'b' at 0.75, 'c' at 0.25
    y_pred = [1] * 4 + [1, 1, 1, 0] + [1, 0, 0, 0]
    y_true = [1] * 12
    groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    dpd = demographic_parity_difference(y_pred, groups, "a")
    assert dpd == pytest.approx(0.25 - 1.0)
    # DIR keeps the minimum ratio: 0.25 / 1.0
    assert disparate_impact_ratio(y_pred, groups, "a") == pytest.approx(0.25)


def test_missing_privileged_group_raises():
    with pytest.raises(ValueError):
        fairness_report([1, 0], [1, 0], ["x", "y"], "z")


def test_zero_denominator_returns_nan():
    # privileged group receives no positive predictions -> DIR undefined
    y_pred = [0, 0, 1, 0]
    groups = ["a", "a", "b", "b"]
    ratio = disparate_impact_ratio(y_pred, groups, "a")
    assert math.isnan(ratio)
