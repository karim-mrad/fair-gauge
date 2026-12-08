"""Focused checks for the research mitigation adapters and statistical helpers."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fairlearn", reason="Phase 5 uses the optional Fairlearn research dependency")
from fairlearn.metrics import equalized_odds_difference
from fairlearn.reductions import ErrorRate

from experiments.phase4.study import TARGET
from experiments.phase5.decisions import DecisionModel, Policy, fit_policy, uniform_draws
from experiments.phase5.design import BY_NAME
from experiments.phase5.evaluation import evaluate, selection_metrics, support
from experiments.phase5.mitigation import ErrorRateWithControls, reweigh
from experiments.phase5.models import ScoreModel, logistic_parts
from experiments.phase5.study import choose_candidates
from experiments.phase5.uncertainty import paired


def test_reweigh_reproduces_independence_and_leaves_unsupported_rows_neutral():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1])
    a = np.array(["a"] * 4 + ["b"] * 4 + ["small"])
    w = reweigh(y, a, ["a", "b"])
    np.testing.assert_allclose(w, [2/3, 2/3, 2/3, 2, 2, 2/3, 2/3, 2/3, 1])
    assert w.sum() == pytest.approx(len(y))


def test_supported_equalized_odds_matches_reference_and_keeps_all_groups_in_audit():
    y = np.tile(np.repeat([0, 1], 25), 2)
    groups = np.repeat(["a", "b"], 50)
    prediction = np.r_[np.repeat([0, 1], 25), np.zeros(50)]
    y, groups, prediction = np.append(y, 0), np.append(groups, "small"), np.append(prediction, 1)
    compare = groups != "small"
    expected = equalized_odds_difference(y[compare], prediction[compare], sensitive_features=groups[compare])
    assert support(y, groups) == ["a", "b"]
    assert selection_metrics(y, prediction, groups)["supported_race_eod"] == pytest.approx(expected)
    data = pd.DataFrame({TARGET: y, "race": groups, "sex": "observed"})
    result = evaluate(data, prediction, prediction, prediction)
    audited = result["group_reports"]["race"]["decision_audit"]
    assert len(audited["by_group"]) == 3
    assert any("SMALL_GROUP" in message for message in audited["warnings"])
    assert next(item for item in audited["disparities"] if item["metric"] == "equalized_odds_difference")["value"] is None


def test_threshold_optimizer_accepts_only_supported_races_and_preserves_fallback():
    score = np.tile(np.linspace(.05, .95, 50), 2)
    data = pd.DataFrame({TARGET: np.tile(np.repeat([0, 1], 25), 2), "race": np.repeat(["a", "b"], 50)})
    policy = fit_policy(BY_NAME["threshold_equalized_odds"], None, data, score)
    assert policy.uses_race and set(policy.groups) == {"a", "b"}
    examples = pd.DataFrame({"race": ["not present", "not present", "a"]})
    chance = policy.action(np.array([.49, .50, .4]), examples, None)
    np.testing.assert_array_equal(chance[:2], [0, 1])


def test_reproducible_draws_depend_on_case_id_and_seed():
    ids = ["case-a", "case-b", "case-c"]
    draws = uniform_draws(ids)
    np.testing.assert_array_equal(draws[::-1], uniform_draws(ids[::-1]))
    assert np.all((draws >= 0) & (draws < 1))
    assert not np.array_equal(draws, uniform_draws(ids, seed=1))


def test_grid_error_objective_remains_overall_with_controls():
    X = np.arange(5).reshape(-1, 1)
    y, decision = [0, 1, 0, 1, 1], [0, 1, 0, 0, 0]
    groups = ["a", "a", "a", "b", "b"]
    original, adapter = ErrorRate(), ErrorRateWithControls()
    original.load_data(X, y, sensitive_features=groups)
    adapter.load_data(X, y, sensitive_features=groups, control_features=["common"] * 3 + ["small"] * 2)
    np.testing.assert_array_equal(original.gamma(lambda _: decision), adapter.gamma(lambda _: decision))


def test_dynamic_feature_count_and_score_inference_need_no_demographics():
    data = pd.DataFrame({"x": [-3, -1, 1, 3], "second": [1, 0, 1, 0], TARGET: [0, 0, 1, 1]})
    for fields in (["x"], ["x", "second"]):
        names, transform, estimator, values = logistic_parts(data, "all24", fields)
        estimator.fit(values, data[TARGET])
        model = DecisionModel(ScoreModel(names, transform, [estimator], [1.0]), Policy())
        score, decisions, chance = model.predict(data[fields])
        np.testing.assert_array_equal(decisions, score >= .50)
        np.testing.assert_array_equal(decisions, chance)
        assert len(model.score_model.features) == len(fields)


def test_paired_intervals_preserve_identical_predictions_and_undefined_gaps():
    rows = pd.DataFrame({TARGET: np.r_[np.tile([0, 1], 30), np.zeros(30, int)],
                         "race": ["a"] * 60 + ["b"] * 30, "sex": ["f"] * 90})
    before = rows[TARGET].to_numpy()
    result = paired(rows, before, before, repeats=100)
    assert result["accuracy"]["interval"] == [0, 0]
    assert result["all_group_gap_differences"]["race"]["equalized_odds_difference"]["before"] is None
    assert result["supported_race_eod"]["interval"] is None


def test_budget_selection_uses_inner_accuracy_floor_and_falls_back_when_needed():
    def row(accuracy, gap):
        return {"accuracy": accuracy, "supported_race_eod": gap,
                "positive_assignment_rate": .5, "balanced_accuracy": .68}

    roles = choose_candidates({"baseline": row(.70, .4), "class_weights": row(.695, .25),
                              "group_tpr_0.50": row(.689, .1)})
    assert roles["budget_A"] == "baseline"
    assert roles["budget_B"] == "class_weights"
    assert roles["budget_D"] == "group_tpr_0.50"
    assert roles["interpretable"] == "class_weights"
