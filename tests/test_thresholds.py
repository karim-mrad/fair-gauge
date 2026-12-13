import pandas as pd
import pytest

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.core.thresholds import predictions_at_cutoff
from fair_gauge.gui.presentation import audit_text, cutoff_text
from fair_gauge.workflows import audit_csv


def test_threshold_sweep_changes_metrics_and_keeps_supplied_baseline():
    data = pd.DataFrame({
        "district": ["North"] * 3 + ["South"] * 3,
        "actual": [1, 0, 0, 1, 1, 0],
        "prediction": [0, 0, 1, 0, 1, 1],
        "risk": [6, 5, 4, 8, 7, 4],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        target_column="actual",
        prediction_column="prediction",
        score_column="risk",
        exclude_low_support=False,
    )

    baseline = audit(data, config, n_resamples=40)
    result = audit(
        data, config, n_resamples=40, thresholds=[5, 8], threshold_operator=">="
    )

    assert result.overall == baseline.overall
    assert result.overall.rates["selection_rate"].value == 0.50
    assert result.by_group == baseline.by_group
    assert result.disparities == baseline.disparities

    at_five, at_eight = result.threshold_results
    assert [at_five.threshold, at_eight.threshold] == [5, 8]
    assert at_five.overall.rates["selection_rate"].numerator == 4
    assert at_eight.overall.rates["selection_rate"].numerator == 1
    assert at_five.overall.rates["accuracy"].value == pytest.approx(5 / 6)
    assert at_eight.overall.rates["accuracy"].value == pytest.approx(4 / 6)

    for cutoff_result, expected_gap in [(at_five, 0.0), (at_eight, 1 / 3)]:
        parity_gap = next(
            disparity for disparity in cutoff_result.disparities
            if disparity.metric == "demographic_parity_difference"
        )
        assert parity_gap.value == pytest.approx(expected_gap)
        assert "Threshold comparisons are exploratory." in cutoff_result.warnings

    assert result.metadata["threshold_exploration"]["operator"] == ">="


@pytest.mark.parametrize(("score_column", "message"), [
    (None, "Threshold exploration requires scores."),
    ("risk", "Threshold exploration requires at least one usable score."),
])
def test_threshold_exploration_warns_when_scores_are_unavailable(score_column, message):
    data = pd.DataFrame({
        "district": ["North", "South"],
        "prediction": [1, 0],
        "risk": [None, None],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        prediction_column="prediction",
        score_column=score_column,
    )

    result = audit(data, config, n_resamples=40, thresholds=[5])

    assert result.threshold_results == []
    assert result.overall.row_count == 2
    assert message in result.warnings


def test_threshold_sweep_excludes_missing_scores_and_explains_lost_reference():
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South", "West", "West"],
        "prediction": [1, 0, 1, 0, 0, 1],
        "risk": [5, 6, None, None, 4, 8],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        prediction_column="prediction",
        score_column="risk",
    )
    reference = {"district": "South"}

    result = audit(
        data, config, n_resamples=40, reference_group=reference,
        thresholds=[5, 8], threshold_operator="<=",
    )

    assert result.overall.row_count == 6
    assert result.metadata["reference_group"] == reference
    metadata = result.metadata["threshold_exploration"]
    assert metadata["excluded_source_row_ids"] == [3, 4]
    assert metadata["reference_group"] is None
    assert [entry.overall.row_count for entry in result.threshold_results] == [4, 4]
    assert [
        entry.overall.rates["selection_rate"].numerator
        for entry in result.threshold_results
    ] == [2, 4]
    assert any(
        "no usable scores" in warning
        for warning in result.threshold_results[0].warnings
    )

def test_existing_run_compares_raw_scores_without_changing_the_baseline():
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "prediction": [1, 0, 1, 0],
        "risk": [4, 7, 9, None],
    })
    config = AuditConfig(
        sensitive_columns=["district"], prediction_column="prediction", score_column="risk",
        confidence_level=0.9,
    )
    run = audit_csv(data, config, n_resamples=40)
    original = run.result.to_dict()
    explanation = run.explain(1)

    compared = run.compare_cutoffs([4, 8], operator="<=")

    assert run.result.to_dict() == original
    assert run.explain(1) == explanation
    assert compared.overall == run.result.overall
    assert compared.metadata["threshold_exploration"]["excluded_source_row_ids"] == [4]
    first, second = compared.threshold_results
    assert (first.overall.row_count, second.overall.row_count) == (3, 3)
    assert first.overall.rates["selection_rate"].numerator == 1
    assert second.overall.rates["selection_rate"].numerator == 2
    assert first.overall.rates["selection_rate"].interval.level == 0.9

    text = cutoff_text(compared)
    assert "Baseline" in text and "<= 4" in text and "<= 8" in text
    assert "Alternatives use 3 scored rows out of 4 audited rows" in text
    assert "district = South" in text and "Demographic parity difference" in text
    assert "90% interval" in text


def test_existing_run_preserves_probability_range_validation():
    data = pd.DataFrame({"district": ["North", "South"], "probability": [0.25, 0.75]})
    config = AuditConfig(
        sensitive_columns=["district"], score_column="probability", score_scale="probability",
        score_cutoff=0.5, score_operator=">=",
    )
    run = audit_csv(data, config, n_resamples=40)

    with pytest.raises(ValueError, match="between 0 and 1"):
        run.compare_cutoffs([2.5], operator=">=")


@pytest.mark.parametrize(("operator", "scores", "message"), [
    ("==", [4, 6], "Use one of"),
    ("<=", [4, None], "Cannot apply a cutoff to missing scores"),
])
def test_binary_cutoff_rejects_unknown_direction_and_missing_scores(operator, scores, message):
    with pytest.raises(ValueError, match=message):
        predictions_at_cutoff(pd.Series(scores), 5, operator)


def test_exploration_preserves_a_reference_group_with_some_usable_scores():
    data = pd.DataFrame({
        "district": ["A", "A", "B", "B", "B"],
        "decision": [1, 0, 0, 1, 0],
        "risk": [5, 1, 6, None, 2],
    })
    config = AuditConfig(
        sensitive_columns=["district"], prediction_column="decision", score_column="risk",
    )
    with pytest.raises(ValueError, match="Specify threshold_operator"):
        audit(data, config, n_resamples=40, thresholds=[5])
    with pytest.raises(ValueError, match="n_resamples must be an integer of at least 2"):
        audit(data, config, n_resamples=1)

    reference = {"district": "B"}
    result = audit(
        data, config, n_resamples=40, reference_group=reference, thresholds=[5], threshold_operator=">=",
    )
    metadata = result.metadata["threshold_exploration"]
    assert metadata["reference_group"] == reference
    assert metadata["excluded_source_row_ids"] == [4]
    alternative, = result.threshold_results
    ratio = next(item for item in alternative.disparities if item.metric == "disparate_impact_ratio")
    assert result.overall.row_count == 5
    assert alternative.overall.row_count == 4
    assert ratio.reference_group == reference
    assert ratio.comparison_group == {"district": "A"}
    assert ratio.value == 1.0
    pair = "({'district': 'A'} vs {'district': 'B'})"
    assert f"Disparate impact ratio {pair}" in audit_text(result)
    assert f"Disparate impact ratio {pair}" in cutoff_text(result)
