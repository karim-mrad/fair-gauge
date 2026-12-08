import pandas as pd
import pytest
import json

from fair_gauge.results import PerformanceSummary, RateEstimate

from fair_gauge.core.fairness import (
    demographic_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    predictive_parity_difference,
    summarize_by_group,
    accuracy_difference,
    pairwise_rate_difference,
)

def test_summarize_by_group_uses_each_groups_own_rows():
    evaluation_df = pd.DataFrame({
        "district": ["North", "South", "North", "North"],
        "y_true": [1, 1, 0, 0],
        "y_pred": [1, 0, 0, 1],
    })

    north, south = summarize_by_group(evaluation_df, "district")

    assert north.group_values == {"district": "North"}
    assert north.row_count == 3
    assert north.rates["selection_rate"].numerator == 2
    assert north.rates["selection_rate"].denominator == 3
    assert north.rates["selection_rate"].value == 2 / 3

    assert south.group_values == {"district": "South"}
    assert south.row_count == 1
    assert south.rates["selection_rate"].value == 0.0


def test_summarize_by_group_rejects_missing_group_values():
    evaluation_df = pd.DataFrame({
        "district": ["North", None],
        "y_pred": [1, 0],
    })

    with pytest.raises(ValueError, match="Missing values in sensitive column 'district'"):
        summarize_by_group(evaluation_df, "district")

def test_demographic_parity_difference_uses_highest_and_lowest_rates():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 2 + ["South"] * 4 + ["East"] * 4,
        "y_pred": [1, 0, 1, 0, 0, 0, 1, 1, 1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = demographic_parity_difference(summaries)

    assert disparity.metric == "demographic_parity_difference"
    assert disparity.value == 0.5


def test_demographic_parity_difference_requires_two_groups():
    evaluation_df = pd.DataFrame({"district": ["North"], "y_pred": [1]})

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = demographic_parity_difference(summaries)

    assert disparity.value is None
    assert disparity.undefined_reason == "At least two groups are required."

def test_equal_opportunity_difference_uses_group_true_positive_rates():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4,
        "y_true": [1, 1, 0, 0, 1, 1, 0, 0],
        "y_pred": [1, 1, 0, 0, 1, 0, 1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = equal_opportunity_difference(summaries)

    assert disparity.metric == "equal_opportunity_difference"
    assert disparity.value == 0.5


@pytest.mark.parametrize(
    "outcomes",
    [
        pytest.param(None, id="outcomes-unavailable"),
        pytest.param([1, 0, 0, 0], id="group-has-no-actual-positives"),
    ],
)
def test_equal_opportunity_difference_requires_defined_group_true_positive_rates(outcomes):
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_pred": [1, 0, 1, 0],
    })
    if outcomes is not None:
        evaluation_df["y_true"] = outcomes

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = equal_opportunity_difference(summaries)

    assert disparity.value is None
    assert disparity.undefined_reason == "A group has an undefined true positive rate."

@pytest.mark.parametrize(
    ("south_predictions", "expected_gap"),
    [
        pytest.param([1, 0, 0, 0], 0.5, id="tpr-gap-is-larger"),
        pytest.param([1, 0, 1, 1], 1.0, id="fpr-gap-is-larger"),
    ],
)
def test_equalized_odds_difference_uses_larger_gap(south_predictions, expected_gap):
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4,
        "y_true": [1, 1, 0, 0] * 2,
        "y_pred": [1, 1, 0, 0] + south_predictions,
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = equalized_odds_difference(summaries)

    assert disparity.metric == "equalized_odds_difference"
    assert disparity.value == expected_gap


@pytest.mark.parametrize(
    ("outcomes", "expected_reason"),
    [
        pytest.param(
            [1, 0, 0, 0],
            "A group has an undefined true positive rate.",
            id="group-has-no-actual-positives",
        ),
        pytest.param(
            [1, 0, 1, 1],
            "A group has an undefined false positive rate.",
            id="group-has-no-actual-negatives",
        ),
    ],
)
def test_equalized_odds_difference_requires_both_gaps(outcomes, expected_reason):
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_true": outcomes,
        "y_pred": [1, 0, 1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = equalized_odds_difference(summaries)

    assert disparity.metric == "equalized_odds_difference"
    assert disparity.value is None
    assert disparity.undefined_reason == expected_reason

def test_disparate_impact_ratio_preserves_comparison_direction():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4,
        "y_pred": [1, 1, 1, 0, 1, 0, 0, 0],
    })

    north, south = summarize_by_group(evaluation_df, "district")
    disparity = disparate_impact_ratio(comparison_summary=south, reference_summary=north)

    assert disparity.metric == "disparate_impact_ratio"
    assert disparity.comparison_group == {"district": "South"}
    assert disparity.reference_group == {"district": "North"}
    assert disparity.value == 1 / 3
    assert disparate_impact_ratio(comparison_summary=north, reference_summary=south).value == 3.0


def test_disparate_impact_ratio_is_undefined_with_zero_reference_rate():
    evaluation_df = pd.DataFrame({
        "district": ["North", "South"],
        "y_pred": [0, 1],
    })

    north, south = summarize_by_group(evaluation_df, "district")
    disparity = disparate_impact_ratio(comparison_summary=south, reference_summary=north)

    assert disparity.value is None
    assert disparity.undefined_reason == "The reference group has a zero selection rate."
    assert disparate_impact_ratio(comparison_summary=north, reference_summary=south).value == 0.0

def test_predictive_parity_difference_uses_group_precision():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4,
        "y_true": [1, 1, 0, 0] * 2,
        "y_pred": [1, 0, 0, 0, 1, 0, 1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = predictive_parity_difference(summaries)

    assert disparity.metric == "predictive_parity_difference"
    assert disparity.value == 0.5


def test_predictive_parity_difference_requires_defined_group_precision():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_true": [1, 0, 1, 0],
        "y_pred": [1, 0, 0, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = predictive_parity_difference(summaries)

    assert disparity.value is None
    assert disparity.undefined_reason == "A group has an undefined precision."

@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        pytest.param("Int64", [1, 2], id="nullable-integer"),
        pytest.param("boolean", [True, False], id="nullable-boolean"),
    ],
)
def test_group_values_can_be_serialized_to_json(dtype, values):
    evaluation_df = pd.DataFrame({
        "district": pd.Series(values, dtype=dtype),
        "y_pred": [1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    group_values = [summary.group_values for summary in summaries]

    assert json.loads(json.dumps(group_values, allow_nan=False)) == [
        {"district": value} for value in values
    ]

def test_accuracy_difference_uses_group_accuracy():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4,
        "y_true": [1, 1, 0, 0, 1, 0, 0, 0],
        "y_pred": [1, 1, 0, 0] * 2,
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = accuracy_difference(summaries)

    assert disparity.metric == "accuracy_difference"
    assert disparity.value == 0.25


def test_accuracy_difference_requires_observed_outcomes():
    evaluation_df = pd.DataFrame({
        "district": ["North", "South"],
        "y_pred": [1, 0],
    })

    summaries = summarize_by_group(evaluation_df, "district")
    disparity = accuracy_difference(summaries)

    assert disparity.value is None
    assert disparity.undefined_reason == "A group has an undefined accuracy."

def test_pairwise_rate_difference_preserves_sign_and_group_labels():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_pred": [1, 1, 1, 0],
    })

    north, south = summarize_by_group(evaluation_df, "district")
    difference = pairwise_rate_difference(south, north, "selection_rate")

    assert difference.metric == "selection_rate_difference"
    assert difference.value == -0.5
    assert difference.comparison_group == {"district": "South"}
    assert difference.reference_group == {"district": "North"}
    assert pairwise_rate_difference(north, south, "selection_rate").value == 0.5


def test_pairwise_rate_difference_requires_both_rates_to_be_defined():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_true": [1, 0, 1, 0],
        "y_pred": [1, 0, 0, 0],
    })

    north, south = summarize_by_group(evaluation_df, "district")
    difference = pairwise_rate_difference(north, south, "precision")

    assert difference.value is None
    assert difference.undefined_reason == "The reference group's precision is undefined."

def test_disparate_impact_is_unavailable_when_the_reference_has_no_rate():
    comparison = summarize_by_group(pd.DataFrame({"district": ["North"], "y_pred": [1]}), "district")[0]
    empty_rate = RateEstimate(numerator=0, denominator=0, value=None)
    reference = PerformanceSummary(0, {"selection_rate": empty_rate}, group_values={"district": "South"})
    result = disparate_impact_ratio(comparison, reference)
    assert result.value is None
    assert result.undefined_reason == "A group has an undefined selection rate."
    assert result.reference_group == {"district": "South"}
