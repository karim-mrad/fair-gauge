import pytest
import pandas as pd

from fair_gauge.core.fairness import (
    demographic_parity_difference,
    disparate_impact_ratio,
    predictive_parity_difference,
    summarize_by_group,
)
from fair_gauge.core.performance import summarize_performance
from fair_gauge.core.uncertainty import(
     wilson_interval,with_wilson_intervals,
     newcombe_interval,
     pairwise_difference_with_newcombe,
     iter_stratified_bootstrap_samples,
     bootstrap_disparity_values,
     bootstrap_percentile_interval,
     disparity_with_bootstrap_interval,
     rate_gap_bounds,
     bootstrap_group_rate_bounds,
     demographic_parity_with_bootstrap_interval,
     equal_opportunity_with_bootstrap_interval,
     predictive_parity_with_bootstrap_interval,
     accuracy_with_bootstrap_interval,
     equalized_odds_gap_bounds,
     equalized_odds_with_bootstrap_interval
)
from fair_gauge.results import RateEstimate,PerformanceSummary



def test_wilson_interval_matches_reference_bounds():
    rate = RateEstimate(numerator=5, denominator=10, value=0.5)

    interval = wilson_interval(rate)

    assert interval is not None
    assert interval.method == "wilson"
    assert interval.level == 0.95
    assert interval.lower == pytest.approx(0.23659309)
    assert interval.upper == pytest.approx(0.76340691)


def test_wilson_interval_is_unavailable_for_zero_denominator():
    rate = RateEstimate(
        numerator=0,
        denominator=0,
        value=None,
        undefined_reason="No predicted positives.",
    )

    assert wilson_interval(rate) is None

def test_wilson_intervals_use_each_rates_own_denominator():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 1, 0, 0, 0, 0, 0, 0],
        "y_pred": [1, 0, 1, 1, 1, 0, 0, 0],
    })
    summary = summarize_performance(evaluation_df)

    updated = with_wilson_intervals(summary, confidence_level=0.90)
    selection = updated.rates["selection_rate"]
    tpr = updated.rates["tpr"]

    assert selection.value == tpr.value == 0.5
    assert selection.denominator == 8
    assert tpr.denominator == 2
    assert selection.interval is not None
    assert tpr.interval is not None
    assert selection.interval.level == tpr.interval.level == 0.90
    assert tpr.interval.lower < selection.interval.lower
    assert tpr.interval.upper > selection.interval.upper
    assert summary.rates["selection_rate"].interval is None


def test_wilson_intervals_preserve_undefined_rates():
    evaluation_df = pd.DataFrame({"y_true": [1, 1], "y_pred": [1, 0]})
    summary = summarize_performance(evaluation_df)

    updated = with_wilson_intervals(summary)
    fpr = updated.rates["fpr"]

    assert fpr.value is None
    assert fpr.interval is None
    assert fpr.undefined_reason == "No actual negatives."

def test_newcombe_interval_matches_reference_bounds_and_group_order():
    comparison = RateEstimate(numerator=30, denominator=50, value=0.6)
    reference = RateEstimate(numerator=12, denominator=40, value=0.3)

    interval = newcombe_interval(comparison, reference)
    reversed_interval = newcombe_interval(reference, comparison)

    assert interval is not None
    assert interval.method == "newcombe"
    assert interval.level == 0.95
    assert interval.lower == pytest.approx(0.09286764)
    assert interval.upper == pytest.approx(0.47197713)

    assert reversed_interval is not None
    assert reversed_interval.lower == pytest.approx(-interval.upper)
    assert reversed_interval.upper == pytest.approx(-interval.lower)


def test_newcombe_interval_requires_two_defined_rates():
    comparison = RateEstimate(numerator=3, denominator=5, value=0.6)
    reference = RateEstimate(numerator=0, denominator=0, value=None)

    assert newcombe_interval(comparison, reference) is None

def test_pairwise_difference_includes_newcombe_interval():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 50 + ["South"] * 40,
        "y_pred": [1] * 30 + [0] * 20 + [1] * 12 + [0] * 28,
    })
    north, south = summarize_by_group(evaluation_df, "district")

    difference = pairwise_difference_with_newcombe(north, south, "selection_rate")

    assert difference.value == pytest.approx(0.30)
    assert difference.comparison_group == {"district": "North"}
    assert difference.reference_group == {"district": "South"}
    assert difference.interval is not None
    assert difference.interval.method == "newcombe"
    assert difference.interval.lower == pytest.approx(0.09286764)
    assert difference.interval.upper == pytest.approx(0.47197713)


def test_undefined_pairwise_difference_has_no_newcombe_interval():
    evaluation_df = pd.DataFrame({
        "district": ["North", "South"],
        "y_pred": [1, 0],
    })
    north, south = summarize_by_group(evaluation_df, "district")

    difference = pairwise_difference_with_newcombe(north, south, "tpr")

    assert difference.value is None
    assert difference.interval is None
    assert difference.undefined_reason == "The comparison group's tpr is undefined."


@pytest.mark.parametrize(
    "reference_column",
    [
        pytest.param("district", id="same-group"),
        pytest.param("shift", id="different-partitions"),
    ],
)
def test_newcombe_rejects_invalid_group_pairs(reference_column):
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "shift": ["Day", "Night", "Day", "Night"],
        "y_pred": [1, 0, 0, 1],
    })
    comparison = summarize_by_group(evaluation_df, "district")[0]
    reference = summarize_by_group(evaluation_df, reference_column)[0]

    with pytest.raises(ValueError, match="distinct groups from the same partition"):
        pairwise_difference_with_newcombe(comparison, reference, "selection_rate")


def test_bootstrap_samples_are_reproducible_and_keep_group_sizes():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"],
        "shift": ["Day", "Day", "Day", "Night", "Day"],
        "y_pred": [1, 0, 1, 1, 0],
    })
    columns = ["district", "shift"]
    expected_sizes = evaluation_df.value_counts(columns).to_dict()

    samples = list(iter_stratified_bootstrap_samples(
        evaluation_df, columns, n_resamples=3, seed=42
    ))
    repeated = iter_stratified_bootstrap_samples(
        evaluation_df, columns, n_resamples=3, seed=42
    )

    assert len(samples) == 3
    for sample, repeated_sample in zip(samples, repeated, strict=True):
        pd.testing.assert_frame_equal(sample, repeated_sample)
        pd.testing.assert_frame_equal(sample, evaluation_df.loc[sample.index])
        assert sample.value_counts(columns).to_dict() == expected_sizes

    assert any(not sample.index.is_unique for sample in samples)

def test_bootstrap_disparity_values_skip_undefined_draws():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_true": [1, 0, 0, 0],
        "y_pred": [1, 0, 1, 1],
    })
    n_resamples = 12

    values = bootstrap_disparity_values(
        evaluation_df,
        ["district"],
        predictive_parity_difference,
        n_resamples=n_resamples,
        seed=42,
    )

    assert 0 < len(values) < n_resamples
    assert all(value == 1.0 for value in values)

def test_bootstrap_percentile_interval_uses_requested_quantiles():
    interval = bootstrap_percentile_interval([0.4, 0.1, 0.3, 0.2, 0.5])

    assert interval is not None
    assert interval.method == "stratified_bootstrap_percentile"
    assert interval.level == 0.95
    assert interval.lower == pytest.approx(0.11)
    assert interval.upper == pytest.approx(0.49)


@pytest.mark.parametrize("values", [[], [0.3], [0.3, 0.3, 0.3]])
def test_bootstrap_percentile_interval_requires_variation(values):
    assert bootstrap_percentile_interval(values) is None

def _south_to_north_ratio(summaries):
    by_district = {summary.group_values["district"]: summary for summary in summaries}
    return disparate_impact_ratio(
        comparison_summary=by_district["South"],
        reference_summary=by_district["North"],
    )


def test_bootstrap_attaches_reproducible_interval_and_metadata():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 20 + ["South"] * 20,
        "y_pred": [1] * 15 + [0] * 5 + [1] * 10 + [0] * 10,
    })

    result, metadata = disparity_with_bootstrap_interval(
        evaluation_df, ["district"], _south_to_north_ratio, n_resamples=40, seed=42
    )
    repeated = disparity_with_bootstrap_interval(
        evaluation_df, ["district"], _south_to_north_ratio, n_resamples=40, seed=42
    )

    assert (result, metadata) == repeated
    assert result.value == pytest.approx(2 / 3)
    assert result.interval is not None
    assert result.interval.method == "stratified_bootstrap_percentile"
    assert metadata["seed"] == 42
    assert metadata["valid_resamples"] == metadata["requested_resamples"] == 40
    assert metadata["excluded_resamples"] == 0
    assert metadata["quantiles"] == pytest.approx([0.025, 0.975])


def test_bootstrap_reports_undefined_draws_and_preserves_point_estimate():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_pred": [1, 0, 1, 0],
    })

    result, metadata = disparity_with_bootstrap_interval(
        evaluation_df, ["district"], _south_to_north_ratio, n_resamples=12, seed=42
    )

    assert result.value == 1.0
    assert result.interval is None
    assert 0 < metadata["valid_resamples"] < 12
    assert metadata["excluded_resamples"] == 12 - metadata["valid_resamples"]
    assert metadata["interval_unavailable_reason"] == (
        "Some bootstrap draws had undefined results."
    )


def test_percentile_bootstrap_skips_the_overall_gap_for_tied_groups():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 4 + ["South"] * 4 + ["West"] * 4,
        "y_pred": [1, 1, 0, 0] * 3,
    })

    disparity, metadata = disparity_with_bootstrap_interval(
        evaluation_df, ["district"], demographic_parity_difference,
        n_resamples=20, seed=42,
    )

    assert disparity.value == 0.0
    assert disparity.interval is None
    assert metadata["attempted_resamples"] == 0
    assert metadata["interval_unavailable_reason"] == (
        "Percentile bootstrap requires a fixed comparison and reference group."
    )


def test_percentile_bootstrap_rejects_switching_the_compared_groups():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 20 + ["South"] * 20 + ["West"] * 20,
        "y_pred": [1, 0] * 30,
    })
    pairs = []

    def highest_to_lowest_ratio(summaries):
        ranked = sorted(summaries, key=lambda group: group.rates["selection_rate"].value)
        estimate = disparate_impact_ratio(ranked[-1], ranked[0])
        pairs.append((estimate.comparison_group, estimate.reference_group))
        return estimate

    result, metadata = disparity_with_bootstrap_interval(
        evaluation_df, ["district"], highest_to_lowest_ratio, n_resamples=40, seed=42
    )

    assert (result.comparison_group, result.reference_group) == pairs[0]
    assert result.value == 1.0
    switched = sum(pair != pairs[0] for pair in pairs[1:])
    assert 0 < switched < 40
    assert result.interval is None
    assert metadata["attempted_resamples"] == 40
    assert metadata["valid_resamples"] == 40 - switched
    assert metadata["excluded_resamples"] == switched
    assert "changed" in metadata["interval_unavailable_reason"]


@pytest.mark.parametrize(
    ("group_bounds", "expected_gap_bounds"),
    [
        pytest.param(
            [(0.20, 0.40), (0.30, 0.50), (0.35, 0.55)],
            (0.0, 0.35),
            id="all-ranges-overlap",
        ),
        pytest.param(
            [(0.10, 0.20), (0.25, 0.40), (0.50, 0.60)],
            (0.30, 0.50),
            id="separated-ranges",
        ),
        pytest.param(
            [(0.20, 0.80), (0.40, 0.60)],
            (0.0, 0.40),
            id="widest-range-belongs-to-one-group",
        ),
    ],
)
def test_rate_gap_bounds(group_bounds, expected_gap_bounds):
    assert rate_gap_bounds(group_bounds) == pytest.approx(expected_gap_bounds)


def test_rate_gap_bounds_requires_two_groups():
    assert rate_gap_bounds([(0.20, 0.40)]) is None

def test_bootstrap_group_rate_bounds_allow_a_zero_gap_for_tied_rates():
    rates = [
        RateEstimate(numerator=50, denominator=100, value=0.5),
        RateEstimate(numerator=40, denominator=80, value=0.5),
        RateEstimate(numerator=35, denominator=70, value=0.5),
    ]

    bounds = bootstrap_group_rate_bounds(rates, n_resamples=200, seed=42)
    repeated = bootstrap_group_rate_bounds(rates, n_resamples=200, seed=42)

    assert bounds is not None
    assert bounds == repeated
    assert len(bounds) == 3

    gap_bounds = rate_gap_bounds(bounds)
    assert gap_bounds is not None
    lower, upper = gap_bounds
    assert lower == 0.0
    assert 0.0 < upper <= 1.0


def test_bootstrap_group_rate_bounds_are_unavailable_at_boundary():
    rates = [
        RateEstimate(numerator=0, denominator=10, value=0.0),
        RateEstimate(numerator=5, denominator=10, value=0.5),
    ]

    assert bootstrap_group_rate_bounds(rates, n_resamples=200, seed=42) is None

def test_demographic_parity_interval_includes_zero_for_tied_groups():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 100 + ["South"] * 100 + ["West"] * 100,
        "y_pred": ([1] * 50 + [0] * 50) * 3,
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = demographic_parity_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    assert result.value == 0.0
    assert result.interval is not None
    assert result.interval.method == "stratified_bootstrap_simultaneous_bounds"
    assert result.interval.level == 0.95
    assert result.interval.lower == 0.0
    assert 0.0 < result.interval.upper <= 1.0


def test_demographic_parity_keeps_point_estimate_when_bounds_are_unavailable():
    evaluation_df = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "y_pred": [0, 0, 1, 0],
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = demographic_parity_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    assert result.value == 0.5
    assert result.interval is None

def test_equal_opportunity_interval_uses_group_true_positive_rates():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 200 + ["South"] * 200,
        "y_true": ([1] * 100 + [0] * 100) * 2,
        "y_pred": (
            [1] * 80 + [0] * 20 + [1] * 20 + [0] * 80
            + [1] * 20 + [0] * 80 + [1] * 80 + [0] * 20
        ),
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = equal_opportunity_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    assert result.metric == "equal_opportunity_difference"
    assert result.value == pytest.approx(0.60)
    assert result.interval is not None
    assert 0.0 < result.interval.lower < result.value < result.interval.upper <= 1.0


def test_equal_opportunity_interval_requires_observed_outcomes():
    evaluation_df = pd.DataFrame({
        "district": ["North", "South"],
        "y_pred": [1, 0],
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = equal_opportunity_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    assert result.value is None
    assert result.interval is None

def test_predictive_parity_interval_uses_predicted_positive_counts():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 100 + ["South"] * 100,
        "y_pred": ([1] * 20 + [0] * 80) * 2,
        "y_true": [1] * 16 + [0] * 84 + [1] * 4 + [0] * 96,
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = predictive_parity_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    precision_bounds = bootstrap_group_rate_bounds(
        [
            RateEstimate(numerator=16, denominator=20, value=0.8),
            RateEstimate(numerator=4, denominator=20, value=0.2),
        ],
        n_resamples=200,
        seed=42,
    )
    assert precision_bounds is not None
    expected_bounds = rate_gap_bounds(precision_bounds)
    assert expected_bounds is not None

    assert result.metric == "predictive_parity_difference"
    assert result.value == pytest.approx(0.60)
    assert result.interval is not None
    assert (result.interval.lower, result.interval.upper) == pytest.approx(expected_bounds)

def test_accuracy_interval_uses_all_evaluation_rows_in_each_group():
    evaluation_df = pd.DataFrame({
        "district": ["North"] * 10 + ["South"] * 20,
        "y_pred": [0] * 30,
        "y_true": [0] * 8 + [1] * 2 + [0] * 4 + [1] * 16,
    })
    summaries = summarize_by_group(evaluation_df, "district")

    result = accuracy_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42, confidence_level=0.90
    )

    accuracy_bounds = bootstrap_group_rate_bounds(
        [
            RateEstimate(numerator=8, denominator=10, value=0.8),
            RateEstimate(numerator=4, denominator=20, value=0.2),
        ],
        n_resamples=200,
        seed=42,
        confidence_level=0.90,
    )
    assert accuracy_bounds is not None
    expected_bounds = rate_gap_bounds(accuracy_bounds)
    assert expected_bounds is not None

    assert result.metric == "accuracy_difference"
    assert result.value == pytest.approx(0.60)
    assert result.interval is not None
    assert result.interval.level == 0.90
    assert (result.interval.lower, result.interval.upper) == pytest.approx(expected_bounds)

@pytest.mark.parametrize(
    ("bootstrap_interval", "rate_key"),
    [
        (demographic_parity_with_bootstrap_interval, "selection_rate"),
        (equal_opportunity_with_bootstrap_interval, "tpr"),
        (predictive_parity_with_bootstrap_interval, "precision"),
        (accuracy_with_bootstrap_interval, "accuracy"),
    ],
)
def test_group_rate_gap_intervals_report_bootstrap_diagnostics(
    bootstrap_interval, rate_key
):
    reference = PerformanceSummary(
        row_count=100, rates={rate_key: RateEstimate(50, 100, 0.50)}
    )
    comparison = PerformanceSummary(
        row_count=100, rates={rate_key: RateEstimate(75, 100, 0.75)}
    )
    boundary = PerformanceSummary(
        row_count=100, rates={rate_key: RateEstimate(0, 100, 0.0)}
    )
    settings = dict(n_resamples=200, seed=42, confidence_level=0.90)
    metadata = {
        "sampling_unit": "row",
        "resampling_method": "binomial_counts",
        "seed": 42,
        "requested_resamples": 200,
        "quantiles": [0.90],
    }

    result = bootstrap_interval([reference, comparison], **settings)
    assert result.value == 0.25
    assert result.interval is not None
    assert result.bootstrap_metadata == {**metadata, "valid_resamples": 200}

    result = bootstrap_interval([reference, boundary], **settings)
    assert result.value == 0.50
    assert result.interval is None
    assert result.bootstrap_metadata == {
        **metadata,
        "valid_resamples": 0,
        "interval_unavailable_reason": "A rate is at the boundary (0 or 1).",
    }


def test_equalized_odds_bounds_can_take_endpoints_from_different_gaps():
    # TPR gap ranges from 0.60 - 0.30 = 0.30 to 0.70 - 0.20 = 0.50.
    tpr_bounds = [(0.20, 0.30), (0.60, 0.70)]

    # FPR gap ranges from 0.50 - 0.40 = 0.10 to 0.80 - 0.10 = 0.70.
    fpr_bounds = [(0.10, 0.40), (0.50, 0.80)]

    bounds = equalized_odds_gap_bounds(tpr_bounds, fpr_bounds)

    assert bounds == pytest.approx((0.30, 0.70))
    
def test_equalized_odds_interval_uses_joint_tpr_and_fpr_bounds():
    tprs = [RateEstimate(80, 100, 0.80), RateEstimate(50, 100, 0.50)]
    fprs = [RateEstimate(20, 100, 0.20), RateEstimate(70, 100, 0.70)]
    summaries = [
        PerformanceSummary(row_count=200, rates={"tpr": tpr, "fpr": fpr})
        for tpr, fpr in zip(tprs, fprs)
    ]
    settings = dict(n_resamples=200, seed=42, confidence_level=0.90)

    joint_bounds = bootstrap_group_rate_bounds(tprs + fprs, **settings)
    assert joint_bounds is not None
    expected = equalized_odds_gap_bounds(joint_bounds[:2], joint_bounds[2:])
    assert expected is not None

    result = equalized_odds_with_bootstrap_interval(summaries, **settings)

    assert result.value == pytest.approx(0.50)
    assert result.interval is not None
    assert result.interval.level == 0.90
    assert (result.interval.lower, result.interval.upper) == pytest.approx(expected)
    assert result.bootstrap_metadata == {
        "sampling_unit": "row",
        "resampling_method": "binomial_counts",
        "seed": 42,
        "requested_resamples": 200,
        "valid_resamples": 200,
        "quantiles": [0.90],
    }
    
@pytest.mark.parametrize(
    ("north_fpr", "expected_value", "expected_reason"),
    [
        pytest.param(
            RateEstimate(0, 0, None),
            None,
            "A group has an undefined false positive rate.",
            id="no-actual-negatives",
        ),
        pytest.param(
            RateEstimate(0, 10, 0.0),
            0.50,
            None,
            id="zero-false-positives",
        ),
    ],
)
def test_equalized_odds_preserves_result_when_interval_is_unavailable(
    north_fpr, expected_value, expected_reason
):
    tpr = RateEstimate(5, 10, 0.50)
    summaries = [
        PerformanceSummary(
            row_count=10 + north_fpr.denominator,
            rates={"tpr": tpr, "fpr": north_fpr},
        ),
        PerformanceSummary(
            row_count=20,
            rates={"tpr": tpr, "fpr": RateEstimate(5, 10, 0.50)},
        ),
    ]

    result = equalized_odds_with_bootstrap_interval(
        summaries, n_resamples=200, seed=42
    )

    assert result.value == expected_value
    assert result.undefined_reason == expected_reason
    assert result.interval is None
    metadata = result.bootstrap_metadata
    assert metadata is not None
    assert metadata["requested_resamples"] == 200
    assert metadata["valid_resamples"] == 0
    assert metadata["interval_unavailable_reason"] == (
        "The original disparity is undefined."
        if expected_value is None
        else "A rate is at the boundary (0 or 1)."
    )


@pytest.mark.parametrize("level", [0, 1])
def test_interval_estimators_reject_invalid_confidence_levels(level):
    rate = RateEstimate(numerator=1, denominator=2, value=0.5)
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 1"):
        wilson_interval(rate, level)
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 1"):
        newcombe_interval(rate, rate, level)
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 1"):
        bootstrap_percentile_interval([0.25, 0.75], level)
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 1"):
        bootstrap_group_rate_bounds([rate, rate], n_resamples=20, seed=42, confidence_level=level)


def test_bootstrap_validates_population_and_sample_counts():
    empty = pd.DataFrame({"group": [], "y_pred": []})
    rows = pd.DataFrame({"group": ["A", "B"], "y_pred": [0, 1]})
    with pytest.raises(ValueError, match="at least one evaluation row"):
        list(iter_stratified_bootstrap_samples(empty, ["group"], n_resamples=2, seed=42))
    with pytest.raises(ValueError, match="at least one bootstrap sample"):
        list(iter_stratified_bootstrap_samples(rows, ["group"], n_resamples=0, seed=42))
    with pytest.raises(ValueError, match="at least two bootstrap samples"):
        disparity_with_bootstrap_interval(
            rows, ["group"], demographic_parity_difference, n_resamples=1, seed=42,
        )
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 1"):
        disparity_with_bootstrap_interval(
            rows, ["group"], demographic_parity_difference, n_resamples=20, seed=42, confidence_level=1,
        )


def test_joint_bounds_handle_incomplete_group_rate_evidence():
    known = RateEstimate(numerator=1, denominator=2, value=0.5)
    undefined = RateEstimate(numerator=0, denominator=0, value=None)
    with pytest.raises(ValueError, match="at least two bootstrap samples"):
        bootstrap_group_rate_bounds([known, known], n_resamples=1, seed=42, confidence_level=0.95)
    assert bootstrap_group_rate_bounds([known], n_resamples=2, seed=42, confidence_level=0.95) is None
    assert bootstrap_group_rate_bounds([known, undefined], n_resamples=2, seed=42, confidence_level=0.95) is None
    with pytest.raises(ValueError, match="TPR and FPR bounds must cover the same groups"):
        equalized_odds_gap_bounds([(0.1, 0.2)], [])
    assert equalized_odds_gap_bounds([(0.1, 0.2)], [(0.3, 0.4)]) is None


def test_constant_sampled_margins_keep_the_disparity_without_an_interval():
    rows = pd.DataFrame({"group": ["A", "A", "B", "B"], "y_pred": [1, 0, 1, 0]})
    groups = summarize_by_group(rows, "group")
    estimate = demographic_parity_with_bootstrap_interval(groups, n_resamples=2, seed=6)
    assert estimate.value == 0
    assert estimate.interval is None
    assert estimate.bootstrap_metadata["valid_resamples"] == 2
    assert estimate.bootstrap_metadata["interval_unavailable_reason"] == "The bootstrap margin is zero."


@pytest.mark.parametrize("estimator", [
    demographic_parity_with_bootstrap_interval,
    equalized_odds_with_bootstrap_interval,
])
def test_disparity_keeps_its_point_estimate_if_joint_bounds_are_unavailable(monkeypatch, estimator):
    import fair_gauge.core.uncertainty as uncertainty

    rows = pd.DataFrame({
        "group": ["A"] * 4 + ["B"] * 4,
        "y_true": [1, 1, 0, 0] * 2,
        "y_pred": [1, 0, 1, 0] * 2,
    })
    groups = summarize_by_group(rows, "group")
    monkeypatch.setattr(uncertainty, "rate_gap_bounds", lambda bounds: None)
    estimate = estimator(groups, n_resamples=20, seed=42)
    assert estimate.value == 0
    assert estimate.interval is None
    assert estimate.bootstrap_metadata["interval_unavailable_reason"] == "At least two groups are required."
