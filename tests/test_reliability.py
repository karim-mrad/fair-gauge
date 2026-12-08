import pytest

from fair_gauge.config import AuditConfig
from fair_gauge.core.reliability import (
    disparity_warnings,
    intersection_warnings,
    subgroup_warnings,
    collect_reliability_warnings
)
from fair_gauge.results import DisparityEstimate, PerformanceSummary, RateEstimate

@pytest.mark.parametrize(
    ("row_count", "expected"),
    [
        (
            29,
            ["SMALL_GROUP: {'district': 'North'} has 29 rows. "
             "The configured minimum is 30."],
        ),
        (30, []),
    ],
)
def test_subgroup_warning_uses_configured_size_boundary(row_count, expected):
    config = AuditConfig(sensitive_columns=["district"], min_group_size=30)
    summary = PerformanceSummary(
        row_count=row_count,
        rates={},
        group_values={"district": "North"},
    )

    assert subgroup_warnings(summary, config) == expected


@pytest.mark.parametrize(
    ("denominator", "warns"),
    [(4, True), (9, True), (10, False)],
)
def test_subgroup_warning_uses_metric_denominator(denominator, warns):
    config = AuditConfig(sensitive_columns=["district"], min_metric_denominator=10)
    summary = PerformanceSummary(
        row_count=100,
        rates={"tpr": RateEstimate(2, denominator, 2 / denominator)},
        group_values={"district": "North"},
    )

    warnings = subgroup_warnings(summary, config)

    if warns:
        assert warnings == [
            f"LOW_DENOMINATOR: {{'district': 'North'}} tpr uses "
            f"{denominator} rows. The configured minimum is 10."
        ]
    else:
        assert warnings == []

def test_undefined_fpr_reports_zero_denominator_and_reason():
    config = AuditConfig(sensitive_columns=["district"])
    summary = PerformanceSummary(
        row_count=100,
        rates={
            "fpr": RateEstimate(
                numerator=0,
                denominator=0,
                value=None,
                undefined_reason="No actual negatives.",
            ),
        },
        group_values={"district": "North"},
    )

    assert subgroup_warnings(summary, config) == [
        "UNDEFINED_METRIC: {'district': 'North'} fpr "
        "is undefined (denominator: 0). No actual negatives."
    ]


def test_disparity_warning_reports_why_bootstrap_bounds_are_unavailable():
    disparity = DisparityEstimate(
        metric="equalized_odds_difference",
        value=0.50,
        bootstrap_metadata={
            "interval_unavailable_reason": "A rate is at the boundary (0 or 1).",
        },
    )

    assert disparity_warnings(disparity) == [
        "BOOTSTRAP_UNAVAILABLE: equalized_odds_difference. "
        "A rate is at the boundary (0 or 1)."
    ]


def test_intersection_warning_counts_only_groups_below_the_minimum():
    config = AuditConfig(
        sensitive_columns=["district", "age_band"],
        min_group_size=30,
    )
    summaries = [
        PerformanceSummary(
            row_count=29,
            rates={},
            group_values={"district": "North", "age_band": "18-29"},
        ),
        PerformanceSummary(
            row_count=30,
            rates={},
            group_values={"district": "South", "age_band": "30-49"},
        ),
    ]

    assert intersection_warnings(summaries, config) == [
        "INTERSECTION_FRAGMENTATION: 1 of 2 observed groups for district, "
        "age_band have fewer than 30 rows."
    ]
    
def test_undefined_disparity_reports_the_comparison_and_reason():
    disparity = DisparityEstimate(
        metric="disparate_impact_ratio",
        value=None,
        comparison_group={"district": "North"},
        reference_group={"district": "South"},
        undefined_reason="The reference group has a zero selection rate.",
    )

    assert disparity_warnings(disparity) == [
        "UNDEFINED_METRIC: disparate_impact_ratio "
        "({'district': 'North'} vs {'district': 'South'}). "
        "The reference group has a zero selection rate."
    ]


def test_collect_reliability_warnings_includes_all_sources():
    config = AuditConfig(
        sensitive_columns=["district", "age_band"],
        min_group_size=30,
        min_metric_denominator=10,
    )
    overall = PerformanceSummary(
        row_count=100,
        rates={"tpr": RateEstimate(2, 4, 0.50)},
    )
    groups = [
        PerformanceSummary(
            row_count=29,
            rates={},
            group_values={"district": "North", "age_band": "18-29"},
        ),
        PerformanceSummary(
            row_count=71,
            rates={},
            group_values={"district": "South", "age_band": "30-49"},
        ),
    ]
    disparity = DisparityEstimate(
        metric="equalized_odds_difference",
        value=0.50,
        bootstrap_metadata={
            "interval_unavailable_reason": "A rate is at the boundary (0 or 1).",
        },
    )

    assert collect_reliability_warnings(overall, groups, [disparity], config) == [
        "LOW_DENOMINATOR: overall tpr uses 4 rows. The configured minimum is 10.",
        "SMALL_GROUP: {'district': 'North', 'age_band': '18-29'} has 29 rows. "
        "The configured minimum is 30.",
        "INTERSECTION_FRAGMENTATION: 1 of 2 observed groups for district, "
        "age_band have fewer than 30 rows.",
        "BOOTSTRAP_UNAVAILABLE: equalized_odds_difference. "
        "A rate is at the boundary (0 or 1).",
    ]

def test_reliability_handles_empty_groups_and_partial_interval_diagnostics():
    config = AuditConfig(sensitive_columns=["district"])
    assert intersection_warnings([], config) == []
    disparity = DisparityEstimate(metric="test_gap", value=0.25, bootstrap_metadata={"valid_resamples": 4})
    assert disparity_warnings(disparity) == []
