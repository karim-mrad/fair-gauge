from dataclasses import replace

import pytest

from fair_gauge.config import AuditConfig
from fair_gauge.core.fairness import equalized_odds_difference
from fair_gauge.reporting.interpretation import fairness_findings
from fair_gauge.results import AuditResult, ConfidenceInterval, DisparityEstimate, PerformanceSummary, RateEstimate


@pytest.mark.parametrize(("limit", "bounds", "status"), [
    (None, (.15, .25), "Observed gap"),
    (10, (.15, .25), "Disparity to review"),
    (25, (.15, .25), "Within review limit"),
    (20, (.15, .25), "Inconclusive"),
    (10, None, "Inconclusive"),
])
def test_review_status_uses_the_gap_interval_and_selected_breakdown(limit, bounds, status):
    lower = PerformanceSummary(100, {"selection_rate": RateEstimate(20, 100, .2)}, group_values={"site": "A"})
    higher = PerformanceSummary(100, {"selection_rate": RateEstimate(40, 100, .4)}, group_values={"site": "B"})
    other_breakdown = PerformanceSummary(
        100, {"selection_rate": RateEstimate(100, 100, 1)}, group_values={"channel": "Desk"},
    )
    interval = None if bounds is None else ConfidenceInterval("bootstrap", .95, *bounds)
    result = AuditResult(
        lower, {"disparity_breakdown": ["site"], "review_limit_pp": limit},
        by_group=[lower, other_breakdown, higher],
        disparities=[DisparityEstimate("demographic_parity_difference", .2, interval=interval)],
    )
    finding, = fairness_findings(result)
    assert finding.status == status
    assert "site = A at 20.0% (20/100)" in finding.text
    assert "site = B at 40.0% (40/100)" in finding.text
    assert "Desk" not in finding.text
    assert "observed gap was 20 percentage points" in finding.text


def test_equalized_odds_explains_the_low_support_false_positive_gap():
    large = PerformanceSummary(
        85, {"tpr": RateEstimate(84, 84, 1), "fpr": RateEstimate(1, 1, 1)}, group_values={"Area": "large"},
    )
    small = PerformanceSummary(
        314, {"tpr": RateEstimate(6, 22, 6/22), "fpr": RateEstimate(1, 292, 1/292)}, group_values={"Area": "small"},
    )
    groups = [large, small]
    estimate = replace(equalized_odds_difference(groups), interval=ConfidenceInterval("exact", .95, .5, 1))
    result = AuditResult(
        large, {"review_limit_pp": 10, "min_metric_denominator": 10},
        by_group=groups, disparities=[estimate],
    )
    finding, = fairness_findings(result)
    assert finding.status == "Insufficient data"
    assert "Area = large at 100.0% (1/1)" in finding.text
    assert "Area = large has 1 observed negative" in finding.text
    assert "false-positive gap" in finding.text


@pytest.mark.parametrize("limit", [-1, 101, float("nan"), True])
def test_review_limit_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match="fairness review limit"):
        AuditConfig(["site"], review_limit_pp=limit)
