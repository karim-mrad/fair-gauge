import pytest

from fair_gauge.results import (
    AuditResult,
    ConfusionCounts,
    PerformanceSummary,
    RateEstimate,
)


@pytest.fixture
def sample_result():
    counts = ConfusionCounts(
        true_positives=2,
        true_negatives=0,
        false_positives=0,
        false_negatives=0,
    )
    rates = {
        "selection_rate": RateEstimate(numerator=2, denominator=2, value=1.0),
        "fpr": RateEstimate(
            numerator=0,
            denominator=0,
            value=None,
            undefined_reason="No actual negatives.",
        ),
    }

    return AuditResult(
        overall=PerformanceSummary(row_count=2, rates=rates, confusion_counts=counts),
        by_group=[
            PerformanceSummary(
                row_count=2,
                rates=rates,
                confusion_counts=counts,
                group_values={"district": "North"},
            )
        ],
        metadata={
            "columns": {"y_true": "decision", "y_pred": "prediction"},
            "sensitive_columns": ["district"],
            "labels": {"positive": "approved", "negative": "denied"},
            "prediction_source": "csv",
            "confidence_level": 0.95,
            "random_state": 42,
        },
        warnings=["North has no actual negatives."],
    )