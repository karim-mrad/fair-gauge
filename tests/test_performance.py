import pandas as pd
import pytest
from fair_gauge.core.performance import summarize_performance


@pytest.mark.parametrize("column", ["y_pred", "y_true"])
@pytest.mark.parametrize("invalid", [2, pd.NA, "1"])
def test_performance_rejects_invalid_normalized_labels(column, invalid):
    evaluation_df = pd.DataFrame({"y_pred": [0, 1]})
    evaluation_df[column] = [0, invalid]
    with pytest.raises(ValueError, match=column):
        summarize_performance(evaluation_df)


def test_summarize_performance_with_predictions_only():
    rows = pd.DataFrame({"y_pred": [1, 0, 1, 1]})

    summary = summarize_performance(rows)
    selection_rate = summary.rates["selection_rate"]

    assert summary.row_count == 4
    assert selection_rate.numerator == 3
    assert selection_rate.denominator == 4
    assert selection_rate.value == 0.75
    assert summary.confusion_counts is None

def test_summarize_performance_with_observed_outcomes():
    rows = pd.DataFrame({
        "y_true": [1, 0, 1, 0],
        "y_pred": [1, 0, 1, 1],
    })

    summary = summarize_performance(rows)
    counts = summary.confusion_counts

    assert counts is not None
    assert counts.true_positives == 2
    assert counts.true_negatives == 1
    assert counts.false_positives == 1
    assert counts.false_negatives == 0

def test_summarize_performance_calculates_accuracy():
    rows = pd.DataFrame({
        "y_true": [1, 0, 1, 0],
        "y_pred": [1, 0, 0, 0],
    })

    accuracy = summarize_performance(rows).rates["accuracy"]

    assert accuracy.numerator == 3
    assert accuracy.denominator == 4
    assert accuracy.value == 0.75

def test_summarize_performance_calculates_precision():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 1, 0, 0],
        "y_pred": [1, 0, 1, 1],
    })

    precision = summarize_performance(evaluation_df).rates["precision"]

    assert precision.numerator == 1
    assert precision.denominator == 3
    assert precision.value == 1 / 3


def test_precision_is_undefined_without_predicted_positives():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 0],
        "y_pred": [0, 0],
    })

    precision = summarize_performance(evaluation_df).rates["precision"]

    assert precision.numerator == 0
    assert precision.denominator == 0
    assert precision.value is None
    assert precision.undefined_reason == "No predicted positives."

def test_summarize_performance_calculates_true_positive_rate():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 1, 1, 0],
        "y_pred": [1, 0, 0, 1],
    })

    tpr = summarize_performance(evaluation_df).rates["tpr"]

    assert tpr.numerator == 1
    assert tpr.denominator == 3
    assert tpr.value == 1 / 3


def test_true_positive_rate_is_undefined_without_actual_positives():
    evaluation_df = pd.DataFrame({
        "y_true": [0, 0],
        "y_pred": [1, 0],
    })

    tpr = summarize_performance(evaluation_df).rates["tpr"]

    assert tpr.numerator == 0
    assert tpr.denominator == 0
    assert tpr.value is None
    assert tpr.undefined_reason == "No actual positives."

def test_summarize_performance_calculates_false_positive_rate():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 0, 0, 0],
        "y_pred": [0, 1, 1, 0],
    })

    fpr = summarize_performance(evaluation_df).rates["fpr"]

    assert fpr.numerator == 2
    assert fpr.denominator == 3
    assert fpr.value == 2 / 3


def test_false_positive_rate_is_undefined_without_actual_negatives():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 1],
        "y_pred": [1, 0],
    })

    fpr = summarize_performance(evaluation_df).rates["fpr"]

    assert fpr.numerator == 0
    assert fpr.denominator == 0
    assert fpr.value is None
    assert fpr.undefined_reason == "No actual negatives."

def test_summarize_performance_calculates_false_negative_rate():
    evaluation_df = pd.DataFrame({
        "y_true": [1, 1, 1, 0, 0],
        "y_pred": [1, 0, 0, 1, 0],
    })

    fnr = summarize_performance(evaluation_df).rates["fnr"]

    assert fnr.numerator == 2
    assert fnr.denominator == 3
    assert fnr.value == 2 / 3


def test_false_negative_rate_is_undefined_without_actual_positives():
    evaluation_df = pd.DataFrame({
        "y_true": [0, 0],
        "y_pred": [1, 0],
    })

    fnr = summarize_performance(evaluation_df).rates["fnr"]

    assert fnr.numerator == 0
    assert fnr.denominator == 0
    assert fnr.value is None
    assert fnr.undefined_reason == "No actual positives."

@pytest.mark.parametrize(
    ("predictions", "expected_counts", "expected_accuracy", "expected_selection_rate"),
    [
        pytest.param([1, 1], (1, 0, 1, 0), 0.5, 1.0, id="all-positive"),
        pytest.param([0, 0], (0, 1, 0, 1), 0.5, 0.0, id="all-negative"),
        pytest.param([1, 0], (1, 1, 0, 0), 1.0, 0.5, id="perfect"),
        pytest.param([0, 1], (0, 0, 1, 1), 0.0, 0.5, id="all-incorrect"),
    ],
)
def test_summarize_performance_prediction_patterns(
    predictions, expected_counts, expected_accuracy, expected_selection_rate
):
    evaluation_df = pd.DataFrame({"y_true": [1, 0], "y_pred": predictions})

    summary = summarize_performance(evaluation_df)
    counts = summary.confusion_counts

    assert counts is not None
    assert (
        counts.true_positives,
        counts.true_negatives,
        counts.false_positives,
        counts.false_negatives,
    ) == expected_counts
    assert summary.rates["accuracy"].value == expected_accuracy
    assert summary.rates["selection_rate"].value == expected_selection_rate
