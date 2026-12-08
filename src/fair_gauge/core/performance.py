import pandas as pd

from fair_gauge.results import PerformanceSummary, RateEstimate, ConfusionCounts


def summarize_performance(evaluation_df: pd.DataFrame):
    label_columns = ("y_pred", "y_true") if "y_true" in evaluation_df else ("y_pred",)
    for column in label_columns:
        if not evaluation_df[column].isin([0, 1]).all():
            raise ValueError(f"Normalized column {column!r} must contain only 0 or 1.")

    row_count = len(evaluation_df)
    predicted_positives = int(evaluation_df["y_pred"].eq(1).sum())

    selection_rate = RateEstimate(
        numerator=predicted_positives,
        denominator=row_count,
        value=predicted_positives / row_count if row_count else None,
        undefined_reason="No evaluation rows." if row_count == 0 else None,
    )

    rates = {"selection_rate": selection_rate}

    confusion_counts = None

    if "y_true" in evaluation_df.columns:
        actual_positive = evaluation_df["y_true"].eq(1)
        actual_negative = evaluation_df["y_true"].eq(0)
        predicted_positive = evaluation_df["y_pred"].eq(1)
        predicted_negative = evaluation_df["y_pred"].eq(0)

        confusion_counts = ConfusionCounts(
            true_positives=int((actual_positive & predicted_positive).sum()),
            true_negatives=int((actual_negative & predicted_negative).sum()),
            false_positives=int((actual_negative & predicted_positive).sum()),
            false_negatives=int((actual_positive & predicted_negative).sum()),
        )

        correct_predictions = (confusion_counts.true_positives + confusion_counts.true_negatives)
        rates["accuracy"] = RateEstimate(
            numerator=correct_predictions,
            denominator=row_count,
            value=correct_predictions / row_count if row_count else None,
            undefined_reason="No evaluation rows." if row_count == 0 else None,
        )

        true_positives = confusion_counts.true_positives
        rates["precision"] = RateEstimate(
            numerator=true_positives,
            denominator=predicted_positives,
            value=true_positives / predicted_positives if predicted_positives else None,
            undefined_reason="No predicted positives." if predicted_positives == 0 else None,
        )

        actual_positives = true_positives + confusion_counts.false_negatives
        rates["tpr"] = RateEstimate(
            numerator=true_positives,
            denominator=actual_positives,
            value=true_positives / actual_positives if actual_positives else None,
            undefined_reason="No actual positives." if actual_positives == 0 else None,
        )

        false_positives = confusion_counts.false_positives
        actual_negatives = false_positives + confusion_counts.true_negatives
        rates["fpr"] = RateEstimate(
            numerator=false_positives,
            denominator=actual_negatives,
            value=false_positives / actual_negatives if actual_negatives else None,
            undefined_reason="No actual negatives." if actual_negatives == 0 else None,
        )

        false_negatives = confusion_counts.false_negatives
        rates["fnr"] = RateEstimate(
            numerator=false_negatives,
            denominator=actual_positives,
            value=false_negatives / actual_positives if actual_positives else None,
            undefined_reason="No actual positives." if actual_positives == 0 else None,
        )

    return PerformanceSummary(
        row_count = row_count,
        rates = rates,
        confusion_counts = confusion_counts
    )
