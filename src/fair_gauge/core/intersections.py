import numpy as np
import pandas as pd

from fair_gauge.core.performance import summarize_performance
from fair_gauge.results import PerformanceSummary


def summarize_by_intersection(
    evaluation_df: pd.DataFrame,
    sensitive_columns: list[str],
) -> list[PerformanceSummary]:
    if not 1 <= len(sensitive_columns) <= 3:
        raise ValueError("Select one to three sensitive columns.")
    if len(set(sensitive_columns)) != len(sensitive_columns):
        raise ValueError("Sensitive columns must be distinct.")

    for column in sensitive_columns:
        if evaluation_df[column].isna().any():
            raise ValueError(f"Missing values in sensitive column {column!r}.")
        if evaluation_df[column].isin([np.inf, -np.inf]).any():
            raise ValueError(f"Infinite values in sensitive column {column!r}.")

    summaries = []
    for group_key, group_df in evaluation_df.groupby(
        sensitive_columns, sort=False, observed=True
    ):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        summary = summarize_performance(group_df)
        summary.group_values = {
            column: value.item() if isinstance(value, np.generic) else value
            for column, value in zip(sensitive_columns, group_key, strict=True)
        }
        summaries.append(summary)

    return summaries
