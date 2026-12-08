import pandas as pd

from fair_gauge.core.intersections import summarize_by_intersection
from fair_gauge.results import DisparityEstimate, GroupRateEvidence, PerformanceSummary


def summarize_by_group(
    evaluation_df: pd.DataFrame,
    sensitive_column: str,
) -> list[PerformanceSummary]:
    return summarize_by_intersection(evaluation_df, [sensitive_column])


def _group_rate_gap(
    group_summaries: list[PerformanceSummary],
    metric: str,
    rate_key: str,
    rate_label: str,
) -> DisparityEstimate:
    if len(group_summaries) < 2:
        return DisparityEstimate(
            metric=metric,
            value=None,
            undefined_reason="At least two groups are required.",
        )

    values = []
    for summary in group_summaries:
        rate = summary.rates.get(rate_key)
        if rate is None or rate.value is None:
            return DisparityEstimate(
                metric=metric,
                value=None,
                undefined_reason=f"A group has an undefined {rate_label}.",
            )
        values.append(rate.value)

    return DisparityEstimate(metric=metric, value=max(values) - min(values))


# Demographic parity difference is the gap in the fraction predicted positive.
def demographic_parity_difference(group_summaries: list[PerformanceSummary]) -> DisparityEstimate:
    return _group_rate_gap(
        group_summaries,
        metric="demographic_parity_difference",
        rate_key="selection_rate",
        rate_label="selection rate",
    )


# Equal opportunity difference is the gap in the fraction of actual positives caught.
def equal_opportunity_difference(group_summaries: list[PerformanceSummary]) -> DisparityEstimate:
    return _group_rate_gap(
        group_summaries,
        metric="equal_opportunity_difference",
        rate_key="tpr",
        rate_label="true positive rate",
    )

# Equalized odds difference is the larger of the group TPR and FPR gaps.
def equalized_odds_difference(group_summaries: list[PerformanceSummary]) -> DisparityEstimate:
    metric = "equalized_odds_difference"

    tpr_gap = equal_opportunity_difference(group_summaries)
    fpr_gap = _group_rate_gap(
        group_summaries,
        metric=metric,
        rate_key="fpr",
        rate_label="false positive rate",
    )
    component_rates = [
        GroupRateEvidence(group.group_values, {key: group.rates[key] for key in ("tpr", "fpr") if key in group.rates})
        for group in group_summaries
    ]
    value = max(tpr_gap.value, fpr_gap.value) if tpr_gap.value is not None and fpr_gap.value is not None else None
    return DisparityEstimate(
        metric=metric,
        value=value,
        undefined_reason=tpr_gap.undefined_reason or fpr_gap.undefined_reason,
        component_rates=component_rates,
    )

# Disparate impact ratio divides the comparison group's selection rate
# by the reference group's selection rate.
def disparate_impact_ratio(
    comparison_summary: PerformanceSummary,
    reference_summary: PerformanceSummary,
) -> DisparityEstimate:
    return pairwise_rate_ratio(comparison_summary, reference_summary, "selection_rate")


def pairwise_rate_ratio(
    comparison_summary: PerformanceSummary,
    reference_summary: PerformanceSummary,
    rate_key: str,
) -> DisparityEstimate:
    """Divide the comparison rate by the same rate in the reference group."""
    comparison_rate = comparison_summary.rates.get(rate_key)
    reference_rate = reference_summary.rates.get(rate_key)
    rate_label = rate_key.upper() if rate_key in {"tpr", "fpr", "fnr"} else rate_key.replace("_", " ")

    value = None
    undefined_reason = None

    if (comparison_rate is None or comparison_rate.value is None
            or reference_rate is None or reference_rate.value is None):
        undefined_reason = f"A group has an undefined {rate_label}."
    elif reference_rate.value == 0:
        undefined_reason = f"The reference group has a zero {rate_label}."
    else:
        value = comparison_rate.value / reference_rate.value

    return DisparityEstimate(
        metric="disparate_impact_ratio" if rate_key == "selection_rate" else f"{rate_key}_ratio",
        value=value,
        comparison_group=comparison_summary.group_values,
        reference_group=reference_summary.group_values,
        undefined_reason=undefined_reason,
    )

# Predictive parity difference is the highest group precision minus the lowest.
def predictive_parity_difference(group_summaries: list[PerformanceSummary]) -> DisparityEstimate:
    return _group_rate_gap(
        group_summaries,
        metric="predictive_parity_difference",
        rate_key="precision",
        rate_label="precision",
    )

# Accuracy difference is the highest group accuracy minus the lowest.
def accuracy_difference(group_summaries: list[PerformanceSummary]) -> DisparityEstimate:
    return _group_rate_gap(
        group_summaries,
        metric="accuracy_difference",
        rate_key="accuracy",
        rate_label="accuracy",
    )

# A signed rate difference subtracts the reference rate from the comparison rate.
def pairwise_rate_difference(
    comparison_summary: PerformanceSummary,
    reference_summary: PerformanceSummary,
    rate_key: str,
) -> DisparityEstimate:
    comparison_rate = comparison_summary.rates.get(rate_key)
    reference_rate = reference_summary.rates.get(rate_key)
    rate_label = rate_key.replace("_", " ")

    value = None
    undefined_reason = None

    if comparison_rate is None or comparison_rate.value is None:
        undefined_reason = f"The comparison group's {rate_label} is undefined."
    elif reference_rate is None or reference_rate.value is None:
        undefined_reason = f"The reference group's {rate_label} is undefined."
    else:
        value = comparison_rate.value - reference_rate.value

    return DisparityEstimate(
        metric=f"{rate_key}_difference",
        value=value,
        comparison_group=comparison_summary.group_values,
        reference_group=reference_summary.group_values,
        undefined_reason=undefined_reason,
    )
