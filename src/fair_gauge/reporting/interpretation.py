"""Explain the recorded group gaps without changing the audit estimates."""

from dataclasses import dataclass

from ..results import AuditResult, DisparityEstimate, PerformanceSummary, RateEstimate
from .plots import group_label


_METRICS = {
    "demographic_parity_difference": (
        "Demographic parity", "Compares how often each group receives a positive prediction.", ("selection_rate",),
    ),
    "equal_opportunity_difference": (
        "Equal opportunity", "Compares how often each group’s observed positives are correctly identified.", ("tpr",),
    ),
    "equalized_odds_difference": (
        "Equalized odds", "Compares gaps in correct positive predictions and in false positives.", ("tpr", "fpr"),
    ),
    "predictive_parity_difference": (
        "Predictive parity", "Compares how often positive predictions match the recorded outcome.", ("precision",),
    ),
    "accuracy_difference": (
        "Accuracy by group", "Compares how often predictions match the recorded outcome in each group.", ("accuracy",),
    ),
}
_RATE_NAMES = {"selection_rate": "selection rate", "tpr": "true-positive rate", "fpr": "false-positive rate",
               "precision": "precision", "accuracy": "accuracy"}
_ELIGIBLE_CASES = {
    "selection_rate": ("audited row", "audited rows"), "tpr": ("observed positive", "observed positives"),
    "fpr": ("observed negative", "observed negatives"), "precision": ("predicted positive", "predicted positives"),
    "accuracy": ("audited row", "audited rows"),
}


@dataclass(frozen=True)
class FairnessFinding:
    title: str
    status: str
    text: str


def review_context(result: AuditResult) -> str:
    limit = result.metadata.get("review_limit_pp")
    if limit is None:
        return "Observed gaps describe the audited rows and decision rule. Interpret them in context."
    return (
        f"The review limit is {limit:g} percentage points. Review status uses each gap’s confidence "
        "interval and the audit’s minimum counts. Interpret group differences in context."
    )


def _support_note(
    result: AuditResult, rates: dict[str, list[tuple[PerformanceSummary, RateEstimate]]],
) -> str:
    minimum = result.metadata.get("min_metric_denominator", 1)
    low_counts = [(rate.denominator, key, group) for key, values in rates.items()
                  for group, rate in values if rate.denominator < minimum]
    if low_counts:
        count, key, group = min(low_counts, key=lambda item: item[0])
        population = _ELIGIBLE_CASES[key][0 if count == 1 else 1]
        return f"{group_label(group.group_values)} has {count:,} {population} for this rate. The audit minimum is {minimum:,}."
    minimum_size = result.metadata.get("min_group_size", 1)
    for values in rates.values():
        for group, _ in values:
            if group.row_count < minimum_size:
                return (
                    f"{group_label(group.group_values)} has {group.row_count:,} group rows. "
                    f"The audit minimum is {minimum_size:,}."
                )
    return ""


def _review_status(estimate: DisparityEstimate, limit_pp: float | None, support_note: str) -> str:
    if support_note:
        return "Insufficient data"
    if estimate.value is None:
        return "Unavailable"
    if limit_pp is None:
        return "Observed gap"
    interval = estimate.interval
    if interval is not None:
        limit = limit_pp / 100
        if interval.lower > limit:
            return "Disparity to review"
        if interval.upper <= limit:
            return "Within review limit"
    return "Inconclusive"


def _uncertainty(estimate: DisparityEstimate) -> str:
    interval = estimate.interval
    if interval is not None:
        return (f"The {interval.level:.0%} confidence interval is "
                f"{interval.lower * 100:.3g} to {interval.upper * 100:.3g} percentage points.")
    reason = (estimate.bootstrap_metadata or {}).get("interval_unavailable_reason")
    if reason == "A rate is at the boundary (0 or 1).":
        return "The bootstrap interval was unavailable because a group rate was 0% or 100%."
    return "A confidence interval for this gap was unavailable."


def fairness_findings(result: AuditResult) -> list[FairnessFinding]:
    """Describe the overall comparisons belonging to the selected group breakdown."""
    columns = result.metadata.get("disparity_breakdown", result.metadata.get("sensitive_columns"))
    groups = result.by_group
    if columns:
        selected = set(columns)
        groups = [group for group in groups if set(group.group_values or ()) == selected]

    findings = []
    for estimate in result.disparities:
        if estimate.comparison_group is not None or estimate.metric not in _METRICS:
            continue
        title, description, keys = _METRICS[estimate.metric]
        rates = {key: [(group, rate) for group in groups if (rate := group.rates.get(key)) is not None]
                 for key in keys}
        support_note = _support_note(result, rates)
        if (estimate.value is None or len(groups) < 2
                or any(len(values) != len(groups) or any(rate.value is None for _, rate in values)
                       for values in rates.values())):
            reason = estimate.undefined_reason or "Group rates are unavailable for this comparison."
            findings.append(FairnessFinding(
                title, "Insufficient data" if support_note else "Unavailable",
                " ".join(part for part in (description, reason, support_note) if part),
            ))
            continue

        ordered = {key: sorted(values, key=lambda item: item[1].value) for key, values in rates.items()}
        gaps = {key: values[-1][1].value - values[0][1].value for key, values in ordered.items()}
        key = max(keys, key=gaps.__getitem__)
        extremes = ordered[key][0], ordered[key][-1]
        figures = [
            f"{group_label(group.group_values)} at {rate.value:.1%} ({rate.numerator:,}/{rate.denominator:,})"
            for group, rate in extremes
        ]
        comparison = f"The {_RATE_NAMES[key]} ranged from {figures[0]} to {figures[1]}."
        gap = f"The observed gap was {estimate.value * 100:.3g} percentage points."
        if len(keys) == 2:
            gap = (f"The true-positive gap was {gaps['tpr'] * 100:.3g} percentage points and the "
                   f"false-positive gap was {gaps['fpr'] * 100:.3g}. The larger gap is the equalized odds result.")
        findings.append(FairnessFinding(
            title, _review_status(estimate, result.metadata.get("review_limit_pp"), support_note),
            " ".join(part for part in (description, comparison, gap, _uncertainty(estimate), support_note) if part),
        ))
    return findings
