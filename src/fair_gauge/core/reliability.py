from fair_gauge.config import AuditConfig
from fair_gauge.results import PerformanceSummary,DisparityEstimate


def _rate_warnings(summary: PerformanceSummary, config: AuditConfig) -> list[str]:
    label = "overall" if summary.group_values is None else repr(summary.group_values)
    warnings: list[str] = []

    for metric_name, rate in summary.rates.items():
        if rate.value is None:
            reason = rate.undefined_reason or "The rate could not be calculated."
            warnings.append(
                f"UNDEFINED_METRIC: {label} {metric_name} "
                f"is undefined (denominator: {rate.denominator}). {reason}"
            )
        elif 0 < rate.denominator < config.min_metric_denominator:
            warnings.append(
                f"LOW_DENOMINATOR: {label} {metric_name} uses "
                f"{rate.denominator} rows. The configured minimum is "
                f"{config.min_metric_denominator}."
            )

    return warnings


def subgroup_warnings(
    summary: PerformanceSummary,
    config: AuditConfig,
) -> list[str]:
    """Report limited support for a subgroup and its rates."""
    warnings = _rate_warnings(summary, config)

    if summary.row_count < config.min_group_size:
        warnings.append(
            f"SMALL_GROUP: {summary.group_values!r} has "
            f"{summary.row_count} rows. The configured minimum is "
            f"{config.min_group_size}."
        )

    return warnings


def disparity_warnings(disparity: DisparityEstimate) -> list[str]:
    """Explain undefined disparities and unavailable bootstrap intervals."""
    label = disparity.metric
    if disparity.comparison_group is not None and disparity.reference_group is not None:
        label = f"{label} ({disparity.comparison_group!r} vs {disparity.reference_group!r})"

    if disparity.value is None:
        reason = disparity.undefined_reason or "The disparity could not be calculated."
        return [f"UNDEFINED_METRIC: {label}. {reason}"]

    if disparity.interval is not None:
        interval = disparity.interval
        width = interval.upper - interval.lower
        if disparity.reference_group is None and width >= 0.8:
            return [f"WIDE_INTERVAL: {label} spans {width * 100:.1f} percentage points. "
                    "This interval gives limited precision about the gap."]
        return []
    if disparity.bootstrap_metadata is None:
        return []

    reason = disparity.bootstrap_metadata.get("interval_unavailable_reason")
    if not isinstance(reason, str) or not reason:
        return []

    return [f"BOOTSTRAP_UNAVAILABLE: {label}. {reason}"]


def intersection_warnings(
    group_summaries: list[PerformanceSummary],
    config: AuditConfig,
) -> list[str]:
    """Summarize small groups within one intersectional breakdown."""
    if not group_summaries:
        return []

    group_values = group_summaries[0].group_values
    if group_values is None or len(group_values) < 2:
        return []

    small_groups = sum(
        summary.row_count < config.min_group_size
        for summary in group_summaries
    )
    if small_groups == 0:
        return []

    attributes = ", ".join(group_values)
    return [
        f"INTERSECTION_FRAGMENTATION: {small_groups} of "
        f"{len(group_summaries)} observed groups for {attributes} have fewer "
        f"than {config.min_group_size} rows."
    ]
    
def collect_reliability_warnings(
    overall: PerformanceSummary,
    group_summaries: list[PerformanceSummary],
    disparities: list[DisparityEstimate],
    config: AuditConfig,
) -> list[str]:
    """Collect reliability warnings for one audit and its group breakdown."""
    warnings = _rate_warnings(overall, config)

    for summary in group_summaries:
        warnings.extend(subgroup_warnings(summary, config))

    warnings.extend(intersection_warnings(group_summaries, config))

    for disparity in disparities:
        warnings.extend(disparity_warnings(disparity))

    return warnings