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


def _percentage_points(value: float) -> str:
    return f"{value * 100:.3g} percentage points"


def excluded_rates_text(disparity: DisparityEstimate) -> str:
    """Name the rates left out of an overall gap, such as "{'sex': 'F'} fpr (1 case)"."""
    return "; ".join(
        f"{item.group_values!r} {item.rate} ({item.denominator:,} case{'' if item.denominator == 1 else 's'})"
        for item in disparity.excluded_rates or ()
    )


def _exclusion_warning(label: str, disparity: DisparityEstimate) -> list[str]:
    if not disparity.excluded_rates:
        return []
    everyone = disparity.all_groups
    if everyone is None or everyone.value is None:
        including = "Including every group, the gap is undefined."
    else:
        including = f"Including every group, the gap is {_percentage_points(everyone.value)}"
        if everyone.interval is not None:
            including += (f" ({everyone.interval.level:.0%} exact interval "
                          f"{everyone.interval.lower * 100:.3g} to {everyone.interval.upper * 100:.3g})")
        including += "."
    return [f"HEADLINE_EXCLUDES_LOW_SUPPORT: {label} leaves out "
            f"{excluded_rates_text(disparity)}. {including}"]


def disparity_warnings(disparity: DisparityEstimate) -> list[str]:
    """Explain undefined disparities, intervals and rates left out of an overall gap."""
    label = disparity.metric
    if disparity.comparison_group is not None and disparity.reference_group is not None:
        label = f"{label} ({disparity.comparison_group!r} vs {disparity.reference_group!r})"

    exclusions = _exclusion_warning(label, disparity)
    if disparity.value is None:
        reason = disparity.undefined_reason or "The disparity could not be calculated."
        return [f"UNDEFINED_METRIC: {label}. {reason}", *exclusions]

    metadata = disparity.bootstrap_metadata or {}
    if disparity.interval is not None:
        warnings = []
        fallback = metadata.get("exact_fallback_reason")
        if fallback:
            warnings.append(f"EXACT_INTERVAL_FALLBACK: {label}. The bootstrap could not run "
                            f"({fallback.rstrip('.')}), so adjusted exact binomial limits were used.")
        interval = disparity.interval
        width = interval.upper - interval.lower
        if disparity.reference_group is None and width >= 0.8:
            warnings.append(f"WIDE_INTERVAL: {label} spans {width * 100:.1f} percentage points. "
                            "This interval gives limited precision about the gap.")
        return [*warnings, *exclusions]

    reason = metadata.get("interval_unavailable_reason")
    if not isinstance(reason, str) or not reason:
        return exclusions

    return [f"BOOTSTRAP_UNAVAILABLE: {label}. {reason}", *exclusions]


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