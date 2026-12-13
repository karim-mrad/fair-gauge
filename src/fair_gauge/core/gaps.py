"""Overall group gaps, with rates on too few cases left out of the headline.

A gap between the highest and lowest group rate is pulled upward by small
groups: a rate on one case can only be 0% or 100%. By default a rate whose
denominator is below the audit's minimum is left out of the headline gap.
The gap over every group is still recorded, with an exact interval, so the
small groups remain visible.
"""

from fair_gauge.config import AuditConfig
from fair_gauge.core.uncertainty import (
    _group_rate_bootstrap_metadata,
    bootstrap_gap_interval,
    exact_gap_interval,
)
from fair_gauge.results import (
    DisparityEstimate,
    ExcludedRate,
    GroupRateEvidence,
    PerformanceSummary,
    RateEstimate,
)

OVERALL_GAP_RATES: dict[str, tuple[str, ...]] = {
    "demographic_parity_difference": ("selection_rate",),
    "equal_opportunity_difference": ("tpr",),
    "equalized_odds_difference": ("tpr", "fpr"),
    "predictive_parity_difference": ("precision",),
    "accuracy_difference": ("accuracy",),
}
RATE_LABELS = {
    "selection_rate": "selection rate", "tpr": "true positive rate", "fpr": "false positive rate",
    "precision": "precision", "accuracy": "accuracy",
}
SUPPORT_UNITS = {
    "selection_rate": "audited rows", "tpr": "observed positives", "fpr": "observed negatives",
    "precision": "predicted positives", "accuracy": "audited rows",
}
EXACT_METHOD = "bonferroni_clopper_pearson"


def _gap(
    metric: str,
    groups: list[PerformanceSummary],
    *,
    method: str,
    minimum: int | None,
    n_resamples: int,
    seed: int,
    confidence_level: float,
) -> tuple[DisparityEstimate, list[ExcludedRate]]:
    """Compute one gap from the rates with at least `minimum` cases, or every rate when it is None."""
    families: list[list[RateEstimate]] = []
    excluded: list[ExcludedRate] = []
    reason = None
    for key in OVERALL_GAP_RATES[metric]:
        kept = []
        for group in groups:
            rate = group.rates.get(key)
            if minimum is not None and rate is not None and rate.denominator < minimum:
                excluded.append(ExcludedRate(group.group_values, key, rate.denominator))
            else:
                kept.append(rate)
        families.append(kept)
        if reason is not None:
            continue
        if len(kept) < 2:
            reason = (
                f"Fewer than two groups have at least {minimum:,} {SUPPORT_UNITS[key]} "
                f"for the {RATE_LABELS[key]}."
                if 2 <= len(groups) and len(kept) < len(groups) else "At least two groups are required."
            )
        elif any(rate is None or rate.value is None for rate in kept):
            reason = f"A group has an undefined {RATE_LABELS[key]}."

    value = None
    if reason is None:
        value = max(
            max(rate.value for rate in family) - min(rate.value for rate in family)
            for family in families
        )
    component_rates = None
    if metric == "equalized_odds_difference":
        component_rates = [
            GroupRateEvidence(group.group_values,
                              {key: group.rates[key] for key in ("tpr", "fpr") if key in group.rates})
            for group in groups
        ]
    estimate = DisparityEstimate(
        metric=metric, value=value, undefined_reason=reason, component_rates=component_rates,
    )

    if method == EXACT_METHOD:
        if value is not None:
            estimate.interval = exact_gap_interval(families, confidence_level)
        return estimate, excluded

    if value is None:
        metadata = _group_rate_bootstrap_metadata(n_resamples, seed, confidence_level)
        metadata["interval_unavailable_reason"] = "The original disparity is undefined."
    else:
        interval, metadata = bootstrap_gap_interval(
            families, n_resamples=n_resamples, seed=seed, confidence_level=confidence_level,
        )
        if interval is None:
            # A 0% or 100% rate gives the binomial draws no spread. Exact limits still apply.
            metadata["exact_fallback_reason"] = metadata.pop("interval_unavailable_reason")
            interval = exact_gap_interval(families, confidence_level)
        estimate.interval = interval
    estimate.bootstrap_metadata = metadata
    return estimate, excluded


def overall_gaps(
    groups: list[PerformanceSummary],
    config: AuditConfig,
    *,
    n_resamples: int,
    has_outcomes: bool,
) -> list[DisparityEstimate]:
    """Compute the overall gaps for one group breakdown."""
    metrics = list(OVERALL_GAP_RATES) if has_outcomes else ["demographic_parity_difference"]
    settings = {
        "n_resamples": n_resamples,
        "seed": config.random_state,
        "confidence_level": config.confidence_level,
    }
    gaps = []
    for metric in metrics:
        if not config.exclude_low_support or len(groups) < 2:
            gap, _ = _gap(metric, groups, method=config.gap_interval_method, minimum=None, **settings)
            gaps.append(gap)
            continue

        gap, excluded = _gap(
            metric, groups, method=config.gap_interval_method,
            minimum=config.min_metric_denominator, **settings,
        )
        gap.excluded_rates = excluded
        if excluded:
            # Tiny groups break the bootstrap, so the all-groups gap always uses exact limits.
            everyone, _ = _gap(metric, groups, method=EXACT_METHOD, minimum=None, **settings)
            everyone.component_rates = None
            gap.all_groups = everyone
        gaps.append(gap)
    return gaps
