from dataclasses import replace
from collections.abc import Callable, Iterator
import numpy as np
import pandas as pd

from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from fair_gauge.core.intersections import summarize_by_intersection
from fair_gauge.core.fairness import (
    demographic_parity_difference,
    pairwise_rate_difference,
    pairwise_rate_ratio,
    equal_opportunity_difference,
    predictive_parity_difference,
    accuracy_difference,
    equalized_odds_difference
)
from fair_gauge.results import (
    ConfidenceInterval,
    DisparityEstimate,
    PerformanceSummary,
    RateEstimate,
)


# A Wilson interval describes sampling uncertainty around one rate, such as precision.
def wilson_interval(
    rate: RateEstimate,
    confidence_level: float = 0.95,
) -> ConfidenceInterval | None:
    """Calculate a Wilson confidence interval from a rate's counts."""
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if rate.value is None or rate.denominator == 0:
        return None

    lower, upper = proportion_confint(
        count=rate.numerator,
        nobs=rate.denominator,
        alpha=1 - confidence_level,
        method="wilson",
    )

    return ConfidenceInterval(
        method="wilson",
        level=confidence_level,
        lower=float(lower),
        upper=float(upper),
    )


# Each rate gets a Wilson interval based on its own numerator and denominator.
def with_wilson_intervals(
    summary: PerformanceSummary,
    confidence_level: float = 0.95,
) -> PerformanceSummary:
    """Return a copy of the summary with Wilson intervals on defined rates."""
    rates_with_intervals = {
        name: replace(rate, interval=wilson_interval(rate, confidence_level))
        for name, rate in summary.rates.items()
    }
    return replace(summary, rates=rates_with_intervals)


# A Newcombe interval describes uncertainty in the difference between two
# independent proportions.
def newcombe_interval(
    comparison_rate: RateEstimate,
    reference_rate: RateEstimate,
    confidence_level: float = 0.95,
) -> ConfidenceInterval | None:
    """Calculate an interval for comparison minus reference in independent groups."""
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if any(
        rate.value is None or rate.denominator == 0
        for rate in (comparison_rate, reference_rate)
    ):
        return None

    lower, upper = confint_proportions_2indep(
        count1=comparison_rate.numerator,
        nobs1=comparison_rate.denominator,
        count2=reference_rate.numerator,
        nobs2=reference_rate.denominator,
        method="newcomb",
        compare="diff",
        alpha=1 - confidence_level,
    )

    return ConfidenceInterval(
        method="newcombe",
        level=confidence_level,
        lower=float(lower),
        upper=float(upper),
    )


def _is_distinct_group_pair(disparity: DisparityEstimate) -> bool:
    """Check that the labels identify distinct groups defined by the same columns."""
    comparison = disparity.comparison_group
    reference = disparity.reference_group
    return (
        comparison is not None
        and reference is not None
        and comparison.keys() == reference.keys()
        and comparison != reference
    )


# The signed difference and its interval both use comparison minus reference.
def pairwise_difference_with_newcombe(
    comparison_summary: PerformanceSummary,
    reference_summary: PerformanceSummary,
    rate_key: str,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    """Return a signed difference with a Newcombe interval for independent groups."""
    difference = pairwise_rate_difference(
        comparison_summary, reference_summary, rate_key
    )

    if not _is_distinct_group_pair(difference):
        raise ValueError("Newcombe intervals require distinct groups from the same partition.")

    if difference.value is None:
        return difference

    interval = newcombe_interval(
        comparison_summary.rates[rate_key],
        reference_summary.rates[rate_key],
        confidence_level,
    )
    return replace(difference, interval=interval)

# Resampling within each group keeps its size fixed across bootstrap draws.
def iter_stratified_bootstrap_samples(
    evaluation_df: pd.DataFrame,
    sensitive_columns: list[str],
    *,
    n_resamples: int,
    seed: int,
) -> Iterator[pd.DataFrame]:
    if n_resamples < 1:
        raise ValueError("Request at least one bootstrap sample.")
    if evaluation_df.empty:
        raise ValueError("Bootstrap requires at least one evaluation row.")

    group_positions = evaluation_df.groupby(
        sensitive_columns, sort=False, observed=True, dropna=False
    ).indices.values()
    rng = np.random.default_rng(seed)

    for _ in range(n_resamples):
        sampled_positions = np.concatenate([
            rng.choice(positions, size=len(positions), replace=True)
            for positions in group_positions
        ])
        yield evaluation_df.iloc[sampled_positions]

def _iter_bootstrap_disparities(
    evaluation_df: pd.DataFrame,
    sensitive_columns: list[str],
    statistic: Callable[[list[PerformanceSummary]], DisparityEstimate],
    *,
    n_resamples: int,
    seed: int,
) -> Iterator[DisparityEstimate]:
    samples = iter_stratified_bootstrap_samples(
        evaluation_df, sensitive_columns, n_resamples=n_resamples, seed=seed
    )
    for sample in samples:
        summaries = summarize_by_intersection(sample, sensitive_columns)
        yield statistic(summaries)


# Recalculate the same disparity on every bootstrap sample.
def bootstrap_disparity_values(
    evaluation_df: pd.DataFrame,
    sensitive_columns: list[str],
    statistic: Callable[[list[PerformanceSummary]], DisparityEstimate],
    *,
    n_resamples: int,
    seed: int,
) -> list[float]:
    draws = _iter_bootstrap_disparities(
        evaluation_df, sensitive_columns, statistic, n_resamples=n_resamples, seed=seed
    )
    return [draw.value for draw in draws if draw.value is not None and np.isfinite(draw.value)]

# A percentile interval takes its endpoints from the bootstrap distribution.
def bootstrap_percentile_interval(
    values: list[float],
    confidence_level: float = 0.95,
) -> ConfidenceInterval | None:
    """Build an interval from defined, finite stratified bootstrap values."""
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if len(values) < 2:
        return None

    tail = (1 - confidence_level) / 2
    lower, upper = np.quantile(values, [tail, 1 - tail], method="linear")
    if lower == upper:
        return None

    return ConfidenceInterval(
        method="stratified_bootstrap_percentile",
        level=confidence_level,
        lower=float(lower),
        upper=float(upper),
    )


def pairwise_ratio_with_bootstrap(
    comparison: PerformanceSummary,
    reference: PerformanceSummary,
    rate_key: str,
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    """Bootstrap a rate ratio within two fixed groups, preserving their sizes."""
    if n_resamples < 2:
        raise ValueError("Request at least two bootstrap samples for an interval.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")
    estimate = pairwise_rate_ratio(comparison, reference, rate_key)
    if not _is_distinct_group_pair(estimate):
        raise ValueError("Ratio intervals require distinct named groups from the same partition.")
    tail = (1 - confidence_level) / 2
    metadata = {
        "sampling_unit": "row",
        "resampling_method": "multinomial_rate_counts",
        "stratified_by": list(comparison.group_values),
        "seed": seed,
        "requested_resamples": n_resamples,
        "attempted_resamples": 0,
        "valid_resamples": 0,
        "excluded_resamples": 0,
        "quantiles": [tail, 1 - tail],
        "interval_unavailable_reason": None,
    }
    if estimate.value is None:
        metadata["interval_unavailable_reason"] = "The original disparity is undefined."
        return replace(estimate, bootstrap_metadata=metadata)

    rng = np.random.default_rng(seed)

    def sample_counts(group: PerformanceSummary) -> tuple[np.ndarray, np.ndarray]:
        rate = group.rates[rate_key]
        # These categories reproduce the numerator and denominator from a row
        # bootstrap without materializing rows or fixing the eligible denominator.
        counts = (rate.numerator, rate.denominator - rate.numerator, group.row_count - rate.denominator)
        hits, other, _ = rng.multinomial(group.row_count, np.array(counts) / group.row_count, size=n_resamples).T
        return hits, hits + other

    hits, total = sample_counts(comparison)
    ref_hits, ref_total = sample_counts(reference)
    valid = (total > 0) & (ref_hits > 0)
    n_valid = int(valid.sum())
    metadata.update(attempted_resamples=n_resamples, valid_resamples=n_valid, excluded_resamples=n_resamples - n_valid)
    if n_valid < n_resamples:
        metadata["interval_unavailable_reason"] = "Some bootstrap draws had undefined results."
        return replace(estimate, bootstrap_metadata=metadata)

    ratios = (hits / total) / (ref_hits / ref_total)
    interval = bootstrap_percentile_interval(ratios.tolist(), confidence_level)
    if interval is None:
        metadata["interval_unavailable_reason"] = "The bootstrap interval bounds coincide."
    return replace(estimate, interval=interval, bootstrap_metadata=metadata)


def pairwise_rate_comparisons(
    comparison: PerformanceSummary,
    reference: PerformanceSummary,
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float,
) -> list[DisparityEstimate]:
    """Report each shared rate's signed gap and directed ratio."""
    estimates = []
    for key in comparison.rates:
        estimates.append(pairwise_difference_with_newcombe(comparison, reference, key, confidence_level))
        estimates.append(pairwise_ratio_with_bootstrap(
            comparison, reference, key, n_resamples=n_resamples, seed=seed, confidence_level=confidence_level,
        ))
    return estimates


# Keep the original disparity and record how its bootstrap interval was calculated.
def disparity_with_bootstrap_interval(
    evaluation_df: pd.DataFrame,
    sensitive_columns: list[str],
    statistic: Callable[[list[PerformanceSummary]], DisparityEstimate],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> tuple[DisparityEstimate, dict[str, object]]:
    """Bootstrap a statistic that compares the same two groups in every draw."""
    if n_resamples < 2:
        raise ValueError("Request at least two bootstrap samples for an interval.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    disparity = statistic(summarize_by_intersection(evaluation_df, sensitive_columns))
    interval = None
    attempted_resamples = 0
    values: list[float] = []
    interval_unavailable_reason = None

    if disparity.value is None:
        interval_unavailable_reason = "The original disparity is undefined."
    elif not _is_distinct_group_pair(disparity):
        interval_unavailable_reason = (
            "Percentile bootstrap requires a fixed comparison and reference group."
        )
    else:
        draws = _iter_bootstrap_disparities(
            evaluation_df, sensitive_columns, statistic,
            n_resamples=n_resamples, seed=seed,
        )
        for draw in draws:
            attempted_resamples += 1
            if (
                draw.metric != disparity.metric
                or draw.comparison_group != disparity.comparison_group
                or draw.reference_group != disparity.reference_group
            ):
                interval_unavailable_reason = (
                    "The metric or the comparison/reference groups changed across bootstrap draws."
                )
            elif draw.value is not None and np.isfinite(draw.value):
                values.append(draw.value)

        if len(values) == attempted_resamples:
            interval = bootstrap_percentile_interval(values, confidence_level)
            if interval is None:
                interval_unavailable_reason = "The bootstrap interval bounds coincide."
        elif interval_unavailable_reason is None:
            interval_unavailable_reason = "Some bootstrap draws had undefined results."

    tail = (1 - confidence_level) / 2
    metadata = {
        "sampling_unit": "row",
        "stratified_by": list(sensitive_columns),
        "seed": seed,
        "requested_resamples": n_resamples,
        "attempted_resamples": attempted_resamples,
        "valid_resamples": len(values),
        "excluded_resamples": attempted_resamples - len(values),
        "quantiles": [tail, 1 - tail],
        "interval_unavailable_reason": interval_unavailable_reason,
    }
    return replace(disparity, interval=interval), metadata

# Find the smallest and largest gaps allowed by simultaneous group-rate bounds.
def rate_gap_bounds(
    group_bounds: list[tuple[float, float]],
) -> tuple[float, float] | None:
    if len(group_bounds) < 2:
        return None

    smallest_gap = max(
        0.0,
        max(lower for lower, _ in group_bounds)
        - min(upper for _, upper in group_bounds),
    )

    ordered_bounds = sorted(group_bounds)
    lowest_lower, its_upper = ordered_bounds[0]
    second_lowest_lower, _ = ordered_bounds[1]

    # The high and low rates must come from different groups.
    largest_other_upper = max(upper for _, upper in ordered_bounds[1:])
    largest_gap = max(
        largest_other_upper - lowest_lower,
        its_upper - second_lowest_lower,
    )

    return smallest_gap, largest_gap

def gap_with_adjusted_exact_interval(
    disparity: DisparityEstimate,
    group_summaries: list[PerformanceSummary],
    rate_keys: tuple[str, ...],
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    """Project a Bonferroni family of exact binomial intervals onto a group gap.

    The family includes every rate used by this gap, including both outcome
    strata in every group for equalized odds. The per-rate limits assume
    independent observations within each relevant stratum.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")
    if disparity.value is None:
        return disparity

    families = [[group.rates[key] for group in group_summaries] for key in rate_keys]
    if any(rate.value is None or rate.denominator == 0 for family in families for rate in family):
        return replace(disparity, value=None, interval=None,
                       undefined_reason="A required group rate is undefined.")

    return replace(disparity, interval=exact_gap_interval(families, confidence_level))


def _split_bounds(
    bounds: list[tuple[float, float]], families: list[list[RateEstimate]],
) -> list[list[tuple[float, float]]]:
    parts, start = [], 0
    for family in families:
        parts.append(bounds[start:start + len(family)])
        start += len(family)
    return parts


# A gap over several rates (equalized odds) is bounded by the largest bound of each rate's gap.
def _project_gap_bounds(families_bounds: list[list[tuple[float, float]]]) -> tuple[float, float] | None:
    components = [rate_gap_bounds(bounds) for bounds in families_bounds]
    if not components or any(component is None for component in components):
        return None
    return max(lower for lower, _ in components), max(upper for _, upper in components)


def exact_gap_interval(
    families: list[list[RateEstimate]], confidence_level: float = 0.95,
) -> ConfidenceInterval | None:
    """Project Bonferroni-adjusted Clopper-Pearson limits onto a gap.

    Each family holds one rate for every group it compares. Families may
    cover different groups, as when low-support rates are left out of one
    part of equalized odds. The adjustment spans every rate in every family.
    """
    rates = [rate for family in families for rate in family]
    if not rates:
        return None
    lower, upper = proportion_confint(
        count=np.array([rate.numerator for rate in rates]),
        nobs=np.array([rate.denominator for rate in rates]),
        alpha=(1 - confidence_level) / len(rates),
        method="beta",
    )
    bounds = [(float(low), float(high)) for low, high in zip(lower, upper, strict=True)]
    gap = _project_gap_bounds(_split_bounds(bounds, families))
    if gap is None:
        return None
    return ConfidenceInterval(
        method="bonferroni_clopper_pearson", level=confidence_level, lower=gap[0], upper=gap[1],
    )


def bootstrap_gap_interval(
    families: list[list[RateEstimate]],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float,
) -> tuple[ConfidenceInterval | None, dict[str, object]]:
    """Project one set of simultaneous bootstrap bounds onto a gap over one or more rate families."""
    metadata = _group_rate_bootstrap_metadata(n_resamples, seed, confidence_level)
    bounds, valid_resamples, reason = _bootstrap_group_rate_bounds_with_details(
        [rate for family in families for rate in family],
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    metadata["valid_resamples"] = valid_resamples
    if bounds is None:
        metadata["interval_unavailable_reason"] = reason
        return None, metadata

    gap = _project_gap_bounds(_split_bounds(bounds, families))
    if gap is None:
        metadata["interval_unavailable_reason"] = "At least two groups are required."
        return None, metadata
    interval = ConfidenceInterval(
        method="stratified_bootstrap_simultaneous_bounds",
        level=confidence_level,
        lower=gap[0],
        upper=gap[1],
    )
    return interval, metadata


# Use the largest rate change in each draw to set a shared margin across groups.
def bootstrap_group_rate_bounds(
    rates: list[RateEstimate],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> list[tuple[float, float]] | None:
    bounds, _, _ = _bootstrap_group_rate_bounds_with_details(
        rates,
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    return bounds


def _bootstrap_group_rate_bounds_with_details(
    rates: list[RateEstimate],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float,
) -> tuple[list[tuple[float, float]] | None, int, str | None]:
    """Return bounds, valid replicate count, and any reason bounds are unavailable.

    Binomial draws hold denominators fixed and assume independent rows in
    disjoint strata. The margin targets joint coverage within this call.
    Clustered rows and repeated comparisons across audits need separate methods.
    """
    if n_resamples < 2:
        raise ValueError("Request at least two bootstrap samples for an interval.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")
    if len(rates) < 2:
        return None, 0, "At least two rates are required."

    proportions: list[float] = []
    for rate in rates:
        if rate.value is None or rate.denominator == 0:
            return None, 0, "A rate is undefined."

        proportion = rate.numerator / rate.denominator
        if not 0 < proportion < 1:
            return None, 0, "A rate is at the boundary (0 or 1)."

        proportions.append(proportion)

    rng = np.random.default_rng(seed)
    largest_errors = np.zeros(n_resamples)
    for rate, proportion in zip(rates, proportions):
        drawn_counts = rng.binomial(rate.denominator, proportion, size=n_resamples)
        drawn_rates = drawn_counts / rate.denominator
        largest_errors = np.maximum(largest_errors, np.abs(drawn_rates - proportion))

    margin = float(np.quantile(largest_errors, confidence_level, method="linear"))
    if margin == 0:
        return None, n_resamples, "The bootstrap margin is zero."

    bounds = [
        (max(0.0, proportion - margin), min(1.0, proportion + margin))
        for proportion in proportions
    ]
    return bounds, n_resamples, None


def _group_rate_bootstrap_metadata(
    n_resamples: int, seed: int, confidence_level: float
) -> dict[str, object]:
    return {
        "sampling_unit": "row",
        "resampling_method": "binomial_counts",
        "seed": seed,
        "requested_resamples": n_resamples,
        "valid_resamples": 0,
        "quantiles": [confidence_level],
    }


# Build an overall gap interval from simultaneous bounds on one rate per group.
def _with_bootstrap_rate_gap_interval(
    disparity: DisparityEstimate,
    group_summaries: list[PerformanceSummary],
    rate_key: str,
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float,
) -> DisparityEstimate:
    if disparity.value is None:
        metadata = _group_rate_bootstrap_metadata(n_resamples, seed, confidence_level)
        metadata["interval_unavailable_reason"] = "The original disparity is undefined."
        return replace(disparity, bootstrap_metadata=metadata)

    interval, metadata = bootstrap_gap_interval(
        [[summary.rates[rate_key] for summary in group_summaries]],
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    return replace(disparity, interval=interval, bootstrap_metadata=metadata)

# Demographic parity difference compares group selection rates.
def demographic_parity_with_bootstrap_interval(
    group_summaries: list[PerformanceSummary],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    return _with_bootstrap_rate_gap_interval(
        demographic_parity_difference(group_summaries),
        group_summaries,
        "selection_rate",
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )


# Equal opportunity difference compares group true positive rates.
def equal_opportunity_with_bootstrap_interval(
    group_summaries: list[PerformanceSummary],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    return _with_bootstrap_rate_gap_interval(
        equal_opportunity_difference(group_summaries),
        group_summaries,
        "tpr",
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )

# Predictive parity difference compares precision across groups.
def predictive_parity_with_bootstrap_interval(
    group_summaries: list[PerformanceSummary],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    return _with_bootstrap_rate_gap_interval(
        predictive_parity_difference(group_summaries),
        group_summaries,
        "precision",
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )

# Accuracy difference compares the fraction of correct predictions across groups.
def accuracy_with_bootstrap_interval(
    group_summaries: list[PerformanceSummary],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    return _with_bootstrap_rate_gap_interval(
        accuracy_difference(group_summaries),
        group_summaries,
        "accuracy",
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )

def equalized_odds_gap_bounds(
    tpr_bounds: list[tuple[float, float]],
    fpr_bounds: list[tuple[float, float]],
) -> tuple[float, float] | None:
    """Bound the larger of the TPR and FPR gaps using simultaneous rate bounds."""
    if len(tpr_bounds) != len(fpr_bounds):
        raise ValueError("TPR and FPR bounds must cover the same groups.")

    tpr_gap = rate_gap_bounds(tpr_bounds)
    fpr_gap = rate_gap_bounds(fpr_bounds)
    if tpr_gap is None or fpr_gap is None:
        return None

    lower = max(tpr_gap[0], fpr_gap[0])
    upper = max(tpr_gap[1], fpr_gap[1])
    return lower, upper

def equalized_odds_with_bootstrap_interval(
    group_summaries: list[PerformanceSummary],
    *,
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> DisparityEstimate:
    disparity = equalized_odds_difference(group_summaries)
    if disparity.value is None:
        metadata = _group_rate_bootstrap_metadata(n_resamples, seed, confidence_level)
        metadata["interval_unavailable_reason"] = "The original disparity is undefined."
        return replace(disparity, bootstrap_metadata=metadata)

    interval, metadata = bootstrap_gap_interval(
        [[summary.rates[key] for summary in group_summaries] for key in ("tpr", "fpr")],
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    return replace(disparity, interval=interval, bootstrap_metadata=metadata)

