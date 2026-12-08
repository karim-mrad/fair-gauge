from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from platform import platform, python_version
import pandas as pd
from collections.abc import Sequence
from numbers import Integral

from fair_gauge.core.thresholds import predictions_at_cutoff

from fair_gauge.config import AuditConfig
from fair_gauge.core.intersections import summarize_by_intersection
from fair_gauge.core.performance import summarize_performance
from fair_gauge.core.reliability import collect_reliability_warnings
from fair_gauge.core.uncertainty import (
    accuracy_with_bootstrap_interval,
    gap_with_adjusted_exact_interval,
    demographic_parity_with_bootstrap_interval,
    equal_opportunity_with_bootstrap_interval,
    equalized_odds_with_bootstrap_interval,
    predictive_parity_with_bootstrap_interval,
    with_wilson_intervals,
    pairwise_rate_comparisons,
)
from fair_gauge.core.fairness import (
    accuracy_difference,
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    predictive_parity_difference,
)
from fair_gauge.io.validation import ValidationResult, validate_dataset
from fair_gauge.results import AuditResult, ThresholdResult


_OVERALL_GAPS = (
    (demographic_parity_difference, demographic_parity_with_bootstrap_interval, ("selection_rate",)),
    (equal_opportunity_difference, equal_opportunity_with_bootstrap_interval, ("tpr",)),
    (equalized_odds_difference, equalized_odds_with_bootstrap_interval, ("tpr", "fpr")),
    (predictive_parity_difference, predictive_parity_with_bootstrap_interval, ("precision",)),
    (accuracy_difference, accuracy_with_bootstrap_interval, ("accuracy",)),
)


ENVIRONMENT_PACKAGES = (
    "fair-gauge", "numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "fairlearn", "skops",
    "matplotlib", "reportlab",
)


def environment_versions() -> dict[str, str]:
    """Record Python, the operating system and the versions of the packages an audit depends on."""
    versions = {"python": python_version(), "operating_system": platform()}
    for package in ENVIRONMENT_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def audit(
    data: pd.DataFrame,
    config: AuditConfig,
    *,
    n_resamples: int = 1000,
    reference_group: dict[str, str | int | float | bool] | None = None,
    thresholds: Sequence[float] = (),
    threshold_operator: str | None = None,
) -> AuditResult:
    """Audit supplied or score-derived binary predictions."""
    return audit_validated(
        validate_dataset(data, config),
        config,
        n_resamples=n_resamples,
        reference_group=reference_group,
        thresholds=thresholds,
        threshold_operator=threshold_operator,
    )


def audit_validated(
    validated: ValidationResult,
    config: AuditConfig,
    *,
    n_resamples: int = 1000,
    reference_group: dict[str, str | int | float | bool] | None = None,
    thresholds: Sequence[float] = (),
    threshold_operator: str | None = None,
) -> AuditResult:
    """Audit normalized rows while keeping their prediction provenance."""
    if not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least 2.")

    result = _audit_evaluation_rows(
        validated.evaluation_rows,
        config,
        n_resamples=n_resamples,
        reference_group=reference_group,
    )
    result = replace(
        result,
        metadata={
            **validated.metadata,
            **result.metadata,
            "versions": environment_versions(),
        },
        warnings=[*validated.warnings, *result.warnings],
    )
    return with_threshold_results(
        result,
        validated.evaluation_rows,
        config,
        thresholds,
        threshold_operator=threshold_operator,
        n_resamples=n_resamples,
        reference_group=reference_group,
    )


def _audit_evaluation_rows(
    rows: pd.DataFrame,
    config: AuditConfig,
    *,
    n_resamples: int,
    reference_group: dict[str, str | int | float | bool] | None,
) -> AuditResult:
    """Calculate audit results from already-normalized evaluation rows."""
    level = config.confidence_level

    # Wilson intervals use each rate's own numerator and denominator.
    overall = with_wilson_intervals(summarize_performance(rows), level)
    by_group = [
        with_wilson_intervals(summary, level)
        for summary in summarize_by_intersection(rows, config.sensitive_columns)
    ]

    bootstrap_settings = {
        "n_resamples": n_resamples,
        "seed": config.random_state,
        "confidence_level": level,
    }
    gaps = _OVERALL_GAPS if "y_true" in rows.columns else _OVERALL_GAPS[:1]
    if config.gap_interval_method == "bootstrap":
        disparities = [bootstrap(by_group, **bootstrap_settings) for _, bootstrap, _ in gaps]
    else:
        disparities = [
            gap_with_adjusted_exact_interval(measure(by_group), by_group, rates, level)
            for measure, _, rates in gaps
        ]
    reference = None
    if reference_group is not None:
        reference = next(
            (summary for summary in by_group if summary.group_values == reference_group),
            None,
        )
        if reference is None:
            raise ValueError(
                f"Reference group {reference_group!r} has no matching group "
                "in the validated data."
            )

        for comparison in by_group:
            if comparison is reference:
                continue

            disparities.extend(pairwise_rate_comparisons(comparison, reference, **bootstrap_settings))
    reliability_warnings = collect_reliability_warnings(
        overall, by_group, disparities, config
    )
    return AuditResult(
        overall=overall,
        metadata={
            "confidence_level": level,
            "gap_interval_method": config.gap_interval_method,
            "bootstrap_n_resamples": n_resamples,
            "random_state": config.random_state,
            "min_group_size": config.min_group_size,
            "min_metric_denominator": config.min_metric_denominator,
            "reference_group": reference.group_values if reference is not None else None,
            **({"review_limit_pp": config.review_limit_pp} if config.review_limit_pp is not None else {}),
        },
        by_group=by_group,
        disparities=disparities,
        warnings=reliability_warnings
    )

def with_threshold_results(
    baseline: AuditResult,
    rows: pd.DataFrame,
    config: AuditConfig,
    thresholds: Sequence[float],
    *,
    threshold_operator: str | None,
    n_resamples: int,
    reference_group: dict[str, str | int | float | bool] | None,
) -> AuditResult:
    """Evaluate alternative cutoffs using the baseline's scored rows."""
    if len(thresholds) == 0:
        return baseline
    if "y_score" not in rows:
        return replace(
            baseline,
            warnings=[*baseline.warnings, "Threshold exploration requires scores."],
        )

    has_score = rows["y_score"].notna()
    scored_rows = rows.loc[has_score]
    if scored_rows.empty:
        return replace(
            baseline,
            warnings=[
                *baseline.warnings,
                "Threshold exploration requires at least one usable score.",
            ],
        )

    operator = config.score_operator if threshold_operator is None else threshold_operator
    if operator is None:
        raise ValueError(
            "Specify threshold_operator to choose the positive side of the cutoff."
        )

    warnings = ["Threshold comparisons are exploratory."]
    excluded_ids = rows.index[~has_score].tolist()
    if excluded_ids:
        warnings.append(
            f"Threshold results exclude {len(excluded_ids)} retained rows without scores. "
            "Baseline results use all retained rows."
        )

    if reference_group is not None and excluded_ids:
        reference_rows = pd.Series(True, index=scored_rows.index)
        for column, value in reference_group.items():
            reference_rows &= scored_rows[column].eq(value)
        if not reference_rows.any():
            warnings.append(
                "The selected reference group has no usable scores for threshold comparisons."
            )
            reference_group = None

    threshold_results = []
    for cutoff in thresholds:
        # Reuse the configuration's cutoff and score-scale validation.
        cutoff_config = replace(config, score_cutoff=cutoff, score_operator=operator)
        threshold = int(cutoff) if isinstance(cutoff, Integral) else float(cutoff)

        updated_rows = scored_rows.assign(
            y_pred=predictions_at_cutoff(scored_rows["y_score"], threshold, operator)
        )
        alternative = _audit_evaluation_rows(
            updated_rows,
            cutoff_config,
            n_resamples=n_resamples,
            reference_group=reference_group,
        )
        threshold_results.append(
            ThresholdResult(
                threshold=threshold,
                overall=alternative.overall,
                by_group=alternative.by_group,
                disparities=alternative.disparities,
                warnings=[*warnings, *alternative.warnings],
            )
        )

    return replace(
        baseline,
        threshold_results=threshold_results,
        metadata={
            **baseline.metadata,
            "threshold_exploration": {
                "score_column": config.score_column,
                "score_scale": config.score_scale,
                "operator": operator,
                "exploratory": True,
                "included_rows": len(scored_rows),
                "excluded_source_row_ids": excluded_ids,
                "reference_group": (
                    baseline.metadata["reference_group"]
                    if reference_group is not None
                    else None
                ),
            },
        },
    )
