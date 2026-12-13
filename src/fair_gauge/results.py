"""Result types for a binary classification fairness audit.

Each evaluation row represents one case. It contains a binary prediction
(y_pred) and values for 1–3 user-selected sensitive attributes. A full audit
also requires the observed outcome (y_true). When outcomes are unavailable,
selection rates, demographic parity difference, and disparate impact ratio
can still be calculated.

Binary labels use 1 for the user-selected positive class and 0 for the
other class. If available, y_score stores a score or probability on its
original scale. When the input supplies scores only, y_pred is derived
using a user-selected cutoff and comparison operator.

AuditResult.metadata records the original column names, class labels, and
source of the predictions. For predictions derived from scores, it also
records the rule used for the main audit, including the score column,
comparison operator, and cutoff. Results for alternative cutoffs are
stored separately in AuditResult.threshold_results.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

from .explainability import CaseEvidenceProvider, CaseExplanation, _LocalBackground, explain_case

@dataclass
class ConfidenceInterval:

    method: str #Statistical method used to calculate the bounds, such as Wilson.
    level: float #Confidence level as a fraction. For example, 0.95 means 95%.
    
    # Lower and upper endpoints on the same scale as the estimate.
    lower: float
    upper: float

@dataclass
class RateEstimate:
    numerator: int
    denominator: int
    value: float | None
    undefined_reason: str | None = None
    interval: ConfidenceInterval | None = None # Confidence interval when one is available.

@dataclass
class ConfusionCounts:
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    
@dataclass
class PerformanceSummary:
    row_count: int
    rates: dict[str, RateEstimate] # Rates keyed by metric name, such as "selection_rate" or "precision".
    confusion_counts: ConfusionCounts | None = None 
    # Original sensitive column names and their values, such as {"district": "North"}.
    # None identifies the overall summary. Multiple entries identify an intersection.
    group_values: dict[str, str | int | float | bool] | None = None


@dataclass
class GroupRateEvidence:
    group_values: dict[str, str | int | float | bool] | None
    rates: dict[str, RateEstimate]


@dataclass
class ExcludedRate:
    """A group rate left out of an overall gap because too few cases support it."""

    group_values: dict[str, str | int | float | bool] | None
    rate: str
    denominator: int


@dataclass
class DisparityEstimate:
    """A fairness metric that compares rates across groups."""

    # Metric identifier, such as "demographic_parity_difference".
    metric: str
    # Calculated difference or ratio, or None if the comparison is undefined.
    value: float | None
    # Group being compared in a pairwise metric. None for an overall comparison.
    comparison_group: dict[str, str | int | float | bool] | None = None
    # Baseline group for the pairwise comparison. None for an overall comparison.
    reference_group: dict[str, str | int | float | bool] | None = None
    # Explanation for an undefined comparison, such as a zero reference rate for a ratio.
    undefined_reason: str | None = None
    # Confidence interval when one is available.
    interval: ConfidenceInterval | None = None
    bootstrap_metadata: dict[str, object] | None = None
    component_rates: list[GroupRateEvidence] | None = None
    # Rates left out of this overall gap for low support. None when the audit keeps every rate.
    excluded_rates: list[ExcludedRate] | None = None
    # The same gap over every group, recorded when excluded_rates is not empty.
    all_groups: "DisparityEstimate | None" = None

    @property
    def is_ratio(self) -> bool:
        return self.metric.endswith("_ratio")


@dataclass
class ThresholdResult:
    """Audit results produced from predictions at one alternative score cutoff."""

    # Cutoff on the original score scale.
    threshold: float
    # Performance at this cutoff across all evaluation rows.
    overall: PerformanceSummary
    # Performance at this cutoff for each group or intersection.
    by_group: list[PerformanceSummary] = field(default_factory=list)
    # Group comparisons calculated at this cutoff.
    disparities: list[DisparityEstimate] = field(default_factory=list)
    # Messages about issues such as limited support at this cutoff.
    warnings: list[str] = field(default_factory=list)


@dataclass
class AuditResult:
    """The main audit result and any alternative cutoff results."""

    # Main-run performance across all evaluation rows.
    overall: PerformanceSummary
    # Run details such as column and label mappings, prediction source, and settings.
    metadata: dict[str, object]
    # Main-run performance for each group or intersection.
    by_group: list[PerformanceSummary] = field(default_factory=list)
    # Main-run group comparisons.
    disparities: list[DisparityEstimate] = field(default_factory=list)
    # Main-run messages about issues such as small groups or undefined metrics.
    warnings: list[str] = field(default_factory=list)
    # Results from applying alternative cutoffs to the same evaluation scores.
    threshold_results: list[ThresholdResult] = field(default_factory=list)

    def explain_case(
        self, row: Mapping[str, object], *, model: CaseEvidenceProvider | None = None,
        background: _LocalBackground | None = None,
    ) -> CaseExplanation:
        """Explain a normalized evaluation row using the metadata for this audit."""
        return explain_case(row, self.metadata, model=model, background=background)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=2)
