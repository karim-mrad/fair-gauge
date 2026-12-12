"""Translate the desktop workflow into the existing audit engine's contracts."""
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import pandas as pd

from fair_gauge.audit import _audit_evaluation_rows, audit_validated, with_threshold_results
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.core.reliability import disparity_warnings
from fair_gauge.core.uncertainty import pairwise_rate_comparisons
from fair_gauge.explainability import CaseExplanation
from fair_gauge.fitted_explainability import DEFAULT_BACKGROUND_SIZE
from fair_gauge.io.loader import (
    CleanedCsv, DatasetProfile, HeaderRepair, load_csv, profile_dataset, read_csv_for_inspection,
)
from fair_gauge.io.missing import MissingDataPreview, missing_mask, preview_missing_data
from fair_gauge.io.validation import ValidationResult
from fair_gauge.model_explanation import ModelExplanation
from fair_gauge.model_runtime import ModelWorker
from fair_gauge.reporting.exporter import export_case, export_json, export_pdf
from fair_gauge.results import AuditResult, DisparityEstimate, PerformanceSummary, ThresholdResult
from fair_gauge.workflows import AuditRun, import_and_audit, train_and_audit

Breakdown = tuple[str, ...]


@dataclass
class Dataset:
    path: Path
    data: pd.DataFrame
    profile: DatasetProfile
    repair: CleanedCsv | None = None
    sha256: str | None = None


@dataclass
class Retention:
    preview: MissingDataPreview
    affected: int
    reasons: Counter
    missing_optional_scores: int


@dataclass
class CompletedAudit:
    audit: AuditRun
    config: AuditConfig
    breakdowns: dict[Breakdown, AuditResult]

    @property
    def baseline(self) -> AuditResult:
        return self.audit.result

    @property
    def rows(self) -> pd.DataFrame:
        return self.audit.rows

    @property
    def scores(self) -> pd.Series:
        return self.rows["y_score"].dropna() if "y_score" in self.rows else pd.Series(dtype=float)

    def explain(
        self, source_row: int, *, reference_group: Mapping[str, object] | None = None,
        reference_rows: Sequence[int] | None = None,
    ) -> CaseExplanation:
        return self.audit.explain(source_row, reference_group=reference_group, reference_rows=reference_rows)

    def compare_groups(self, comparison: PerformanceSummary, reference: PerformanceSummary) -> dict[str, DisparityEstimate]:
        return compare_groups(
            comparison, reference, self.config.confidence_level,
            n_resamples=self.baseline.metadata["bootstrap_n_resamples"], seed=self.config.random_state,
        )

    def save_case(self, path: Path, source_row: int, explanation: CaseExplanation) -> Path:
        row = self.rows.loc[source_row].to_dict()
        return export_case(
            path, explanation, source_row=source_row,
            groups={column: row[column] for column in self.config.sensitive_columns},
            observed_class=int(row["y_true"]) if "y_true" in row else None,
            audit_metadata=self.baseline.metadata,
        )


@dataclass(frozen=True)
class ModelArtifact:
    path: Path
    digest: str
    trusted_types: tuple[str, ...]
    sklearn_version: str | None = None


@dataclass(frozen=True)
class ModelSettings:
    feature_types: dict[str, str]
    cutoff: float | None
    algorithm: str = "Logistic Regression"
    held_out_fraction: float = 0.2
    artifact: ModelArtifact | None = None
    background_size: int = DEFAULT_BACKGROUND_SIZE
    background_seed_offset: int = 0
    background_from_audit: bool = False


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file, so an audit can name the exact CSV it used."""
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_and_profile(path: Path) -> Dataset:
    data = load_csv(path)
    return Dataset(path, data, profile_dataset(data), sha256=file_sha256(path))


def inspect_and_profile(path: Path) -> Dataset | HeaderRepair:
    data = read_csv_for_inspection(path)
    if isinstance(data, HeaderRepair):
        return data
    return Dataset(path, data, profile_dataset(data), sha256=file_sha256(path))


def save_repaired_dataset(path: Path, cleaned: CleanedCsv) -> Dataset:
    cleaned.save(path)
    return Dataset(path, cleaned.data, profile_dataset(cleaned.data), cleaned, sha256=file_sha256(path))


def suggest_labels(dataset: Dataset, column: str) -> tuple[str, str] | None:
    """Suggest a binary domain without imposing a dataset-specific mapping."""
    frame = dataset.data[[column]]
    labels = frame[column][~missing_mask(frame, MissingDataPolicy())[column]].unique()
    if len(labels) != 2:
        return None
    positive_values = {"1", "true", "yes", "approved", "positive"}
    return tuple(sorted(labels, key=lambda value: (value.casefold() not in positive_values, value)))


def preview_retention(dataset: Dataset, config: AuditConfig, *, require_prediction: bool = True) -> Retention:
    # Compute the hypothetical exclusion even while the selected policy is "stop".
    policy = replace(config.missing_data, missing_required="exclude")
    preview = preview_missing_data(
        dataset.data, replace(config, missing_data=policy), require_prediction=require_prediction,
    )
    excluded = preview.rows.loc[preview.rows["exclude"]]
    reasons = Counter(reason for reasons in excluded["reasons"] for reason in reasons)
    optional = 0
    if config.prediction_column and config.score_column:
        optional = sum(config.score_column in names for names in
                       preview.rows.loc[~preview.rows["exclude"], "missing_columns"])
    return Retention(preview, len(excluded), reasons, optional)


def breakdown_config(config: AuditConfig, columns: Breakdown) -> AuditConfig:
    return replace(
        config, sensitive_columns=list(columns),
        sensitive_bins={column: config.sensitive_bins[column] for column in columns
                        if column in config.sensitive_bins},
    )


def run_existing_engine(
    dataset: Dataset, config: AuditConfig, validated: ValidationResult
) -> CompletedAudit:
    run = AuditRun(audit_validated(validated, config), validated.evaluation_rows)
    return _complete_run(dataset, config, run)


def run_model_engine(
    dataset: Dataset, config: AuditConfig, settings: ModelSettings,
    *, on_worker_start: Callable[[ModelWorker], None] | None = None,
) -> CompletedAudit:
    background = {
        "background_size": settings.background_size,
        "background_seed": config.random_state + settings.background_seed_offset,
    }
    if settings.artifact is None:
        run = train_and_audit(
            dataset.data, config, algorithm=settings.algorithm, held_out_fraction=settings.held_out_fraction,
            feature_types=settings.feature_types, cutoff=settings.cutoff,
            background_from_audit=settings.background_from_audit, **background,
        )
    else:
        artifact = settings.artifact
        run = import_and_audit(
            dataset.data, config, path=artifact.path, expected_digest=artifact.digest,
            trusted_types=artifact.trusted_types, feature_types=settings.feature_types, cutoff=settings.cutoff,
            on_worker_start=on_worker_start, **background,
        )
    metadata = run.result.metadata
    rule = metadata["score_rule"] or {}
    config = replace(
        config, score_column=metadata["score_column"], score_scale=metadata["score_scale"],
        score_cutoff=rule.get("cutoff"), score_operator=rule.get("operator"),
    )
    try:
        return _complete_run(dataset, config, run)
    except BaseException:
        run.close()
        raise


def _complete_run(dataset: Dataset, config: AuditConfig, run: AuditRun) -> CompletedAudit:
    metadata = {**run.result.metadata, "dataset_filename": dataset.path.name}
    if dataset.sha256 is not None:
        metadata["dataset_sha256"] = dataset.sha256
    if dataset.repair is not None:
        metadata["header_repair"] = {
            "source_filename": dataset.repair.source.name,
            "changes": [asdict(change) for change in dataset.repair.changes],
        }
    baseline = replace(run.result, metadata=metadata)
    run = replace(run, result=baseline)
    full = tuple(config.sensitive_columns)
    breakdowns = {}
    for size in range(1, len(full) + 1):
        for columns in combinations(full, size):
            breakdowns[columns] = (
                baseline if columns == full else
                _audit_evaluation_rows(
                    run.rows, breakdown_config(config, columns),
                    n_resamples=baseline.metadata["bootstrap_n_resamples"], reference_group=None,
                )
            )
    return CompletedAudit(run, config, breakdowns)


def compare_groups(
    comparison: PerformanceSummary, reference: PerformanceSummary, confidence: float,
    *, n_resamples: int = 1000, seed: int = 42,
) -> dict[str, DisparityEstimate]:
    return {
        ("ratio" if estimate.metric == "disparate_impact_ratio" else estimate.metric.removesuffix("_difference")): estimate
        for estimate in pairwise_rate_comparisons(
            comparison, reference, n_resamples=n_resamples, seed=seed, confidence_level=confidence,
        )
    }


def cutoff_group_pair(
    result: ThresholdResult, comparison: PerformanceSummary, reference: PerformanceSummary,
) -> tuple[PerformanceSummary, PerformanceSummary] | None:
    scored_comparison = next((group for group in result.by_group if group.group_values == comparison.group_values), None)
    scored_reference = next((group for group in result.by_group if group.group_values == reference.group_values), None)
    if scored_comparison is not None and scored_reference is not None:
        return scored_comparison, scored_reference
    return None


def explore_cutoff(
    run: CompletedAudit, columns: Breakdown, cutoff: float, operator: str
) -> AuditResult:
    # Reuse the engine's score filtering and calculation against the validated snapshot.
    config = breakdown_config(run.config, columns)
    return with_threshold_results(
        run.baseline, run.rows, config, (cutoff,),
        threshold_operator=operator, n_resamples=run.baseline.metadata["bootstrap_n_resamples"],
        reference_group=None,
    )


def save_report(
    path: Path, run: CompletedAudit, columns: Breakdown, reference: PerformanceSummary,
    comparison: PerformanceSummary | None, exploratory: AuditResult | None,
    *, writer=export_json,
) -> None:
    baseline = run.baseline
    pair = list(run.compare_groups(comparison, reference).values()) if comparison is not None else []
    breakdown = run.breakdowns[columns]
    metadata = {
        **baseline.metadata,
        "reference_group": reference.group_values,
        "comparison_group": comparison.group_values if comparison is not None else None,
        "disparity_breakdown": list(columns),
        "disparities_by_breakdown": [
            {"columns": list(key), "estimates": [asdict(item) for item in summary.disparities]}
            for key, summary in run.breakdowns.items()
        ],
    }
    threshold_results = []
    if exploratory is not None:
        threshold_settings = metadata["threshold_exploration"] = {
            **exploratory.metadata["threshold_exploration"],
            "sensitive_columns": list(columns),
        }
        for alternative in exploratory.threshold_results:
            if comparison is None:
                threshold_results.append(alternative)
                continue
            scored_pair = cutoff_group_pair(alternative, comparison, reference)
            if scored_pair is None:
                threshold_results.append(replace(alternative, warnings=[
                    *alternative.warnings, "The selected group pair needs usable scores in both groups.",
                ]))
                continue
            estimates = list(run.compare_groups(*scored_pair).values())
            threshold_settings.update(reference_group=reference.group_values, comparison_group=comparison.group_values)
            threshold_results.append(replace(
                alternative, disparities=[*alternative.disparities, *estimates],
                warnings=[*alternative.warnings, *(warning for estimate in estimates for warning in disparity_warnings(estimate))],
            ))
    result = replace(
        baseline, metadata=metadata,
        by_group=[group for summary in run.breakdowns.values() for group in summary.by_group],
        disparities=[*breakdown.disparities, *pair],
        warnings=list(dict.fromkeys([
            *baseline.warnings,
            *(warning for summary in run.breakdowns.values() for warning in summary.warnings),
            *(warning for estimate in pair for warning in disparity_warnings(estimate)),
        ])),
        threshold_results=threshold_results,
    )
    if writer is export_pdf:
        try:
            summary = run.audit.explain_model()
        except ValueError:
            summary = ModelExplanation(
                "Verified global feature effects could not be combined for this audit.", result.overall.row_count,
            )
        writer(result, path, model_summary=summary)
    else:
        writer(result, path)
