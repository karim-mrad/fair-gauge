"""Run CSV and fitted-model audits with the rows needed for case explanations."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .audit import audit_validated, with_threshold_results
from .config import AuditConfig, MissingDataPolicy
from .core.attribution import AttributionLimits
from .explainability import CaseExplanation, _LocalBackground
from .fitted_explainability import DEFAULT_BACKGROUND_SIZE, FittedModelExplainer
from .io.loader import profile_dataset
from .io.model_loader import inspect_model_details, load_trusted_model
from .io.validation import ValidationResult, _label_key, _native, _numbers, validate_dataset
from .model_explanation import (
    DEFAULT_GROUP_EXPLANATION_CASES, DEFAULT_MODEL_EXPLANATION_CASES, GroupExplanation, ModelExplanation,
    compare_group_attributions, summarize_model,
)
from .model_runtime import ModelWorker, runtime_for
from .results import AuditResult


CLASSIFIERS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
}


@dataclass(frozen=True)
class AuditRun:
    """An audit and the exact evaluation rows and model used to produce it."""

    result: AuditResult
    rows: pd.DataFrame
    model: FittedModelExplainer | ModelWorker | None = None

    def close(self) -> None:
        if isinstance(self.model, ModelWorker):
            self.model.close()

    def explain(
        self, source_row: int, *, reference_group: Mapping[str, object] | None = None,
        reference_rows: Sequence[int] | None = None,
    ) -> CaseExplanation:
        """Explain a case using the run background, a sampled audited group or exact audited rows."""
        if source_row not in self.rows.index:
            raise ValueError(f"Source row {source_row} is outside this audit's evaluation rows.")
        background = self._local_background(reference_group, reference_rows)
        row = self.rows.loc[source_row].to_dict()
        if self.model is not None:
            row["case_id"] = source_row
        return self.result.explain_case(row, model=self.model, background=background)

    def _local_background(
        self, group: Mapping[str, object] | None, row_ids: Sequence[int] | None,
    ) -> _LocalBackground | None:
        if group is not None and row_ids is not None:
            raise ValueError("Choose either a reference group or specific reference cases.")
        if group is not None:
            if (not group or not group.keys() <= set(self.result.metadata["sensitive_columns"])
                    or not all(pd.api.types.is_scalar(value) for value in group.values())):
                raise ValueError("Choose a reference group defined by the audited attributes.")
            rows = self.rows
            for column, value in group.items():
                rows = rows.loc[rows[column].eq(value)]
            if rows.empty:
                raise ValueError("The reference group has no evaluated rows in this audit.")
            group_values = {name: _native(value) for name, value in group.items()}
            return _LocalBackground(tuple(map(int, rows.index)), group_values)
        if row_ids is not None:
            ids = tuple(row_ids)
            if not ids or any(not isinstance(row, Integral) or isinstance(row, bool) for row in ids):
                raise ValueError("Enter one or more whole reference row numbers.")
            if len(set(ids)) != len(ids):
                raise ValueError("Enter each reference row number once.")
            for row in ids:
                if row not in self.rows.index:
                    raise ValueError(f"Reference row {row:,} is outside this audit's evaluated rows.")
            return _LocalBackground(tuple(sorted(map(int, ids))))
        return None

    def explain_model(self, *, max_cases: int = DEFAULT_MODEL_EXPLANATION_CASES) -> ModelExplanation:
        """Summarize feature effects for the baseline model on its audit rows."""
        return summarize_model(self, max_cases=max_cases)

    def explain_group_difference(
        self, comparison: Mapping, reference: Mapping, *, max_cases: int = DEFAULT_GROUP_EXPLANATION_CASES,
    ) -> GroupExplanation:
        return compare_group_attributions(self, comparison, reference, max_cases=max_cases)

    def compare_cutoffs(self, cutoffs: Sequence[float], *, operator: str) -> AuditResult:
        """Compare rules on this run's scores using the same audit settings."""
        metadata = self.result.metadata
        config = AuditConfig(
            sensitive_columns=metadata["sensitive_columns"],
            score_column=metadata["score_column"],
            score_scale=metadata["score_scale"],
            confidence_level=metadata["confidence_level"],
            gap_interval_method=metadata.get("gap_interval_method", "bootstrap"),
            exclude_low_support=metadata.get("exclude_low_support", False),
            min_group_size=metadata["min_group_size"],
            min_metric_denominator=metadata["min_metric_denominator"],
            review_limit_pp=metadata.get("review_limit_pp"),
            random_state=metadata["random_state"],
        )
        return with_threshold_results(
            self.result, self.rows, config, cutoffs, threshold_operator=operator,
            n_resamples=metadata["bootstrap_n_resamples"], reference_group=metadata["reference_group"],
        )


def audit_csv(data: pd.DataFrame, config: AuditConfig, *, n_resamples: int = 1000) -> AuditRun:
    """Audit precomputed CSV labels or classifications derived from a score rule."""
    validated = validate_dataset(data, config)
    return AuditRun(audit_validated(validated, config, n_resamples=n_resamples), validated.evaluation_rows)


def _validate_model_inputs(data: pd.DataFrame, config: AuditConfig) -> ValidationResult:
    if config.prediction_column is not None or config.score_column is not None:
        raise ValueError("Use a model audit configuration without supplied predictions or scores.")
    columns = config.feature_columns
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Select one or more distinct model feature columns.")
    if config.target_column in columns:
        raise ValueError("Remove the observed outcome from the model features.")
    return validate_dataset(data, config, require_prediction=False)


def _resolve_types(
    data: pd.DataFrame, columns: list[str], overrides: Mapping[str, str],
) -> dict[str, str]:
    extra = set(overrides).difference(columns)
    if extra:
        raise ValueError(f"Feature type choices must refer to model inputs. Review {sorted(extra)}.")
    kinds = {column: overrides.get(column, "auto") for column in columns}
    if set(kinds.values()).difference(("auto", "numeric", "categorical")):
        raise ValueError("Choose Auto, Numeric or Categorical for each selected feature.")
    automatic = [name for name, kind in kinds.items() if kind == "auto"]
    if automatic:
        # Missing tokens were already applied during validation.
        profile = profile_dataset(data[automatic], policy=MissingDataPolicy(tokens=()))
        for row in profile.columns.itertuples(index=False):
            kinds[row.column] = "numeric" if row.inferred_type == "numeric" else "categorical"
    return kinds


def _prepare_features(data: pd.DataFrame, kinds: Mapping[str, str]) -> pd.DataFrame:
    features = {}
    for name, kind in kinds.items():
        if kind == "numeric":
            features[name] = _numbers(data[name], name).astype(float)
        else:
            text = data[name].map(str, na_action="ignore").astype(object)
            features[name] = text.where(text.notna(), np.nan)
    return pd.DataFrame(features, index=data.index)


def _holdout(labels: pd.Series, fraction: float, seed: int) -> tuple[pd.Index, pd.Index, bool]:
    if not 0 < fraction < 1:
        raise ValueError("The held-out percentage must be greater than 0 and less than 100.")
    test_count = ceil(len(labels) * fraction)
    if len(labels) - test_count < 2:
        raise ValueError("Choose a smaller held-out percentage or provide more rows for training.")
    try:
        train_ids, test_ids = train_test_split(
            labels.index, test_size=test_count, random_state=seed, stratify=labels,
        )
    except ValueError:
        pass
    else:
        if labels.loc[train_ids].nunique() == 2:
            return train_ids.sort_values(), test_ids.sort_values(), True

    # With rare classes, retain one row of each class for fitting and sample a holdout.
    rng = np.random.default_rng(seed)
    reserved = [rng.choice(group.index) for _, group in labels.groupby(labels)]
    pool = labels.index.difference(reserved, sort=False)
    test_ids = pd.Index(rng.choice(pool, size=test_count, replace=False)).sort_values()
    return labels.index.difference(test_ids, sort=False), test_ids, False


def _finish_model_audit(
    validated: ValidationResult, config: AuditConfig, provider: FittedModelExplainer | ModelWorker,
    kinds: dict[str, str], *, n_resamples: int,
) -> AuditRun:
    scores = provider.evaluation_rows
    rows = validated.evaluation_rows.loc[scores.index].join(scores[["y_pred", "y_score"]])
    audit_input = replace(
        validated,
        evaluation_rows=rows,
        metadata={
            **validated.metadata, **provider.metadata,
            "included_rows": len(rows), "score_column": "y_score", "feature_types": kinds,
        },
    )
    return AuditRun(audit_validated(audit_input, config, n_resamples=n_resamples), rows, provider)


def train_and_audit(
    data: pd.DataFrame, config: AuditConfig, *, algorithm: str,
    feature_types: Mapping[str, str], held_out_fraction: float = 0.2,
    cutoff: float | None = None, n_resamples: int = 1000,
    explanation_limits: AttributionLimits | None = None,
    background_size: int = DEFAULT_BACKGROUND_SIZE, background_seed: int | None = None,
    background_from_audit: bool = False,
) -> AuditRun:
    """Fit a binary classifier and audit its predictions on a disjoint holdout."""
    if config.target_column is None:
        raise ValueError("Select the observed outcome column to train a model.")
    classifier = CLASSIFIERS.get(algorithm)
    if classifier is None:
        raise ValueError("Choose Logistic Regression, Decision Tree or Random Forest.")
    validated = _validate_model_inputs(data, config)
    if config.outcome_mapping == "exact":
        labels = validated.cleaned_data[config.target_column].map(_label_key)
        positive_label = config.positive_label
    else:
        labels = validated.evaluation_rows["y_true"]
        positive_label = 1
    if labels.nunique() != 2:
        raise ValueError("Training requires retained rows from both outcome classes.")

    seed = config.random_state % (2**32)
    train_ids, test_ids, stratified = _holdout(labels, held_out_fraction, seed)
    training_data = validated.cleaned_data.loc[train_ids]
    kinds = _resolve_types(training_data, config.feature_columns, feature_types)
    training_features = _prepare_features(training_data, kinds)
    evaluation_features = _prepare_features(validated.cleaned_data.loc[test_ids], kinds)
    numeric = [name for name, kind in kinds.items() if kind == "numeric"]
    categorical = [name for name, kind in kinds.items() if kind == "categorical"]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
        ), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
    ])
    model = make_pipeline(preprocessing, classifier(random_state=seed))
    model.fit(training_features, labels.loc[train_ids])
    provider = FittedModelExplainer(
        model, evaluation_features, positive_label=positive_label,
        cutoff=cutoff, limits=explanation_limits,
        background_pool=None if background_from_audit else training_features,
        background_size=background_size, background_seed=seed if background_seed is None else background_seed,
    )
    validated.metadata["training_split"] = {
        "training_rows": len(train_ids), "held_out_rows": len(test_ids),
        "held_out_fraction": held_out_fraction, "stratified": stratified, "model_seed": seed,
    }
    if not stratified:
        validated.warnings.append(
            "Stratification was infeasible. The split retained both outcome classes for training."
        )
    return _finish_model_audit(validated, config, provider, kinds, n_resamples=n_resamples)


def import_and_audit(
    data: pd.DataFrame, config: AuditConfig, *, path: str | Path,
    feature_types: Mapping[str, str], trusted_types: tuple[str, ...] = (),
    expected_digest: str | None = None, cutoff: float | None = None, n_resamples: int = 1000,
    explanation_limits: AttributionLimits | None = None,
    background_size: int = DEFAULT_BACKGROUND_SIZE, background_seed: int | None = None,
    on_worker_start: Callable[[ModelWorker], None] | None = None,
) -> AuditRun:
    """Score matching evaluation data with a local trusted fitted model."""
    inspection = inspect_model_details(path, expected_digest=expected_digest)
    python = runtime_for(inspection.sklearn_version)
    worker = None
    if python is None:
        estimator, digest = load_trusted_model(
            path, trusted_types=trusted_types, expected_digest=inspection.digest,
        )
    else:
        worker = ModelWorker(
            python, inspection.sklearn_version, path, inspection.digest, trusted_types, on_start=on_worker_start,
        )
        estimator = worker
    try:
        names = getattr(estimator, "feature_names_in_", None)
        if names is None or len(names) == 0:
            raise ValueError("Use a model fitted with named DataFrame columns.")
        classes = getattr(estimator, "classes_", ())
        if len(classes) != 2:
            raise ValueError("Use a fitted binary model.")
        positive_key = _label_key(config.positive_label)
        negatives = [label for label in classes if _label_key(label) != positive_key]
        if len(negatives) != 1:
            raise ValueError("Enter the positive label used by the fitted model.")
        if config.negative_label is not None and _label_key(config.negative_label) != _label_key(negatives[0]):
            raise ValueError("Enter the negative label used by the fitted model or leave it blank.")
        config = replace(config, feature_columns=list(names), negative_label=negatives[0])
        validated = _validate_model_inputs(data, config)
        kinds = _resolve_types(validated.cleaned_data, config.feature_columns, feature_types)
        features = _prepare_features(validated.cleaned_data, kinds)
        seed = config.random_state if background_seed is None else background_seed
        if worker is None:
            provider = FittedModelExplainer(
                estimator, features, positive_label=config.positive_label, cutoff=cutoff,
                limits=explanation_limits, _artifact_sha256=digest,
                background_size=background_size, background_seed=seed,
            )
        else:
            worker.score(
                features, kinds, positive_label=config.positive_label, cutoff=cutoff, limits=explanation_limits,
                background_size=background_size, background_seed=seed,
            )
            provider = worker
        return _finish_model_audit(validated, config, provider, kinds, n_resamples=n_resamples)
    except BaseException:
        if worker is not None:
            worker.close()
        raise
