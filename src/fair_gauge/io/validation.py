"""Convert precomputed CSV predictions to the evaluation rows used by the metric engine."""
from dataclasses import asdict, dataclass
from numbers import Integral
from fair_gauge.core.thresholds import predictions_at_cutoff

import numpy as np
import pandas as pd

from fair_gauge.config import AuditConfig
from fair_gauge.io.missing import MissingDataPreview, _assess_missing_data


@dataclass
class ValidationResult:
    cleaned_data: pd.DataFrame
    evaluation_rows: pd.DataFrame
    preview: MissingDataPreview
    metadata: dict
    warnings: list[str]


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


def _label_key(value):
    # CSV fields arrive as text. Preserve spelling, case, and leading zeros.
    value = _native(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, Integral):
        return str(value)
    if isinstance(value, float) and np.isfinite(value):
        return str(int(value)) if value.is_integer() else str(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"Expected a nonmissing, finite binary label, got {value!r}.")


def _normalize_labels(clean, config, evaluation):
    columns = [(config.prediction_column, "y_pred")]
    if config.outcome_mapping == "exact":
        columns.insert(0, (config.target_column, "y_true"))
    positive = _label_key(config.positive_label)
    negative = None if config.negative_label is None else _label_key(config.negative_label)
    if negative == positive:
        raise ValueError("The positive and negative labels must be distinct.")
    observed = {}
    for column, _ in columns:
        if column:
            for value in clean[column].unique():
                observed.setdefault(_label_key(value), value)
    others = observed.keys() - {positive}
    if negative is None and others:
        if len(others) == 1 and (positive in observed or {positive, *others} == {"0", "1"}):
            negative = next(iter(others))
        else:
            raise ValueError(f"Cannot infer a binary domain for {sorted(observed)}. Check the labels "
                             "and specify negative_label for a single observed negative class.")
    unknown = others - {negative}
    if unknown:
        raise ValueError(f"Unexpected binary labels {sorted(unknown)}; expected {positive!r} or {negative!r}.")
    for column, output in columns:
        if column:
            evaluation[output] = clean[column].map(_label_key).eq(positive).astype(int)
    original_negative = config.negative_label if config.negative_label is not None else observed.get(negative)
    labels = {"positive": config.positive_label, "negative": original_negative}
    return {key: _native(value) for key, value in labels.items()}


def _normalize_outcome(clean, config, evaluation):
    values = clean[config.target_column].astype(object).map(_label_key)
    label = config.outcome_match_label
    matched = values.eq(_label_key(label))
    match_is_positive = config.outcome_mapping == "other_negative"
    evaluation["y_true"] = matched.eq(match_is_positive).astype(int)
    return {
        "rule": config.outcome_mapping,
        "label": _native(label),
        "validated_rows": len(values),
        "matched_rows": int(matched.sum()),
        "fallback_counts": {value: int(count) for value, count in values[~matched].value_counts().items()},
    }


def _numbers(series, column):
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & (~np.isfinite(numeric) | series.map(lambda v: isinstance(v, (bool, np.bool_))))
    if invalid.any():
        raise ValueError(f"Expected finite numbers in {column!r}; check source row {series.index[invalid][0]}.")
    return numeric


def validate_dataset(
    df: pd.DataFrame, config: AuditConfig, *, require_prediction: bool = True,
) -> ValidationResult:
    """Apply the previewed policy to a copy. Source IDs count data records starting at 1."""
    clean, preview = _assess_missing_data(df, config, require_prediction=require_prediction)
    if preview.errors:
        raise ValueError(" ".join(preview.errors))
    dropped = preview.columns.index[preview.columns["drop"]].tolist()
    clean = clean.loc[~preview.rows["exclude"]].drop(columns=dropped)
    evaluation = pd.DataFrame(index=clean.index)
    outcome_mapping = None
    if config.outcome_mapping != "exact":
        outcome_mapping = _normalize_outcome(clean, config, evaluation)
    labels = _normalize_labels(clean, config, evaluation)
    warnings = []
    rule = None
    if config.score_column:
        score = _numbers(clean[config.score_column], config.score_column)
        if config.score_scale == "probability" and not score.dropna().between(0, 1).all():
            raise ValueError(f"Probabilities in {config.score_column!r} must be between 0 and 1.")
        evaluation["y_score"] = score
        if config.prediction_column is None:
            if config.score_cutoff is None or config.score_operator is None:
                raise ValueError(
                    "Scores-only input requires an explicit cutoff and comparison operator."
                )
            evaluation["y_pred"] = predictions_at_cutoff(
                score, config.score_cutoff, config.score_operator
            )
            rule = {"column": config.score_column, "operator": config.score_operator,
                    "cutoff": _native(config.score_cutoff)}
        elif score.isna().any():
            warnings.append(f"{int(score.isna().sum())} retained rows lack optional scores; "
                            "their supplied predictions are used for the main audit.")

    for column in config.sensitive_columns:
        if column in ("y_pred", "y_score", "y_true"):
            raise ValueError(f"Sensitive column {column!r} conflicts with a reserved evaluation column.")
        values = clean[column]
        if column in config.sensitive_bins:
            edges = config.sensitive_bins[column]
            names = [f"{'[' if i == 0 else '('}{a}, {b}]" for i, (a, b) in enumerate(zip(edges, edges[1:]))]
            values = pd.cut(_numbers(values, column), edges, labels=names, include_lowest=True)
            if values.isna().any():
                raise ValueError(f"Values in {column!r} fall outside the chosen bin edges.")
        elif values.isin([np.inf, -np.inf]).any():
            raise ValueError(f"Infinite values in sensitive column {column!r}.")
        else:
            spellings = {}
            for value in values.unique():
                if isinstance(value, str):
                    spellings.setdefault(" ".join(value.split()).casefold(), []).append(value)
            for variants in spellings.values():
                if len(variants) > 1:
                    warnings.append(f"Review distinct group labels in {column!r}: {variants}.")
        evaluation[column] = values

    excluded = preview.rows.loc[preview.rows["exclude"], ["reasons"]].reset_index()
    group_impact = preview.group_impact.astype(object)
    prediction_source = None
    if config.prediction_column:
        prediction_source = "supplied_labels"
    elif config.score_column:
        prediction_source = "score_cutoff"
    metadata = {
        "input_rows": len(df), "included_rows": len(clean), "excluded_rows": excluded.to_dict("records"),
        "source_row_id": "one-based input record position", "dropped_columns": dropped,
        "missing_policy": asdict(config.missing_data),
        "group_retention": group_impact.where(group_impact.notna(), None).to_dict("records"),
        "target_column": config.target_column, "prediction_column": config.prediction_column,
        "sensitive_columns": list(config.sensitive_columns),
        "sensitive_bins": {col: list(map(_native, edges)) for col, edges in config.sensitive_bins.items()},
        "labels": labels, "score_column": config.score_column, "score_scale": config.score_scale,
        "prediction_source": prediction_source,
        "score_rule": rule,
    }
    if outcome_mapping is not None:
        metadata["outcome_mapping"] = outcome_mapping
    if config.target_column is None:
        warnings.append("No observed outcomes supplied. Selection rate, demographic parity and disparate impact are available.")
    return ValidationResult(clean, evaluation, preview, metadata, warnings)
