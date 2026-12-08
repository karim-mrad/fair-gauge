"""Preview missing-data decisions against the original population before applying them."""
from dataclasses import dataclass
from difflib import get_close_matches

import pandas as pd

from fair_gauge.config import AuditConfig, MissingDataPolicy


def _require_columns(df, names):
    for name in names:
        if name not in df:
            matches = get_close_matches(name, df.columns, n=1)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ValueError(f"Unknown column {name!r}.{hint}")


def missing_mask(df: pd.DataFrame, policy: MissingDataPolicy) -> pd.DataFrame:
    if df.empty or not df.columns.is_unique:
        raise ValueError("Expected a nonempty table with unique column names.")
    _require_columns(df, policy.column_tokens)
    mask = df.isna()
    for column in df:
        tokens = {t.strip().casefold() for t in policy.column_tokens.get(column, policy.tokens)}
        if tokens:
            mask[column] |= df[column].map(
                lambda value: isinstance(value, str) and value.strip().casefold() in tokens
            )
    return mask


@dataclass
class MissingDataPreview:
    columns: pd.DataFrame  # Counts, fractions, proposed drops and protected roles.
    rows: pd.DataFrame  # One-based source record ID, counts, missing names and reasons.
    group_impact: pd.DataFrame
    errors: list[str]


def _assess_missing_data(df: pd.DataFrame, config: AuditConfig, *, require_prediction: bool = True):
    policy = config.missing_data
    raw = df.copy(deep=False)
    raw.index = pd.RangeIndex(1, len(df) + 1, name="source_row_id")
    mask = missing_mask(raw, policy)
    labels = [c for c in (config.target_column, config.prediction_column, config.score_column) if c]
    overlap = set(labels).intersection(config.sensitive_columns)
    if overlap:
        raise ValueError(f"Sensitive columns also assigned to target, prediction or score: {sorted(overlap)}")
    mapped = set(labels + config.sensitive_columns + config.feature_columns)
    _require_columns(df, [*mapped, *policy.row_columns, *policy.drop_columns])

    columns = pd.DataFrame({"missing_count": mask.sum(), "missing_fraction": mask.mean()})
    columns["mapped"] = columns.index.isin(mapped)
    columns["drop"] = columns.index.isin(policy.drop_columns)
    if policy.drop_column_above is not None:
        columns["drop"] |= columns["missing_fraction"] > policy.drop_column_above
    protected = columns.index[columns["mapped"] & columns["drop"]].tolist()
    errors = []
    if protected:
        errors.append(f"Proposed column drop affects mapped columns {protected}. Revise mappings or policy.")

    required = list(config.sensitive_columns)
    if config.target_column:
        required.append(config.target_column)
    prediction_source = config.prediction_column or config.score_column
    if prediction_source:
        required.append(prediction_source)
    elif require_prediction:
        raise ValueError("Select a prediction column or score column for a CSV audit.")

    scoped = mask[policy.row_columns] if policy.row_columns else mask
    rows = pd.DataFrame({"missing_count": mask.sum(axis=1), "scoped_count": scoped.sum(axis=1)})
    rows["scoped_fraction"] = rows["scoped_count"] / len(scoped.columns)
    threshold = pd.Series(False, index=raw.index)
    if policy.drop_row_at_count is not None:
        threshold = rows["scoped_count"] >= policy.drop_row_at_count
    if policy.drop_row_at_fraction is not None:
        threshold = rows["scoped_fraction"] >= policy.drop_row_at_fraction
    missing_required = mask[required].any(axis=1)
    if policy.missing_required == "error" and (missing_required & ~threshold).any():
        affected = mask.loc[missing_required & ~threshold, required]
        names = affected.columns[affected.any()].tolist()
        errors.append(f"{len(affected)} retained rows have missing required values in {names}. "
                      "Review the rows or select missing_required='exclude'.")
    rows["exclude"] = threshold | (missing_required & (policy.missing_required == "exclude"))
    rows["missing_columns"] = [
        mask.columns[flags].tolist() for flags in mask.to_numpy(dtype=bool)
    ]
    required_set = set(required)
    rows["reasons"] = [
        (["row threshold"] if above else []) + [f"missing {c}" for c in names if c in required_set]
        for above, names in zip(threshold, rows["missing_columns"])
    ]
    if rows["exclude"].all():
        errors.append("The proposed missing-data policy excludes all rows.")

    clean = raw.mask(mask)
    impact = []
    for column in config.sensitive_columns:
        groups = rows["exclude"].groupby(clean[column], sort=False, observed=True, dropna=False)
        for value, members in groups:
            removed = int(members.sum())
            impact.append({"column": column, "group": None if pd.isna(value) else value,
                           "before": len(members), "excluded": removed, "after": len(members) - removed})
    return clean, MissingDataPreview(columns, rows, pd.DataFrame(impact), errors)


def preview_missing_data(
    df: pd.DataFrame, config: AuditConfig, *, require_prediction: bool = True,
) -> MissingDataPreview:
    """Compute every threshold against the original rows and columns, before any drops."""
    return _assess_missing_data(df, config, require_prediction=require_prediction)[1]
