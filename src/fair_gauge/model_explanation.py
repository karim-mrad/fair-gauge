"""Summarize fitted case effects across a reproducible audit cohort."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows import AuditRun


DEFAULT_MODEL_EXPLANATION_CASES = 64
DEFAULT_GROUP_EXPLANATION_CASES = 32


@dataclass(frozen=True)
class FeatureImportance:
    feature: str
    mean_absolute_effect: float


@dataclass(frozen=True)
class ModelExplanation:
    text: str
    audited_rows: int
    selected_rows: int = 0
    explained_rows: int = 0
    approximate_rows: int = 0
    unconverged_rows: int = 0
    units: str | None = None
    reference: str | None = None
    ranked_features: tuple[FeatureImportance, ...] = ()


@dataclass(frozen=True)
class GroupAttribution:
    feature: str
    comparison_mean: float
    reference_mean: float

    @property
    def difference(self) -> float:
        return self.comparison_mean - self.reference_mean


@dataclass(frozen=True)
class GroupExplanation:
    comparison_counts: tuple[int, int, int]
    reference_counts: tuple[int, int, int]
    score_difference: float | None
    ranked_features: tuple[GroupAttribution, ...]
    warnings: tuple[str, ...] = ()


def _top_effects_text(ranked: tuple[FeatureImportance, ...], units: str | None) -> str:
    effects = [item for item in ranked[:3] if item.mean_absolute_effect > 0]
    if not effects:
        return "The model's feature effects were zero for these cases and this reference."
    scale, label = (100, "percentage points") if units == "probability" else (1, "log-odds")
    names = [item.feature.replace("_", " ") for item in effects]
    magnitudes = [f"{item.mean_absolute_effect * scale:.3g} {label}" for item in effects]
    if len(effects) == 1:
        return f"{names[0]} had the largest average feature effect, at {magnitudes[0]}."
    descriptions = [f"{name} ({magnitude})" for name, magnitude in zip(names, magnitudes)]
    return f"The largest average feature effects were {', '.join(descriptions[:-1])} and {descriptions[-1]}."


def summarize_model(run: AuditRun, *, max_cases: int) -> ModelExplanation:
    """Rank features by their mean absolute contribution across verified cases."""
    if type(max_cases) is not int or max_cases < 1:
        raise ValueError("Choose a positive number of cases for the model explanation.")
    total = len(run.rows)
    if run.model is None:
        positive = int(run.rows["y_pred"].sum())
        return ModelExplanation(
            f"Positive predictions account for {positive:,} of {total:,} audited cases. "
            "Ranking feature effects requires a fitted model and matching evaluation inputs. "
            "This audit used supplied predictions or scores.",
            total,
        )

    selected = min(max_cases, total)
    seed = run.result.metadata["random_state"]
    positions = sorted(Random(seed).sample(range(total), selected)) if selected < total else range(total)
    columns: dict[str, list[float]] = {}
    units = reference = None
    explained = approximate = unconverged = 0
    for position in positions:
        case = run.explain(run.rows.index[position])
        if case.level != "verified_feature_effects" or case.technical is None:
            continue
        attribution = case.technical["attribution"]
        effects = {term["feature"]: abs(term["contribution"]) for term in attribution["ranked_features"]}
        if not columns:
            units, reference = attribution["units"], attribution["reference"]
            columns = {feature: [] for feature in effects}
        if effects.keys() != columns.keys() or (units, reference) != (attribution["units"], attribution["reference"]):
            raise ValueError("The verified cases use different feature sets, units or references.")
        for feature, value in effects.items():
            columns[feature].append(value)
        explained += 1
        if not attribution.get("exact_shapley", True):
            approximate += 1
            unconverged += int(attribution["convergence"]["status"] != "converged")

    if not explained:
        return ModelExplanation(
            f"Verified feature effects were unavailable for the {selected:,} selected cases. "
            "Open a case explanation to see its evidence status.",
            total, selected,
        )

    ranked = tuple(sorted(
        (FeatureImportance(feature, fsum(values) / explained) for feature, values in columns.items()),
        key=lambda item: (-item.mean_absolute_effect, item.feature),
    ))
    text = _top_effects_text(ranked, units)
    case_noun = "case" if explained == 1 else "cases"
    row_noun = "row" if selected == 1 else "rows"
    text += (
        f" The ranking uses {explained:,} verified {case_noun} from {selected:,} selected audit {row_noun} "
        f"({total:,} audited). It measures the size of each feature's contribution relative to "
        "the same reference. Effects can raise or lower the model estimate in an individual case."
    )
    if explained < selected:
        text += f" Missing feature evidence affected {selected - explained:,} of the selected cases."
    if approximate:
        text += f" Attribution used sampled estimates in {approximate:,} of the verified cases."
    if unconverged:
        text += f" Sampling convergence was incomplete for {unconverged:,} of those estimates."
    text += " Group fairness and causal conclusions require separate evidence."
    return ModelExplanation(
        text, total, selected_rows=selected, explained_rows=explained,
        approximate_rows=approximate, unconverged_rows=unconverged,
        units=units, reference=reference, ranked_features=ranked,
    )


def compare_group_attributions(
    run: AuditRun, comparison: Mapping, reference: Mapping, *, max_cases: int,
) -> GroupExplanation:
    """Compare signed mean effects for two disjoint cohorts using one fitted background."""
    if run.model is None:
        raise ValueError("Comparing feature effects requires a fitted model.")
    if type(max_cases) is not int or max_cases < 1:
        raise ValueError("Choose a positive number of cases per group.")
    metadata = run.result.metadata
    if (not comparison or comparison.keys() != reference.keys() or comparison == reference
            or not comparison.keys() <= set(metadata["sensitive_columns"])):
        raise ValueError("Choose two distinct groups in the same audited breakdown.")
    digest = metadata["explanation_background"]["sha1"]
    min_support = metadata["min_group_size"]
    warnings = []

    def summarize(group, label):
        rows = run.rows
        for column, value in group.items():
            rows = rows.loc[rows[column].eq(value)]
        ids = sorted(rows.index)
        selected = min(max_cases, len(ids))
        if selected < len(ids):
            ids = Random(metadata["random_state"]).sample(ids, selected)
        scores, values = [], {}
        unconverged = 0
        for row_id in ids:
            case = run.explain(row_id)
            if case.level != "verified_feature_effects" or case.technical is None:
                continue
            evidence = case.technical["attribution"]
            if evidence["units"] != "probability" or evidence["background"]["sha1"] != digest:
                raise ValueError("Group comparison requires the same probability scale and background for both groups.")
            scores.append(case.technical["prediction"]["probability"])
            for term in evidence["ranked_features"]:
                values.setdefault(term["feature"], []).append(term["contribution"])
            unconverged += evidence["convergence"]["status"] == "unconverged"
        verified = len(scores)
        if verified < min_support:
            warnings.append(f"Low support: {label} has {verified:,} verified cases, "
                            f"below the {min_support:,}-row warning threshold.")
        if verified < selected:
            warnings.append(f"{label.capitalize()} is missing feature evidence for {selected - verified:,} selected cases.")
        if unconverged:
            warnings.append(f"Sampling convergence was incomplete for {unconverged:,} cases in the {label}.")
        counts = (len(rows), selected, verified)
        if not verified:
            return counts, None, {}
        return counts, fsum(scores) / verified, {name: fsum(effects) / verified for name, effects in values.items()}

    comp_counts, comp_score, comp_effects = summarize(comparison, "comparison group")
    ref_counts, ref_score, ref_effects = summarize(reference, "reference group")
    if comp_score is None or ref_score is None:
        return GroupExplanation(comp_counts, ref_counts, None, (), tuple(warnings))
    if comp_effects.keys() != ref_effects.keys():
        raise ValueError("Verified cases did not report the same model inputs for both groups.")
    ranked = tuple(sorted(
        (GroupAttribution(name, value, ref_effects[name]) for name, value in comp_effects.items()),
        key=lambda row: (-abs(row.difference), row.feature),
    ))
    return GroupExplanation(comp_counts, ref_counts, comp_score - ref_score, ranked, tuple(warnings))
