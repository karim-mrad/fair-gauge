"""Summarize fitted case effects across a reproducible audit cohort."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows import AuditRun


DEFAULT_MODEL_EXPLANATION_CASES = 64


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
