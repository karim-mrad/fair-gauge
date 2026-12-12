"""Present one audited decision as plain language and technical details."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite, isnan
from numbers import Real
from operator import ge, gt, le, lt
from typing import Literal, Protocol

from pandas import NA


ExplanationLevel = Literal["prediction_details", "decision_rule", "verified_feature_effects"]
_CUTOFF_RULES = {
    ">=": (ge, "at or above"), ">": (gt, "above"), "<=": (le, "at or below"), "<": (lt, "below"),
}
_NO_MODEL_EVIDENCE = (
    "No model evidence is available for this prediction. "
    "Verified feature effects require the fitted model and matching case data."
)


@dataclass(frozen=True)
class CaseExplanation:
    """Auditor-readable text and the technical evidence that supports it."""

    level: ExplanationLevel
    text: str
    feature_evidence_reason: str | None
    feature_evidence_message: str | None
    technical: dict[str, object] | None = None
    wording_source: str | None = None
    decision_trace: DecisionTrace | None = None

    @property
    def technical_view(self) -> dict[str, object]:
        """Return a decision trace and any verified feature evidence."""
        view = {"level": self.level, **(self.technical or {})}
        if self.decision_trace is not None:
            view["decision_trace"] = self.decision_trace.to_dict()
        if self.feature_evidence_message:
            view["feature_evidence_message"] = self.feature_evidence_message
        return view


@dataclass(frozen=True)
class DecisionTrace:
    predicted_class: int
    positive_meaning: str
    score: float | None
    score_kind: Literal["score", "probability"]
    applied_cutoff: float | None
    comparison: str
    positive_label: object = None

    @property
    def class_from_rule(self) -> int | None:
        if self.score is None or self.applied_cutoff is None:
            return None
        compare, _ = _CUTOFF_RULES[self.comparison]
        return int(compare(self.score, self.applied_cutoff))

    def to_dict(self) -> dict[str, object]:
        rule_class = self.class_from_rule
        return {
            "predicted_class": self.predicted_class,
            "positive_meaning": self.positive_meaning,
            "score": self.score,
            "score_scale": self.score_kind,
            "applied_cutoff": self.applied_cutoff,
            "operator": self.comparison if self.applied_cutoff is not None else None,
            "class_from_rule": rule_class,
            "rule_matches_prediction": None if rule_class is None else rule_class == self.predicted_class,
        }


@dataclass(frozen=True)
class _LocalBackground:
    row_ids: tuple[int, ...]
    group: dict[str, object] | None = None


class CaseEvidenceProvider(Protocol):
    def _explain(
        self, prediction: DecisionTrace, *, case_id: object, source: dict | None,
        background: _LocalBackground | None = None,
    ) -> CaseExplanation:
        raise NotImplementedError("A case evidence provider must implement _explain.")


def _number(value: object, field: str, *, probability: bool) -> float:
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    if probability and not 0 <= value <= 1:
        raise ValueError(f"{field} must be between 0 and 1 for a probability.")
    return float(value)


def _prediction(row: Mapping[str, object], metadata: Mapping[str, object]) -> DecisionTrace:
    predicted_class = row.get("y_pred")
    if (not isinstance(predicted_class, Real) or isinstance(predicted_class, bool)
            or predicted_class not in (0, 1)):
        raise ValueError("A selected case needs a normalized y_pred of 0 or 1.")

    label_mapping = metadata.get("labels")
    positive_label = label_mapping.get("positive") if isinstance(label_mapping, Mapping) else None
    supplied_meaning = metadata.get("positive_meaning")
    meaning = supplied_meaning.strip().rstrip(".") if isinstance(supplied_meaning, str) else ""
    if not meaning:
        meaning = f"the original label {positive_label!r}" if positive_label is not None else "the selected positive outcome"

    score_kind = metadata.get("score_scale", metadata.get("score_kind", "score"))
    if "score_kind" in metadata and metadata["score_kind"] != score_kind:
        raise ValueError("score_scale and score_kind disagree.")
    if score_kind not in ("score", "probability"):
        raise ValueError("The score scale must be 'score' or 'probability'.")
    probability = score_kind == "probability"
    raw_score = row.get("y_score")
    missing_score = raw_score is None or raw_score is NA or (isinstance(raw_score, Real) and isnan(raw_score))
    score = None if missing_score else _number(raw_score, "y_score", probability=probability)

    rule = metadata.get("score_rule")
    cutoff, comparison = None, ">="
    if rule is not None:
        if not isinstance(rule, Mapping):
            raise ValueError("score_rule must record a cutoff and a comparison.")
        comparison = rule.get("operator", rule.get("comparison"))
        if "comparison" in rule and rule["comparison"] != comparison:
            raise ValueError("score_rule operator and comparison disagree.")
        if not isinstance(comparison, str) or comparison not in _CUTOFF_RULES:
            raise ValueError("score_rule comparison must be >=, >, <=, or <.")
        cutoff = _number(rule.get("cutoff"), "The cutoff", probability=probability)

    return DecisionTrace(int(predicted_class), meaning, score, score_kind, cutoff, comparison, positive_label)


def _describe_decision(prediction: DecisionTrace) -> CaseExplanation:
    kind = "positive-class probability" if prediction.score_kind == "probability" else "score"
    parts = [f"The recorded prediction is class {prediction.predicted_class}. Class 1 means {prediction.positive_meaning}."]
    if prediction.score is not None:
        parts.append(f"The recorded {kind} is {prediction.score}.")

    level: ExplanationLevel = "prediction_details"
    if prediction.applied_cutoff is None:
        parts.append("The applied decision cutoff was unavailable.")
    elif prediction.score is None:
        parts.append(f"A score is needed to check the recorded cutoff of {prediction.applied_cutoff}.")
    else:
        _, relation = _CUTOFF_RULES[prediction.comparison]
        parts.append(f"The recorded rule assigns class 1 when the {kind} is {relation} {prediction.applied_cutoff}.")
        resulting_class = prediction.class_from_rule
        if resulting_class == prediction.predicted_class:
            level = "decision_rule"
            parts.append(f"Applying that rule to this {kind} gives class {resulting_class}.")
        else:
            parts.append(f"That rule would give class {resulting_class}. Check which rule produced the recorded class.")

    return CaseExplanation(
        level, " ".join(parts), "no_model_evidence", _NO_MODEL_EVIDENCE, wording_source="deterministic",
    )


def explain_case(row: Mapping[str, object], metadata: Mapping[str, object], *,
                 model: CaseEvidenceProvider | None = None,
                 background: _LocalBackground | None = None) -> CaseExplanation:
    """Choose the strongest explanation supported by a normalized case and its run metadata."""
    prediction = _prediction(row, metadata)
    if model is None:
        if background is not None:
            raise ValueError("Choosing reference cases requires a fitted model.")
        explanation = _describe_decision(prediction)
    else:
        source = metadata.get("model_provenance")
        options = {} if background is None else {"background": background}
        explanation = model._explain(
            prediction, case_id=row.get("case_id"),
            source=dict(source) if isinstance(source, Mapping) else None, **options,
        )
    return replace(explanation, decision_trace=prediction)
