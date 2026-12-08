"""Local case evidence for trained or imported binary scikit-learn models."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from math import fsum, isclose, isfinite
from numbers import Integral
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from .core.attribution import AttributionBudgetError, AttributionLimits, probability_effects
from .explainability import CaseExplanation, DecisionTrace, _describe_decision, _number
from .io.model_loader import load_trusted_model
from .io.validation import _label_key, _native


_SUPPORTED = (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
_PROBABILITY_TOLERANCE = 1e-12


def _case_id(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return str(value)
    return None


def _same_probability(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=0.0, abs_tol=_PROBABILITY_TOLERANCE)


def _reference_value(value: object) -> str | float | int | bool | None:
    value = _native(value)
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, (str, float, int, bool)):
        return value
    return str(value)


class FittedModelExplainer:
    """Score named evaluation rows and replay a selected prediction from that run."""

    def __init__(
        self, estimator, evaluation_features: pd.DataFrame, *, positive_label: object,
        reference: pd.DataFrame | None = None, cutoff: float | None = None,
        limits: AttributionLimits | None = None, _artifact_sha256: str | None = None,
    ):
        classifier = estimator.steps[-1][1] if isinstance(estimator, Pipeline) and estimator.steps else estimator
        if type(classifier) not in _SUPPORTED:
            raise ValueError("Use a fitted Logistic Regression, Decision Tree or Random Forest classifier.")
        check_is_fitted(estimator)
        classes = estimator.classes_
        if not isinstance(classes, np.ndarray) or classes.ndim != 1 or len(classes) != 2:
            raise ValueError("Case explanations require a binary classifier.")
        labels = [_native(label) for label in classes]
        keys = [_label_key(label) for label in labels]
        positive_key = _label_key(positive_label)
        if len(set(keys)) != 2 or positive_key not in keys:
            raise ValueError("Select a positive label that uniquely matches one fitted class.")

        names = getattr(estimator, "feature_names_in_", None)
        if names is None:
            raise ValueError("Fit the model with named DataFrame columns so the feature order can be verified.")
        columns = list(names)
        if not columns or len(set(columns)) != len(columns) or any(not name.strip() for name in columns):
            raise ValueError("The fitted model needs distinct, nonblank feature names.")
        if evaluation_features.empty or list(evaluation_features.columns) != columns:
            raise ValueError("Evaluation features must match the fitted feature names and order.")
        case_ids = [_case_id(value) for value in evaluation_features.index]
        if None in case_ids or len(set(case_ids)) != len(case_ids):
            raise ValueError("Evaluation features need unique, nonblank case IDs in the index.")
        if reference is not None and (len(reference) != 1 or list(reference.columns) != columns):
            raise ValueError("Supply one reference row with the same ordered model features.")

        if limits is not None and not isinstance(limits, AttributionLimits):
            raise TypeError("Explanation limits must be an AttributionLimits instance.")
        self._limits = AttributionLimits() if limits is None else limits
        self._fitted_width = int(classifier.n_features_in_)
        trees = getattr(classifier, "estimators_", (classifier,) if isinstance(classifier, DecisionTreeClassifier) else ())
        self._tree_work = sum(tree.get_depth() + 1 for tree in trees)
        self._estimator = estimator
        self._features = evaluation_features.copy(deep=True)
        self._reference = self._features.iloc[[0]].copy() if reference is None else reference.copy(deep=True)
        self._reference_kind = "first_evaluation_row" if reference is None else "supplied_reference"
        self._case_positions = {case_id: index for index, case_id in enumerate(case_ids)}
        self._positive_key = positive_key
        self._positive_index = keys.index(positive_key)
        self._labels = {"positive": labels[self._positive_index], "negative": labels[1 - self._positive_index]}
        self._cutoff = None if cutoff is None else _number(cutoff, "The applied cutoff", probability=True)
        self._estimator_state = joblib.hash(estimator, hash_name="sha1")
        self._provenance = {
            "prediction_source": "imported_model" if _artifact_sha256 is not None else "trained_model",
            "algorithm": type(classifier).__name__,
            "scikit_learn_version": sklearn.__version__,
            "estimator_state_sha1": self._estimator_state,
            "run_sha1": joblib.hash(
                (self._estimator_state, self._features, self._reference, self._reference_kind,
                 self._positive_key, self._cutoff, _artifact_sha256), hash_name="sha1",
            ),
        }
        if _artifact_sha256 is not None:
            self._provenance["artifact_sha256"] = _artifact_sha256
        scores = self._probabilities(self._features)
        classes = self._decisions(self._features, scores)
        self._rows = pd.DataFrame(
            {"case_id": case_ids, "y_pred": classes, "y_score": scores}, index=self._features.index,
        )
        self._baseline = float(self._probabilities(self._reference)[0])

    @classmethod
    def from_skops(
        cls, path: str | Path, evaluation_features: pd.DataFrame, *, positive_label: object,
        reference: pd.DataFrame | None = None, cutoff: float | None = None,
        trusted_types: Collection[str] = (), limits: AttributionLimits | None = None,
    ) -> FittedModelExplainer:
        """Load a trusted local artifact with explicit review of additional skops types."""
        estimator, digest = load_trusted_model(path, trusted_types=trusted_types)
        return cls(
            estimator, evaluation_features, positive_label=positive_label, reference=reference,
            cutoff=cutoff, limits=limits, _artifact_sha256=digest,
        )

    @property
    def evaluation_rows(self) -> pd.DataFrame:
        """Return normalized case IDs, binary predictions and positive-class probabilities."""
        return self._rows.copy(deep=True)

    @property
    def metadata(self) -> dict[str, object]:
        """Use this metadata with the scored rows in the same audit run."""
        rule = None if self._cutoff is None else {"column": "y_score", "cutoff": self._cutoff, "operator": ">="}
        return {
            "prediction_source": self._provenance["prediction_source"],
            "model_provenance": self._provenance.copy(),
            "labels": self._labels.copy(),
            "score_scale": "probability",
            "score_rule": rule,
        }

    def _probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = np.asarray(self._estimator.predict_proba(frame), dtype=float)
        if (probabilities.shape != (len(frame), 2) or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=_PROBABILITY_TOLERANCE)):
            raise ValueError("The fitted model returned invalid binary probabilities.")
        return probabilities[:, self._positive_index]

    def _decisions(self, frame: pd.DataFrame, probabilities: np.ndarray) -> np.ndarray:
        if self._cutoff is not None:
            return (probabilities >= self._cutoff).astype(int)
        labels = self._estimator.predict(frame)
        return np.array([int(_label_key(label) == self._positive_key) for label in labels])

    def _attribution(self, case: pd.DataFrame, probability: float) -> dict:
        start = perf_counter_ns()
        pair = pd.concat([self._reference, case], ignore_index=True)
        effects, budget, convergence = probability_effects(
            pair, self._probabilities, baseline=self._baseline, probability=probability,
            fitted_width=self._fitted_width, tree_work=self._tree_work, limits=self._limits,
        )
        exact = convergence["status"] == "exact"
        reconstructed = fsum((self._baseline, *effects))
        if not _same_probability(reconstructed, probability):
            raise ValueError("The feature effects did not reconstruct the positive-class probability.")
        ranked = sorted(zip(pair.columns, map(float, effects)), key=lambda term: -abs(term[1]))
        return {
            "method": "reference_subset_shapley" if exact else "reference_permutation_shapley",
            "units": "probability",
            "reference": self._reference_kind,
            "reference_input": {
                "row_id": _case_id(self._reference.index[0]),
                "values": {name: _reference_value(self._reference[name].iat[0]) for name in pair.columns},
            },
            "baseline_probability": self._baseline,
            "ranked_features": [
                {"feature": name, "rank": i, "contribution": value, "magnitude": abs(value),
                 "direction": ("increases" if value > 0 else "decreases" if value < 0 else "neutral")}
                for i, (name, value) in enumerate(ranked, 1)
            ],
            "permutations": convergence["permutations"],
            "exact_shapley": exact,
            "computation": {**budget, "runtime_ms": (perf_counter_ns() - start) / 1e6},
            "convergence": convergence,
            "reconstructed_probability": reconstructed,
            "probability_error": abs(reconstructed - probability),
        }

    def _explain(self, prediction: DecisionTrace, *, case_id: object, source: dict | None) -> CaseExplanation:
        decision = _describe_decision(prediction)
        if source != self._provenance:
            return replace(decision, feature_evidence_reason="model_provenance_mismatch",
                           feature_evidence_message="The model and scored run must match this audit.")
        position = self._case_positions.get(_case_id(case_id))
        if position is None:
            return replace(decision, feature_evidence_reason="case_not_found",
                           feature_evidence_message="The case ID was missing or did not match the scored evaluation rows.")
        score = prediction.score
        row = self._rows.iloc[position]
        try:
            matching_label = _label_key(prediction.positive_label) == self._positive_key
        except ValueError:
            matching_label = False
        if (score is None or prediction.score_kind != "probability" or not matching_label
                or prediction.applied_cutoff != self._cutoff
                or (self._cutoff is not None and prediction.comparison != ">=")
                or prediction.predicted_class != row["y_pred"]
                or not _same_probability(score, row["y_score"])
                or (self._cutoff is not None and prediction.class_from_rule != prediction.predicted_class)):
            return replace(decision, feature_evidence_reason="prediction_mismatch",
                           feature_evidence_message="The recorded prediction or decision rule differs from the scored run.")
        case = self._features.iloc[[position]]
        try:
            if joblib.hash(self._estimator, hash_name="sha1") != self._estimator_state:
                raise ValueError("The fitted model has changed since scoring.")
            replay_scores = self._probabilities(case)
            probability = float(replay_scores[0])
            if (not _same_probability(probability, score)
                    or int(self._decisions(case, replay_scores)[0]) != prediction.predicted_class):
                raise ValueError("Replay did not reproduce the recorded prediction.")
            attribution = self._attribution(case, probability)
        except AttributionBudgetError as error:
            return replace(decision, feature_evidence_reason="attribution_budget_limited",
                           feature_evidence_message=str(error))
        except (TypeError, ValueError, FloatingPointError):
            return replace(decision, feature_evidence_reason="evidence_verification_failed",
                           feature_evidence_message="The fitted model could not verify the feature effects for this case.")

        missing = (case.isna().any() | self._reference.isna().any())
        quality = [{"code": "missing_input", "feature": name} for name in missing.index[missing]]
        reference = "the first evaluation case" if self._reference_kind == "first_evaluation_row" else "the supplied reference"
        effects = []
        for term in attribution["ranked_features"][:3]:
            if term["contribution"] == 0:
                continue
            name = term["feature"].replace("_", " ").strip() or term["feature"]
            direction = "up" if term["contribution"] > 0 else "down"
            magnitude = term["magnitude"] * 100
            amount = f"{magnitude:.3g}" if magnitude >= 0.01 else "less than 0.01"
            effects.append(f"{name} ({direction} {amount} percentage points)")
        reference_id = attribution["reference_input"]["row_id"]
        if reference_id is not None:
            reference += f" (row {reference_id})"
        text = f"{decision.text}\n\nThe fitted probability for {reference} is about {self._baseline:.2%}."
        if effects:
            summary = effects[0] if len(effects) == 1 else f"{', '.join(effects[:-1])} and {effects[-1]}"
            text += f" Relative to that reference, the largest effects on the estimated probability came from {summary}."
        else:
            text += " Replacing reference values with this case produced no feature effects."

        convergence = attribution["convergence"]
        if not attribution["exact_shapley"]:
            status = ("met the sampling convergence targets" if convergence["status"] == "converged"
                      else "stopped before meeting the sampling convergence targets")
            text += f" Approximate effects were estimated from sampled feature orders. The calculation {status}."
        if quality:
            text += " Some inputs in the case or reference were missing. Review the model's missing-value handling."
        text += (" These effects describe how the fitted model uses its inputs. "
                 "Causal or group fairness conclusions require separate evidence.")
        limits = [
            "Effects depend on the reference row and can use combinations absent from the observed data.",
            "Causal and group fairness conclusions require separate evidence.",
        ]
        if not attribution["exact_shapley"]:
            limits.insert(1, "The estimated Monte Carlo half-width is a convergence heuristic. "
                             "Simultaneous confidence coverage is unverified.")
        return CaseExplanation(
            "verified_feature_effects", text, None, None,
            technical={
                "schema_version": "fitted-case-evidence-v1",
                "verification": "fitted_model_replayed",
                "model": self._provenance.copy(),
                "prediction": {**prediction.to_dict(), "probability": probability},
                "attribution": attribution,
                "data_quality_warnings": quality,
                "attribution_limitations": limits,
            },
            wording_source="deterministic",
        )
