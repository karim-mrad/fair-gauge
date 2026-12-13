"""Local case evidence for trained or imported binary scikit-learn models."""

from __future__ import annotations

from collections.abc import Collection
from copy import deepcopy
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
from .explainability import CaseExplanation, DecisionTrace, _describe_decision, _LocalBackground, _number
from .io.model_loader import load_trusted_model
from .io.validation import _label_key, _native


_SUPPORTED = (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
_PROBABILITY_TOLERANCE = 1e-12
DEFAULT_BACKGROUND_SIZE = 16
LARGE_BACKGROUND_SIZE = 32
BACKGROUND_SOURCES = {
    "training_background": "training rows",
    "audit_background": "retained audit rows",
    "group_background": "rows from the selected audit group",
    "selected_background": "selected audit rows",
    "supplied_background": "supplied rows",
    "supplied_reference": "supplied reference row",
}


def sample_background(pool: pd.DataFrame, *, size: int, seed: int) -> pd.DataFrame:
    if type(size) is not int or size < 1 or type(seed) is not int:
        raise ValueError("Background selection requires a positive row count and an integer seed.")
    if pool.empty:
        raise ValueError("Background selection requires at least one candidate row.")
    # Order by values, not by the CSV index, before drawing real rows without replacement.
    hashes = pd.util.hash_pandas_object(pool, index=False).to_numpy()
    order = np.argsort(hashes, kind="stable")
    rng = np.random.default_rng(seed % (2**32))
    sample = np.sort(rng.choice(len(order), size=min(size, len(order)), replace=False))
    return pool.iloc[order[sample]].copy(deep=True)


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


def _background_evidence(
    reference: pd.DataFrame, *, source: str, pool_rows: int, seed: int | None,
) -> dict:
    return {
        "source": source,
        "rows": len(reference),
        "source_row_ids": [_reference_value(row_id) for row_id in reference.index],
        "pool_rows": pool_rows,
        "sampling": "supplied" if seed is None else "seeded_random",
        "seed": seed,
        "sha1": joblib.hash(reference.reset_index(drop=True), hash_name="sha1"),
    }


class FittedModelExplainer:
    """Score named evaluation rows and replay a selected prediction from that run."""

    def __init__(
        self, estimator, evaluation_features: pd.DataFrame, *, positive_label: object,
        reference: pd.DataFrame | None = None, cutoff: float | None = None,
        limits: AttributionLimits | None = None, _artifact_sha256: str | None = None,
        background_pool: pd.DataFrame | None = None,
        background_size: int = DEFAULT_BACKGROUND_SIZE, background_seed: int = 42,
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
        for frame in (reference, background_pool):
            if frame is not None and (frame.empty or list(frame.columns) != columns):
                raise ValueError("Supply nonempty background rows with the same ordered model features.")
        if reference is not None and background_pool is not None:
            raise ValueError("Choose either fixed background rows or a pool to sample from.")

        if limits is not None and not isinstance(limits, AttributionLimits):
            raise TypeError("Explanation limits must be an AttributionLimits instance.")
        self._limits = AttributionLimits() if limits is None else limits
        self._use_large_sample_budget = limits is None and background_size == LARGE_BACKGROUND_SIZE
        self._fitted_width = int(classifier.n_features_in_)
        trees = getattr(classifier, "estimators_", (classifier,) if isinstance(classifier, DecisionTreeClassifier) else ())
        self._tree_work = sum(tree.get_depth() + 1 for tree in trees)
        self._estimator = estimator
        self._features = evaluation_features.copy(deep=True)
        self._background_size = background_size
        self._background_seed = background_seed
        if reference is None:
            pool = self._features if background_pool is None else background_pool
            self._reference = sample_background(pool, size=background_size, seed=background_seed)
            reference_kind = "audit_background" if background_pool is None else "training_background"
        else:
            pool = reference
            self._reference = reference.copy(deep=True)
            reference_kind = "supplied_reference" if len(reference) == 1 else "supplied_background"
        self._background = _background_evidence(
            self._reference, source=reference_kind, pool_rows=len(pool),
            seed=background_seed % (2**32) if reference is None else None,
        )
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
                (self._estimator_state, self._features, self._reference, reference_kind,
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
        self._baseline = float(self._probabilities(self._reference).mean())

    @classmethod
    def from_skops(
        cls, path: str | Path, evaluation_features: pd.DataFrame, *, positive_label: object,
        reference: pd.DataFrame | None = None, cutoff: float | None = None,
        trusted_types: Collection[str] = (), limits: AttributionLimits | None = None,
        background_size: int = DEFAULT_BACKGROUND_SIZE, background_seed: int = 42,
    ) -> FittedModelExplainer:
        """Load a trusted local artifact with explicit review of additional skops types."""
        estimator, digest = load_trusted_model(path, trusted_types=trusted_types)
        return cls(
            estimator, evaluation_features, positive_label=positive_label, reference=reference,
            cutoff=cutoff, limits=limits, _artifact_sha256=digest,
            background_size=background_size, background_seed=background_seed,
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
            "explanation_background": deepcopy(self._background),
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

    def _local_reference(self, request: _LocalBackground) -> tuple[pd.DataFrame, dict]:
        pool = self._features.loc[list(request.row_ids)]
        if request.group is None:
            return pool, _background_evidence(pool, source="selected_background", pool_rows=len(pool), seed=None)
        reference = sample_background(pool, size=self._background_size, seed=self._background_seed).sort_index()
        evidence = _background_evidence(
            reference, source="group_background", pool_rows=len(pool), seed=self._background_seed % (2**32),
        )
        evidence["group"] = {name: _reference_value(value) for name, value in request.group.items()}
        return reference, evidence

    def _attribution(
        self, case: pd.DataFrame, probability: float, *, reference: pd.DataFrame, baseline: float, background: dict,
    ) -> dict:
        start = perf_counter_ns()
        inputs = pd.concat([reference, case], ignore_index=True)
        limits = self._limits
        if (self._use_large_sample_budget and len(reference) == LARGE_BACKGROUND_SIZE
                and background["sampling"] == "seeded_random"):
            limits = replace(limits, max_exact_work=3_000_000)
        effects, budget, convergence = probability_effects(
            inputs, self._probabilities, baseline=baseline, probability=probability,
            fitted_width=self._fitted_width, tree_work=self._tree_work, limits=limits,
        )
        exact = convergence["status"] == "exact"
        reconstructed = fsum((baseline, *effects))
        if not _same_probability(reconstructed, probability):
            raise ValueError("The feature effects did not reconstruct the positive-class probability.")
        ranked = sorted(zip(inputs.columns, map(float, effects)), key=lambda term: -abs(term[1]))
        return {
            "method": "reference_subset_shapley" if exact else "reference_permutation_shapley",
            "units": "probability",
            "reference": background["source"],
            "background": deepcopy(background),
            "reference_input": ({
                "row_id": _case_id(reference.index[0]),
                "values": {name: _reference_value(reference[name].iat[0]) for name in inputs.columns},
            } if background["source"] == "supplied_reference" else {}),
            "baseline_probability": baseline,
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

    def _explain(
        self, prediction: DecisionTrace, *, case_id: object, source: dict | None,
        background: _LocalBackground | None = None,
    ) -> CaseExplanation:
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
            if background is None:
                reference, details, baseline = self._reference, self._background, self._baseline
            else:
                reference, details = self._local_reference(background)
                baseline = float(self._probabilities(reference).mean())
            attribution = self._attribution(case, probability, reference=reference, baseline=baseline, background=details)
        except AttributionBudgetError as error:
            return replace(decision, feature_evidence_reason="attribution_budget_limited",
                           feature_evidence_message=str(error))
        except (TypeError, ValueError, FloatingPointError):
            return replace(decision, feature_evidence_reason="evidence_verification_failed",
                           feature_evidence_message="The fitted model could not verify the feature effects for this case.")

        missing = (case.isna().any() | reference.isna().any())
        quality = [{"code": "missing_input", "feature": name} for name in missing.index[missing]]
        source_name = details["source"]
        reference_label = BACKGROUND_SOURCES[source_name]
        effects = []
        for term in attribution["ranked_features"][:3]:
            if term["contribution"] == 0:
                continue
            name = term["feature"].replace("_", " ").strip() or term["feature"]
            direction = "up" if term["contribution"] > 0 else "down"
            magnitude = term["magnitude"] * 100
            amount = f"{magnitude:.3g}" if magnitude >= 0.01 else "less than 0.01"
            effects.append(f"{name} ({direction} {amount} percentage points)")
        reference_id = attribution["reference_input"].get("row_id")
        if source_name == "supplied_reference":
            label = f"the {reference_label}" + (f" (row {reference_id})" if reference_id is not None else "")
            baseline_text = f"The fitted probability for {label} is about {baseline:.2%}."
        else:
            if source_name == "group_background":
                group_name = ", ".join(f"{name} = {value}" for name, value in details["group"].items())
                reference_label = f"rows from {group_name}"
            baseline_text = (f"The average fitted probability across the background "
                             f"({len(reference):,} {reference_label}) is about {baseline:.2%}.")
        text = f"{decision.text}\n\n{baseline_text}"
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
            "Effects depend on the background rows and can use combinations absent from the observed data.",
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
