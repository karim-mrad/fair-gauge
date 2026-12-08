"""Check local prediction evidence against direct model scores and exact Shapley values."""

from dataclasses import asdict
from itertools import product
from math import comb, fsum

import numpy as np
import pandas as pd

from fair_gauge.config import AuditConfig
from fair_gauge.explainability import explain_case
from fair_gauge.fitted_explainability import FittedModelExplainer
from fair_gauge.workflows import CLASSIFIERS, audit_csv

from experiments.metric_validation import SEED, close, require

CASE_COUNT = 8
SIGN_TOLERANCE = 1e-8


def without_timing(explanation):
    """Return the explanation as a dict without its run time, which changes on every call."""
    data = asdict(explanation)
    computation = ((data.get("technical") or {}).get("attribution") or {}).get("computation") or {}
    computation.pop("runtime_ms", None)
    return data


def positive_index(estimator, positive_label):
    return list(estimator.classes_).index(positive_label)


def exact_shapley(estimator, reference, case, positive_label):
    """Enumerate all subsets for a fixed single-row reference."""
    columns = reference.columns.to_list()
    count = len(columns)
    masks = range(1 << count)
    hybrids = pd.DataFrame({
        name: [case[name].iat[0] if mask & (1 << j) else reference[name].iat[0] for mask in masks]
        for j, name in enumerate(columns)
    })
    scores = estimator.predict_proba(hybrids)[:, positive_index(estimator, positive_label)]
    effects = {}
    for j, name in enumerate(columns):
        bit = 1 << j
        effects[name] = fsum(
            (scores[mask | bit] - scores[mask]) / (count * comb(count - 1, mask.bit_count()))
            for mask in masks if not mask & bit
        )
    return float(scores[0]), float(scores[-1]), effects


def sampled_ids(index, count=CASE_COUNT):
    """Choose fixed, evenly spaced rows independently of predictions and outcomes."""
    return [index[i] for i in np.linspace(0, len(index) - 1, min(count, len(index)), dtype=int)]


def checked_explanations(provider, ids, explain, *, positive_label, compare_exact, label):
    estimator, reference = provider._estimator, provider._reference
    class_index = positive_index(estimator, positive_label)
    direct_baseline = float(estimator.predict_proba(reference)[0, class_index])
    errors, reconstruction, disagreements = [], [], 0
    top_matches, compared_signs, plain_statements = 0, 0, 0
    repeat_checks = 0
    possibilities = provider.evaluation_rows
    for index in ids:
        case = provider._features.loc[[index]]
        explanation = explain(index)
        context = f"{label} sampled case"
        require(explanation.level == "verified_feature_effects", f"{context} lacked replayed evidence")
        technical = explanation.technical_view
        require(technical["verification"] == "fitted_model_replayed", f"{context} verification flag")
        attribution = technical["attribution"]
        prediction = technical["prediction"]
        terms = attribution["ranked_features"]
        effects = {item["feature"]: item["contribution"] for item in terms}
        require(effects.keys() == set(case.columns) and len(terms) == len(case.columns), f"{context} features")
        # The core scores every subset when its budget allows, and otherwise samples
        # forward and reverse permutations until the estimates are stable.
        exact = attribution["exact_shapley"]
        method = "reference_subset_shapley" if exact else "reference_permutation_shapley"
        require(attribution["units"] == "probability" and attribution["method"] == method,
                f"{context} method and units")
        convergence = attribution["convergence"]
        require(exact == (convergence["status"] == "exact"), f"{context} exactness flag")
        require(attribution["permutations"] == (0 if exact else 2 * convergence["independent_pairs"])
                and (exact or attribution["permutations"] > 0), f"{context} permutation count")
        actual_probability = float(estimator.predict_proba(case)[0, class_index])
        recorded = possibilities.loc[index]
        close(attribution["baseline_probability"], direct_baseline, f"{context} reference probability")
        close(prediction["probability"], actual_probability, f"{context} model probability")
        close(recorded["y_score"], actual_probability, f"{context} recorded score")
        require(prediction["predicted_class"] == recorded["y_pred"], f"{context} recorded class")
        if provider._cutoff is not None:
            require(prediction["applied_cutoff"] == provider._cutoff and prediction["operator"] == ">="
                    and prediction["rule_matches_prediction"] is True
                    and prediction["predicted_class"] == int(actual_probability >= provider._cutoff),
                    f"{context} decision rule and class")
        rebuilt = fsum([direct_baseline, *effects.values()])
        residual = abs(rebuilt - actual_probability)
        close(rebuilt, actual_probability, f"{context} independent reconstruction")
        close(attribution["reconstructed_probability"], rebuilt, f"{context} reported reconstruction")
        close(attribution["probability_error"], residual, f"{context} reported residual")
        reconstruction.append(residual)

        magnitudes = [item["magnitude"] for item in terms]
        require(magnitudes == sorted(magnitudes, reverse=True), f"{context} feature order")
        for rank, item in enumerate(terms, 1):
            effect = effects[item["feature"]]
            expected_direction = "increases" if effect > 0 else "decreases" if effect < 0 else "neutral"
            require(item["rank"] == rank and item["magnitude"] == abs(effect)
                    and item["direction"] == expected_direction, f"{context} rank, magnitude or direction")
        for item in [term for term in terms if term["contribution"] != 0][:3]:
            # The plain view states each top effect as "<input> (up|down <amount> percentage points)".
            points = abs(effects[item["feature"]]) * 100
            amount = f"{points:.3g}" if points >= 0.01 else "less than 0.01"
            direction = "up" if effects[item["feature"]] > 0 else "down"
            name = item["feature"].replace("_", " ").strip() or item["feature"]
            sentence = f"{name} ({direction} {amount} percentage points)"
            require(sentence in explanation.text, f"{context} plain wording differs from technical evidence")
            plain_statements += 1

        if index == ids[0]:
            require(without_timing(explain(index)) == without_timing(explanation), f"{context} repeat changed the evidence")
            repeat_checks += 1
        if compare_exact:
            baseline, score, values = exact_shapley(estimator, reference, case, positive_label)
            close(baseline, direct_baseline, f"{context} subset reference score")
            close(score, actual_probability, f"{context} full-subset score")
            close(fsum([baseline, *values.values()]), score, f"{context} subset Shapley reconstruction")
            top_magnitude = max(map(abs, values.values()))
            top_matches += abs(values[terms[0]["feature"]]) >= top_magnitude - SIGN_TOLERANCE
            for name, expected in values.items():
                actual = effects[name]
                errors.append(abs(actual - expected))
                if exact:
                    close(actual, expected, f"{context} exact feature effect for {name}")
                if min(abs(expected), abs(actual)) > SIGN_TOLERANCE:
                    compared_signs += 1
                    disagreements += bool(np.signbit(expected) != np.signbit(actual))

    result = {
        "cases": len(ids),
        "features_per_case": len(reference.columns),
        "maximum_reconstruction_error": max(reconstruction),
        "plain_language_direction_statements_checked": plain_statements,
        "repeat_checks": repeat_checks,
    }
    if compare_exact:
        result["exact_subset_reference"] = {
            "feature_effects_compared": len(errors),
            "mean_absolute_probability_error": float(np.mean(errors)),
            "maximum_absolute_probability_error": max(errors),
            "top_feature_matches": int(top_matches),
            "signs_compared_above_tolerance": compared_signs,
            "sign_disagreements": disagreements,
        }
    return result


def fidelity_validation():
    training = pd.DataFrame(list(product(range(-2, 3), repeat=2)), columns=["first", "second"])
    training["constant"] = 3
    labels = ((training["first"] + 2 * training["second"] >= 1)
              | ((training["first"] < 0) & (training["second"] < 0))).astype(int)
    evaluation = pd.DataFrame(
        [[-1.5, -1.5, 3], [0.5, 1.5, 3], [1.5, -0.5, 3], [-0.5, 0.5, 3]],
        columns=training.columns, index=["a", "b", "c", "d"],
    )
    reference = training.iloc[[12]]
    results = {}
    for name, factory in CLASSIFIERS.items():
        model = factory(random_state=SEED).fit(training, labels)
        provider = FittedModelExplainer(model, evaluation, positive_label=1, reference=reference, cutoff=0.5)
        rows = provider.evaluation_rows

        def explain(index):
            return explain_case(rows.loc[index].to_dict(), provider.metadata, model=provider)

        results[name] = checked_explanations(
            provider, list(rows.index), explain, positive_label=1, compare_exact=True, label=name,
        )
        for index in rows.index:
            terms = explain(index).technical_view["attribution"]["ranked_features"]
            constant = next(term["contribution"] for term in terms if term["feature"] == "constant")
            close(constant, 0.0, f"{name} constant-feature negative control")

        row = rows.iloc[0].to_dict()
        altered = {**row, "y_score": (0.01 + row["y_score"]) / 2
                   if row["y_score"] < 0.5 else (0.99 + row["y_score"]) / 2}
        invalid_probability = explain_case(altered, provider.metadata, model=provider)
        require(invalid_probability.feature_evidence_reason == "prediction_mismatch"
                and "attribution" not in invalid_probability.technical_view,
                f"{name} accepted a score changed without flipping the label")
        wrong_run = {**provider.metadata, "model_provenance": {**provider.metadata["model_provenance"], "run_sha1": "changed"}}
        invalid_run = explain_case(row, wrong_run, model=provider)
        require(invalid_run.feature_evidence_reason == "model_provenance_mismatch"
                and "attribution" not in invalid_run.technical_view, f"{name} accepted foreign provenance")
        results[name]["constant_feature_checks"] = len(rows)
        results[name]["mismatch_controls_rejected"] = 2

    csv_run = audit_csv(
        pd.DataFrame({"group": ["A", "B"], "score": [0.50, 0.49]}),
        AuditConfig(["group"], score_column="score", score_scale="probability",
                    score_operator=">=", score_cutoff=0.5),
    )
    for index, expected_class in zip(csv_run.rows.index, [1, 0], strict=True):
        explanation = csv_run.explain(index)
        view = explanation.technical_view
        trace = view["decision_trace"]
        require(explanation.level == "decision_rule" and "attribution" not in view
                and trace["rule_matches_prediction"] and trace["predicted_class"] == expected_class,
                "CSV cutoff evidence disagrees with the inclusive rule")
    return {"three_feature_exact": results, "csv_cutoff_controls": 2}
