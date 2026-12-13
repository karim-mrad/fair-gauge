"""Check local prediction evidence against direct model scores and exact Shapley values."""

from dataclasses import asdict
from itertools import product
from math import comb, fsum

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fair_gauge.config import AuditConfig
from fair_gauge.core.attribution import AttributionLimits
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
    """Independently enumerate every subset, averaging predictions over the background."""
    columns = reference.columns.to_list()
    count = len(columns)
    masks = range(1 << count)
    target = positive_index(estimator, positive_label)
    scores = [
        float(estimator.predict_proba(reference.assign(**{
            name: case[name].iat[0] for j, name in enumerate(columns) if mask & (1 << j)
        }))[:, target].mean())
        for mask in masks
    ]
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
    direct_baseline = float(estimator.predict_proba(reference)[:, class_index].mean())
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


def check_shap_background(shap, provider, cases, attributions):
    """Check the same positive-class predictor and seeded background in SHAP."""
    estimator, background = provider._estimator, provider._reference
    target = positive_index(estimator, 1)

    def predict(values):
        inputs = pd.DataFrame(values, columns=cases.columns)
        return estimator.predict_proba(inputs)[:, target]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    expected = shap.ExactExplainer(predict, masker)(cases, silent=True)
    baselines = np.array([item["baseline_probability"] for item in attributions])
    effects = pd.DataFrame([
        {term["feature"]: term["contribution"] for term in item["ranked_features"]}
        for item in attributions
    ], columns=cases.columns).to_numpy()
    np.testing.assert_allclose(baselines, expected.base_values, rtol=0, atol=1e-12, equal_nan=False)
    np.testing.assert_allclose(effects, expected.values, rtol=0, atol=1e-12, equal_nan=False)
    return {
        "cases": len(cases),
        "background_rows": len(background),
        "feature_effects_compared": effects.size,
        "maximum_absolute_baseline_error": float(np.max(np.abs(baselines - expected.base_values))),
        "maximum_absolute_effect_error": float(np.max(np.abs(effects - expected.values))),
    }


def background_validation(*, compare_shap=False):
    """Compare equal-size sets of real background representatives on fixed synthetic cases."""
    shap = None
    if compare_shap:
        try:
            import shap
        except ModuleNotFoundError as error:
            if error.name != "shap":
                raise
            raise RuntimeError("Install the optional shap package to use --compare-shap.") from error

    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(108, 4))
    values[:, 1] += .65 * values[:, 0]
    frame = pd.DataFrame(values, columns=["signal", "correlate", "interaction", "other"])
    pool, cases = frame.iloc[:96], frame.iloc[96:]
    labels = ((pool["signal"] * pool["interaction"] + .8 * pool["correlate"] + .4 * pool["other"]) > 0).astype(int)
    size = 16
    matrix = StandardScaler().fit_transform(pool)
    with threadpool_limits(limits=1):
        clusters = KMeans(n_clusters=size, random_state=SEED, n_init=10).fit(matrix)
    representatives = []
    for label, center in enumerate(clusters.cluster_centers_):
        members = np.flatnonzero(clusters.labels_ == label)
        nearest = members[np.argmin(np.square(matrix[members] - center).sum(axis=1))]
        # Repeated real rows give each cluster its empirical population weight.
        representatives.extend([nearest] * len(members))
    clustered = pool.iloc[representatives]

    def verify_case(provider, index):
        row = provider.evaluation_rows.loc[index]
        result = explain_case(row.to_dict(), provider.metadata, model=provider)
        require(result.level == "verified_feature_effects", "Background comparison lacked verified effects.")
        attribution = result.technical_view["attribution"]
        require(attribution["exact_shapley"], "The four-feature control must score all subsets.")
        baseline, score, effects = exact_shapley(provider._estimator, provider._reference, cases.loc[[index]], 1)
        close(attribution["baseline_probability"], baseline, "background mean")
        close(row["y_score"], score, "fixed case probability")
        terms = attribution["ranked_features"]
        errors = [abs(item["contribution"] - effects[item["feature"]]) for item in terms]
        for item in terms:
            close(item["contribution"], effects[item["feature"]], "exact background feature contribution")
        ranked = sorted(terms, key=lambda item: (-round(item["magnitude"], 12), item["feature"]))
        return [item["feature"] for item in ranked], max(errors), attribution

    results = {}
    for name, factory in CLASSIFIERS.items():
        fitted = factory(random_state=SEED).fit(pool, labels)
        random = FittedModelExplainer(fitted, cases, positive_label=1, background_pool=pool,
                                      background_size=size, background_seed=SEED)
        reversed_rows = FittedModelExplainer(fitted, cases.iloc[::-1], positive_label=1,
                                             background_pool=pool.iloc[::-1],
                                             background_size=size, background_seed=SEED)
        kmeans = FittedModelExplainer(fitted, cases, positive_label=1, reference=clustered,
                                     limits=AttributionLimits(max_exact_work=5_000_000))
        require(random.metadata["explanation_background"] == reversed_rows.metadata["explanation_background"],
                "Reordering rows changed the selected background.")
        top_changed = top_three_changed = 0
        maximum_error = 0.
        random_attributions = []
        for index in cases.index:
            random_rank, random_error, random_evidence = verify_case(random, index)
            kmeans_rank, kmeans_error, _ = verify_case(kmeans, index)
            reordered_rank, reordered_error, _ = verify_case(reversed_rows, index)
            random_attributions.append(random_evidence)
            require(reordered_rank == random_rank, "Reordering rows changed the feature ranking.")
            maximum_error = max(maximum_error, random_error, kmeans_error, reordered_error)
            top_changed += random_rank[0] != kmeans_rank[0]
            top_three_changed += set(random_rank[:3]) != set(kmeans_rank[:3])
        results[name] = {
            "cases": len(cases), "feature_effects_compared": len(cases) * len(cases.columns) * 3,
            "top_feature_changes": top_changed, "top_three_set_changes": top_three_changed,
            "maximum_absolute_effect_error": maximum_error,
        }
        if shap is not None:
            results[name]["shap_exact"] = check_shap_background(shap, random, cases, random_attributions)
    report = {"background_representatives": size, "candidate_rows": len(pool), "models": results}
    if shap is not None:
        report["shap_version"] = shap.__version__
    return report
