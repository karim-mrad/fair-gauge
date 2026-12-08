"""Establish the matched outer-fold fairness baseline before intervention."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference, equal_opportunity_difference
from sklearn.metrics import balanced_accuracy_score
from sklearn.linear_model import LogisticRegression

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import save_json
from experiments.phase4.study import TARGET, MemorySample, recipe_columns
from .design import OUTER_FOLDS
from .evaluation import evaluate, supported_rates
from .explanations import local_score, sampled_positions, summarize_explanations
from .models import base_score, logistic_parts


def baseline_model_path(out, fold):
    return Path(out) / "folds" / f"{fold}" / "baseline.joblib"


def dump_model(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pending", delete=False) as buffer:
        staged = Path(buffer.name)
    try:
        joblib.dump(model, staged, compress=3)
        if path.exists():
            if digest(staged) != digest(path):
                raise ValueError(f"The unreceipted checkpoint differs from the refitted pipeline at {path.name}.")
        else:
            staged.rename(path)
    finally:
        staged.unlink(missing_ok=True)


def baseline(out, data, outer):
    path = out / "01-baseline-fairness.json"
    if path.is_file():
        return read_json(path)
    y = data[TARGET].to_numpy()
    probabilities = np.empty(len(data))
    proxy_scores = {"race": np.empty(len(data), dtype=object), "sex": np.empty(len(data), dtype=object)}
    sampled = sampled_positions(len(data))
    explanations, folds = [], []
    for fold in range(OUTER_FOLDS):
        train, test = data.iloc[outer != fold], data.iloc[outer == fold]
        model_path = baseline_model_path(out, fold)
        receipt = model_path.with_suffix(".json")
        if receipt.is_file():
            proof = read_json(receipt)
            if proof["sha256"] != digest(model_path):
                raise ValueError("A baseline fold checkpoint changed.")
            model = joblib.load(model_path)
        else:
            start = perf_counter()
            with MemorySample() as memory:
                model = base_score(train)
            fit_seconds = perf_counter() - start
            dump_model(model_path, model)
            proof = {"sha256": digest(model_path), "fit_seconds": fit_seconds, "peak_process_rss_bytes": memory.peak}
            save_json(receipt, proof)
        start = perf_counter()
        p = model.probability(test)
        probabilities[outer == fold] = p
        prediction_seconds = perf_counter() - start
        folds.append({**proof, "fold": fold, "rows": len(test), "batch_prediction_seconds": prediction_seconds})
        reference = train.iloc[[0]]
        for pos in (pos for pos in sampled if outer[pos] == fold):
            row = data.iloc[[pos]]
            record = local_score(model, reference, row, float(probabilities[pos]))
            explanations.append({**record, "race": str(row.race.iat[0]), "fold": fold})
        x, z = model.transform.transform(train[model.features]), model.transform.transform(test[model.features])
        for attr in ("race", "sex"):
            probe = LogisticRegression(class_weight="balanced", max_iter=500).fit(x, train[attr])
            proxy_scores[attr][outer == fold] = probe.predict(z)
    decisions = (probabilities >= 0.5).astype(int)
    results = evaluate(data, probabilities, decisions, decisions)
    audit_race = {row["metric"]: row["value"] for row in results["group_reports"]["race"]["decision_audit"]["disparities"]}
    args = {"sensitive_features": data.race}
    reference = {
        "demographic_parity_difference": demographic_parity_difference(y, decisions, **args),
        "equalized_odds_difference": equalized_odds_difference(y, decisions, **args, agg="worst_case"),
        "equal_opportunity_difference": equal_opportunity_difference(y, decisions, **args),
    }
    for name, expected in reference.items():
        if not np.isclose(audit_race[name], expected, atol=1e-12, rtol=0):
            raise ValueError(f"FairGauge and Fairlearn disagreed on {name}.")
    rates = supported_rates(y, decisions, data.race)
    tails = {
        metric: {"lowest": min(rates, key=lambda name: rates[name][metric]),
                 "highest": max(rates, key=lambda name: rates[name][metric])}
        for metric in ("tpr", "fpr")
    }
    numeric = data[recipe_columns(data, "all24")].select_dtypes(include="number")
    association = numeric.corr(method="spearman").abs()
    mask = np.triu(np.ones(association.shape, dtype=bool), k=1) & (association.to_numpy() >= .8)
    redundant = [{"first": str(association.index[i]), "second": str(association.columns[j]),
                  "absolute_spearman": float(association.iat[i, j])} for i, j in np.argwhere(mask)]
    output = {
        **results, "rows": len(data), "fold_resources": folds, "fairlearn_agreement": reference,
        "supported_rate_extremes": tails, "supported_race_rates": rates, "correlated_predictors": redundant,
        "high_confidence_errors": {"fp_score_at_least_0_75": int(((y == 0) & (probabilities >= .75)).sum()),
                                   "fn_score_at_most_0_25": int(((y == 1) & (probabilities <= .25)).sum())},
        "score_proxies": {attr: {"balanced_accuracy": float(balanced_accuracy_score(data[attr], prediction)),
                                 "chance_balanced_accuracy": 1 / data[attr].nunique(),
                                 "scope": "Auxiliary group prediction from the 24 input features, out of fold."}
                          for attr, prediction in proxy_scores.items()},
        "explanations": summarize_explanations(explanations), "explanation_examples": explanations,
    }
    save_json(out / "baseline-predictions.json", {"case_ids": data.index.tolist(), "probability": probabilities.tolist(),
                                                   "decision": decisions.tolist()})
    save_json(path, output)
    return output
