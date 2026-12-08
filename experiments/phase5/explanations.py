"""Budgeted probability-scale explanations for comparable fitted scores."""

from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fair_gauge.core.attribution import AttributionLimits, probability_effects

from .design import SEED, XAI_CASES, XAI_PERMUTATIONS


def sampled_positions(rows):
    return sorted(np.random.default_rng(SEED + 360).choice(rows, min(rows, XAI_CASES), replace=False))


def local_score(model, reference, case, saved_probability):
    fields = model.features
    reference = reference[fields]
    pair = pd.concat([reference, case[fields]], ignore_index=True)
    start = perf_counter()
    baseline, reproduced = map(float, model.probability(pair))
    if abs(reproduced - saved_probability) > 1e-12:
        raise ValueError("Attribution score differs from the out-of-fold prediction.")
    effects, budget, status = probability_effects(
        pair, model.probability, baseline=baseline, probability=reproduced,
        fitted_width=model.transform.transform(reference).shape[1], tree_work=0,
        limits=AttributionLimits(max_permutations=XAI_PERMUTATIONS, max_score_evaluations=2048),
    )
    error = abs(baseline + float(effects.sum()) - reproduced)
    if error > 1e-12:
        raise ValueError("Probability attribution failed numerical reconstruction.")
    return {
        "case_id": str(case.index[0]), "reference_id": str(reference.index[0]),
        "score": reproduced, "baseline_score": baseline, "reconstruction_error": error,
        "contributions": dict(zip(fields, map(float, effects), strict=True)), "solver": status,
        "scored_rows": budget["scored_rows"], "seconds": perf_counter() - start,
    }


def summarize_explanations(records, columns=None):
    terms = pd.DataFrame([record["contributions"] for record in records])
    if columns is not None:
        terms = terms.reindex(columns=columns)
    means = terms.abs().fillna(0).mean().sort_values(ascending=False)
    complete = means.rank()
    rng = np.random.default_rng(SEED + 361)
    leaders, correlations = Counter(), []
    for _ in range(32):
        partial = terms.iloc[rng.choice(len(terms), max(2, len(terms) // 2), replace=False)]
        partial_means = partial.abs().fillna(0).mean()
        leaders.update([partial_means.idxmax()])
        correlation = spearmanr(complete, partial_means.rank().reindex(complete.index)).statistic
        if np.isfinite(correlation):
            correlations.append(float(correlation))
    by_group = []
    if "race" in records[0]:
        groups = pd.Series([record["race"] for record in records])
        for group in sorted(groups.unique()):
            selected = terms.loc[groups == group]
            by_group.append({"race": group, "rows": len(selected),
                             "mean_absolute_effect": selected.abs().fillna(0).mean().to_dict()})
    return {
        "rows": len(records), "scale": "positive-class score probability points",
        "mean_absolute_effect": means.to_dict(), "stability_resamples": 32,
        "rank_correlation_min": min(correlations, default=None),
        "rank_correlation_median": float(np.median(correlations)) if correlations else None,
        "leading_feature_counts": dict(leaders), "race_groups": by_group,
        "maximum_reconstruction_error": max(record["reconstruction_error"] for record in records),
        "approximation_status_counts": dict(Counter(record["solver"]["status"] for record in records)),
        "median_seconds": float(np.median([record["seconds"] for record in records])),
    }
