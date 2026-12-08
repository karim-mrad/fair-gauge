"""Fit the bounded mitigation configurations within a training fold."""

from itertools import combinations

import numpy as np
from fairlearn.reductions import (
    DemographicParity, EqualizedOdds, ErrorRate, ExponentiatedGradient, GridSearch, TruePositiveRateParity,
)

from experiments.phase4.data import BASE
from experiments.phase4.study import TARGET, recipe_columns

from .design import EG_ITERATIONS, GRID_SIZE
from .evaluation import support, supported_rates
from .models import ScoreModel, logistic_parts


MOMENTS = {"dp": DemographicParity, "opportunity": TruePositiveRateParity, "odds": EqualizedOdds}


class ErrorRateWithControls(ErrorRate):
    """Use the same overall error objective with GridSearch's shared fit arguments."""

    def load_data(self, X, y, *, sensitive_features, control_features=None):
        super().load_data(X, y, sensitive_features=sensitive_features)


class _GridObjective:
    def default_objective(self):
        return ErrorRateWithControls()


class _GridDemographicParity(_GridObjective, DemographicParity):
    pass


class _GridTruePositiveRateParity(_GridObjective, TruePositiveRateParity):
    pass


class _GridEqualizedOdds(_GridObjective, EqualizedOdds):
    pass


GRID_MOMENTS = {"dp": _GridDemographicParity, "opportunity": _GridTruePositiveRateParity, "odds": _GridEqualizedOdds}


def reweigh(y, groups, eligible):
    """Independently reweigh group/outcome cells in the eligible subpopulation."""
    y, groups = np.asarray(y), np.asarray(groups)
    weights = np.ones(len(y), dtype=float)
    pool = np.isin(groups, eligible)
    if not pool.any():
        return weights
    for group in eligible:
        members = groups == group
        for outcome in (0, 1):
            cell = members & (y == outcome)
            if not cell.any():
                raise ValueError("A reweighing cell is empty.")
            weights[cell] = members.sum() * (pool & (y == outcome)).sum() / (pool.sum() * cell.sum())
    return weights


def frequency_weights(groups, eligible):
    """Temper the influence of large training groups without changing their label mix."""
    groups = np.asarray(groups)
    weights = np.ones(len(groups))
    for group in eligible:
        keep = groups == group
        weights[keep] = 1 / np.sqrt(keep.sum())
    pool = np.isin(groups, eligible)
    if pool.any():
        weights[pool] /= weights[pool].mean()
    return weights


def select_redundant(data, fitted, guided):
    fields = recipe_columns(data, "all24")
    numeric = data[fields].select_dtypes(include="number")
    ranks = numeric.corr(method="spearman").abs()
    pool = sorted({name for first, second in combinations(numeric, 2) if ranks.loc[first, second] >= .8
                   for name in (first, second) if name not in BASE})
    if not pool:
        return fields, {"dropped": None, "reason": "No eligible redundant numeric history field."}
    y = data[TARGET].to_numpy()
    target_associations = numeric[pool].corrwith(data[TARGET], method="spearman").abs().fillna(0)
    dropped = min(pool, key=lambda name: (target_associations[name], name))
    trace = {"pool": pool, "minimum_spearman": .8,
             "conventional_absolute_target_associations": target_associations.to_dict()}
    if guided:
        rates = supported_rates(y, fitted.probability(data) >= 0.5, data.race)
        if len(rates) >= 2:
            gaps = {metric: np.ptp([value[metric] for value in rates.values()]) for metric in ("tpr", "fpr")}
            metric = max(gaps, key=gaps.get)
            high = max(rates, key=lambda group: rates[group][metric])
            low = min(rates, key=lambda group: rates[group][metric])
            event = 1 if metric == "tpr" else 0
            transformed = fitted.transform.transform(data[fitted.features])
            encoder = fitted.transform.named_transformers_["numeric"]
            numerical_slice = fitted.transform.output_indices_["numeric"]
            terms = (transformed[:, numerical_slice] - transformed[:, numerical_slice].mean(axis=0))
            terms *= fitted.members[0].coef_[0, numerical_slice]
            group = data.race.to_numpy()
            difference = terms[(group == high) & (y == event)].mean(0) - terms[(group == low) & (y == event)].mean(0)
            log_odds = dict(zip(encoder.feature_names_in_, map(float, difference), strict=True))
            aligned = [name for name in pool if log_odds[name] > 0]
            if aligned:
                dropped = max(aligned, key=lambda name: (log_odds[name], name))
            trace.update({"guided_component": metric, "gap": float(gaps[metric]),
                          "high_rate_group": high, "low_rate_group": low,
                          "conditional_mean_log_odds_difference": {name: log_odds[name] for name in pool},
                          "used_conventional_fallback": not aligned})
    trace["dropped"] = dropped
    return [name for name in fields if name != dropped], trace


def _fit_reduction(trial, transform, features, estimator, values, y, groups, eligible):
    selected = np.isin(groups, eligible)
    if len(eligible) < 2:
        raise ValueError("A reduction requires at least two supported training groups.")
    moment = (GRID_MOMENTS if trial.method == "grid" else MOMENTS)[trial.constraint]
    constraints = moment(difference_bound=trial.parameter)
    fit_args = {
        "sensitive_features": np.where(selected, groups, "[below support]"),
        "control_features": np.where(selected, "comparison", "below support"),
    }
    if trial.method == "grid":
        reduction = GridSearch(estimator, constraints, grid_size=GRID_SIZE, grid_limit=2.0, constraint_weight=0.5)
        reduction.fit(values, y, **fit_args)
        best = int(reduction.best_idx_)
        return ScoreModel(features, transform, [reduction.predictors_[best]], [1.0], native_votes=True), {
            "constraint_groups": eligible, "candidates": len(reduction.predictors_),
            "chosen_index": best, "training_objective": list(map(float, reduction.objectives_)),
            "largest_moment_by_candidate": [float(value) for value in reduction.gammas_.max(axis=0)],
            "oracle_seconds": list(map(float, reduction.oracle_execution_times_)),
            "objective_adapter": "Overall ErrorRate accepts shared control_features without stratifying the objective.",
        }
    reduction = ExponentiatedGradient(estimator, constraints, eps=.02, max_iter=EG_ITERATIONS)
    reduction.fit(values, y, **fit_args)
    positive = reduction.weights_[reduction.weights_ > 0]
    weights = (positive / positive.sum()).tolist()
    return ScoreModel(features, transform, [reduction.predictors_.loc[index] for index in positive.index],
                      weights, randomized=len(weights) > 1, native_votes=True), {
        "constraint_groups": eligible, "active_members": len(weights), "weights": weights,
        "best_iteration": int(reduction.best_iter_), "iterations": int(reduction.last_iter_) + 1,
        "best_duality_gap": float(reduction.best_gap_), "oracle_calls": int(reduction.n_oracle_calls_),
        "iteration_cap_reached": int(reduction.last_iter_) + 1 >= EG_ITERATIONS,
        "oracle_seconds": list(map(float, reduction.oracle_execution_times_)),
    }


def fit_score(trial, data, benchmark):
    y, race = data[TARGET].to_numpy(), data.race.to_numpy()
    eligible = support(y, race)
    used, sample_weight, trace = None, None, {}
    if trial.method in ("conventional_drop", "guided_drop"):
        used, trace = select_redundant(data, benchmark, guided=trial.method == "guided_drop")
    elif trial.method == "reweigh":
        sample_weight = reweigh(y, race, eligible)
    elif trial.method == "group_weights":
        sample_weight = frequency_weights(race, eligible)
    if sample_weight is not None:
        trace = {"reweighted_races": eligible, "weight_minimum": float(sample_weight.min()),
                 "weight_maximum": float(sample_weight.max()), "mean_weight": float(sample_weight.mean())}
    settings = {"class_weight": "balanced"} if trial.method == "class_weights" else {}
    features, transform, estimator, values = logistic_parts(data, trial.recipe, used, **settings)
    if trial.method in ("grid", "eg"):
        return _fit_reduction(trial, transform, features, estimator, values, y, race, eligible)
    estimator.fit(values, y, sample_weight=sample_weight)
    return ScoreModel(features, transform, [estimator], [1.0]), trace
