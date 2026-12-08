"""Fit research-only policy rules to cross-fitted scores and apply frozen rules."""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin

from experiments.phase4.study import TARGET
from .design import POSTPROCESSOR_GRID, SEED, TPR_CUTS
from .evaluation import support


class ScoreInput(ClassifierMixin, BaseEstimator):
    """Expose supplied positive scores as fitted estimator outputs for Fairlearn."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 1
        return self

    def predict_proba(self, X):
        positive = np.asarray(X, dtype=float).reshape(-1)
        return np.column_stack((1 - positive, positive))


def uniform_draws(case_ids, seed=SEED):
    def draw(case):
        raw = sha256(f"phase5-policy:{seed}:{case}".encode()).digest()
        return (int.from_bytes(raw[:8], "big") >> 11) / 2**53
    return np.array([draw(case) for case in case_ids])


def tpr_thresholds(score, y, groups, target, eligible):
    rules = {}
    for group in eligible:
        select = groups == group
        p, label = score[select], y[select]
        points = []
        for cutoff in TPR_CUTS:
            decision = p >= cutoff
            points.append((abs(float(decision[label == 1].mean()) - target),
                           -float((decision == label).mean()), abs(cutoff - .5), cutoff))
        rules[group] = min(points)[-1]
    return rules


@dataclass
class Policy:
    method: str = "global"
    cutoff: float = 0.5
    thresholds: dict = field(default_factory=dict)
    optimizer: object = None
    groups: tuple = ()
    seed: int = SEED

    @property
    def uses_race(self):
        return self.method in ("group_tpr", "threshold")

    def action(self, score, frame, vote):
        if self.method == "vote":
            return vote
        chance = (score >= self.cutoff).astype(float)
        if self.method == "group_tpr":
            cut = frame.race.map(self.thresholds).fillna(self.cutoff).to_numpy(float)
            chance = (score >= cut).astype(float)
        elif self.method == "threshold":
            group = frame.race.to_numpy()
            mask = np.isin(group, self.groups)
            if mask.any():
                chance[mask] = self.optimizer._pmf_predict(score[mask, None], sensitive_features=group[mask])[:, 1]
        return np.clip(chance, 0.0, 1.0)

    def document(self):
        details = {"method": self.method, "fallback_cutoff": self.cutoff, "uses_race_at_prediction": self.uses_race,
                   "uniform_draw_seed": self.seed, "fitted_groups": list(self.groups)}
        if self.method == "group_tpr":
            details["group_cutoffs"] = self.thresholds
        if self.method == "threshold":
            rules = self.optimizer.interpolated_thresholder_.interpolation_dict
            details["constraint"] = self.optimizer.constraints
            details["threshold_interpolations"] = {
                str(group): {name: str(value) if name.startswith("operation") else float(value)
                             for name, value in values.items()}
                for group, values in rules.items()
            }
        return details


@dataclass
class DecisionModel:
    score_model: object
    policy: Policy

    def predict(self, frame):
        score, vote = self.score_model.outputs(frame, need_action=self.policy.method == "vote")
        chance = self.policy.action(score, frame, vote)
        if ((chance > 0) & (chance < 1)).any():
            if not frame.index.is_unique:
                raise ValueError("Randomized policies require unique stable case IDs.")
            assignments = uniform_draws(frame.index, self.policy.seed) < chance
        else:
            assignments = chance == 1
        return score, assignments.astype(int), chance

    def rule_for(self, row, score, chance):
        result = {"policy": self.policy.method, "score": score, "positive_assignment_probability": chance}
        if self.policy.method == "global":
            result["cutoff"] = self.policy.cutoff
        if self.policy.uses_race:
            group = str(row.race.iat[0])
            result.update({"race": group, "group_rule_used": group in self.policy.groups})
            if self.policy.method == "group_tpr":
                result["cutoff"] = self.policy.thresholds.get(group, self.policy.cutoff)
            if self.policy.method == "threshold":
                if group in self.policy.groups:
                    result["threshold_interpolation"] = self.policy.document()["threshold_interpolations"][group]
                else:
                    result["cutoff"] = self.policy.cutoff
        if 0 < chance < 1:
            result["retained_uniform_draw"] = float(uniform_draws(row.index, self.policy.seed)[0])
        return result


def fit_policy(trial, score_model, policy_data=None, probability=None):
    if trial.method in ("eg", "grid"):
        return Policy("vote")
    if trial.method == "global":
        return Policy(cutoff=trial.parameter)
    if trial.method not in ("group_tpr", "threshold"):
        return Policy()
    y = policy_data[TARGET].to_numpy()
    race = policy_data.race.to_numpy()
    eligible = tuple(support(y, race))
    if len(eligible) < 2:
        raise ValueError("Group postprocessing requires at least two supported training groups.")
    if trial.method == "group_tpr":
        rules = tpr_thresholds(probability, y, race, trial.parameter, eligible)
        return Policy("group_tpr", thresholds=rules, groups=eligible)
    use = np.isin(race, eligible)
    constraint = "equalized_odds" if trial.constraint == "odds" else "true_positive_rate_parity"
    input_model = ScoreInput().fit(probability[use, None])
    optimizer = ThresholdOptimizer(estimator=input_model, constraints=constraint, objective="accuracy_score",
                                   grid_size=POSTPROCESSOR_GRID, prefit=True, predict_method="predict_proba", flip=False)
    optimizer.fit(probability[use, None], y[use], sensitive_features=race[use])
    return Policy("threshold", optimizer=optimizer, groups=eligible)
