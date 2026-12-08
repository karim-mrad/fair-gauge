"""Logistic score models with fold-fitted feature transforms."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.phase4.study import Spec, TARGET, build_pipeline, recipe_columns


def _positive_score(estimator, transformed):
    classes = list(estimator.classes_)
    if 1 not in classes:
        return np.zeros(len(transformed))
    return np.asarray(estimator.predict_proba(transformed)[:, classes.index(1)], dtype=float)


@dataclass
class ScoreModel:
    features: list
    transform: object
    members: list
    weights: list
    randomized: bool = False
    native_votes: bool = False

    def outputs(self, frame, *, need_action=False):
        transformed = self.transform.transform(frame[self.features])
        probabilities = np.column_stack([_positive_score(member, transformed) for member in self.members])
        score = np.clip(probabilities @ np.asarray(self.weights), 0.0, 1.0)
        chance = None
        if need_action and self.native_votes:
            decisions = np.column_stack([member.predict(transformed) for member in self.members])
            chance = np.clip(decisions @ np.asarray(self.weights), 0.0, 1.0)
        return score, chance

    def probability(self, frame):
        return self.outputs(frame)[0]


def logistic_parts(data, recipe, used=None, **settings):
    features = recipe_columns(data, recipe) if used is None else used
    template = build_pipeline(Spec("logistic", recipe, settings), features, {"logistic": LogisticRegression})
    transform = template["inputs"].fit(data[features])
    return features, transform, template["classifier"], transform.transform(data[features])


def base_score(data):
    features, transform, estimator, x = logistic_parts(data, "all24")
    estimator.fit(x, data[TARGET])
    return ScoreModel(features, transform, [estimator], [1.0])
