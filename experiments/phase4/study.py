"""Fold-local preprocessing, scored trials, calibration and paired diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, matthews_corrcoef, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.core.attribution import AttributionLimits, probability_effects
from fair_gauge.core.fairness import equalized_odds_difference

from .data import BASE, CATEGORICAL


SEED = 42
THRESHOLDS = tuple(round(0.30 + 0.02 * i, 2) for i in range(21))
GROUP_MIN = 30
DENOMINATOR_MIN = 20
TARGET = "two_year_recid"


@dataclass(frozen=True)
class Spec:
    family: str
    features: str
    settings: dict = field(default_factory=dict)


def partitions(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    search, confirmation = train_test_split(
        data, test_size=0.30, stratify=data[TARGET], random_state=SEED,
    )
    search, confirmation = search.sort_index(), confirmation.sort_index()
    assignment = np.empty(len(search), int)
    for fold, (_, validation) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(search, search[TARGET])
    ):
        assignment[validation] = fold
    return search, confirmation, assignment


def recipe_columns(data, recipe):
    history = [name for name in data.columns if name not in (*BASE, "race", "sex", TARGET)]
    custody = [name for name in history if "jail" in name or "prison" in name or name == "screening_custody"]
    if recipe in ("six", "nonlinear_age", "interactions"):
        return list(BASE)
    if recipe == "timing":
        history = [name for name in history if name not in custody]
    elif recipe == "custody":
        history = custody
    elif recipe == "no_screening_custody":
        history.remove("screening_custody")
    elif recipe == "reduced_windows":
        dropped = {"prior_arrest_days_180d", "prior_arrest_days_730d", "prior_arrest_days_1825d",
                   "prior_filed_charge_days_730d"}
        history = [name for name in history if name not in dropped]
    return [*BASE, *history]


def _interactions(values):
    age, priors, juvenile = np.asarray(values).T
    return np.column_stack((age * priors, age * juvenile, priors * juvenile))


def estimators(dependency_root: Path) -> tuple[dict, dict]:
    for folder in ("aux", "xgboost", "lightgbm", "catboost", "interpret-core"):
        path = dependency_root / folder
        if path.is_dir():
            sys.path.insert(0, str(path.resolve()))
    available = {
        "logistic": LogisticRegression,
        "elastic_net": LogisticRegression,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "extra_trees": ExtraTreesClassifier,
        "hist_gradient": HistGradientBoostingClassifier,
        "svm": SVC,
    }
    unavailable = {}
    for family, module, cls in (
        ("xgboost", "xgboost", "XGBClassifier"),
        ("lightgbm", "lightgbm", "LGBMClassifier"),
        ("catboost", "catboost", "CatBoostClassifier"),
        ("ebm", "interpret.glassbox", "ExplainableBoostingClassifier"),
    ):
        try:
            available[family] = getattr(import_module(module), cls)
        except (ImportError, OSError, AttributeError) as error:
            unavailable[family] = str(error)
    return available, unavailable


DEFAULTS = {
    "logistic": {"C": 1.0, "max_iter": 500, "random_state": SEED},
    "elastic_net": {"C": 1.0, "l1_ratio": 0.5, "solver": "saga", "max_iter": 1500, "random_state": SEED},
    "decision_tree": {"max_depth": 4, "min_samples_leaf": 20, "random_state": SEED},
    "random_forest": {"n_estimators": 100, "max_depth": 7, "min_samples_leaf": 8, "n_jobs": 1, "random_state": SEED},
    "extra_trees": {"n_estimators": 100, "max_depth": 7, "min_samples_leaf": 8, "n_jobs": 1, "random_state": SEED},
    "hist_gradient": {"max_iter": 100, "max_leaf_nodes": 15, "learning_rate": 0.08, "early_stopping": True,
                      "validation_fraction": 0.15, "n_iter_no_change": 12, "random_state": SEED},
    "svm": {"C": 1.0, "probability": True, "cache_size": 128, "random_state": SEED},
    "xgboost": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.08, "n_jobs": 1,
                "random_state": SEED, "verbosity": 0},
    "lightgbm": {"n_estimators": 100, "num_leaves": 15, "learning_rate": 0.08, "n_jobs": 1,
                 "random_state": SEED, "verbosity": -1},
    "catboost": {"iterations": 100, "depth": 4, "learning_rate": 0.08, "thread_count": 1,
                 "random_seed": SEED, "verbose": False, "allow_writing_files": False},
    "ebm": {"max_rounds": 500, "interactions": 3, "outer_bags": 4, "n_jobs": 1, "random_state": SEED},
}


def build_pipeline(spec, columns, available):
    numeric = [name for name in columns if name not in CATEGORICAL]
    categorical = [name for name in columns if name in CATEGORICAL]
    steps = []
    if spec.features == "nonlinear_age":
        numeric.remove("age_at_screening")
        steps.append(("age_spline", make_pipeline(
            SimpleImputer(strategy="median"), SplineTransformer(n_knots=4, degree=3),
            StandardScaler(),
        ), ["age_at_screening"]))
    if spec.features == "log_history":
        history = [name for name in numeric if name not in BASE]
        numeric = [name for name in numeric if name in BASE]
        steps.append(("log_history", make_pipeline(
            SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler(),
        ), history))
    if spec.features == "interactions":
        steps.append(("products", make_pipeline(
            SimpleImputer(strategy="median"), FunctionTransformer(_interactions), StandardScaler(),
        ), ["age_at_screening", "priors_count", "juv_fel_count"]))
    steps.append(("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        encoder = (OneHotEncoder(sparse_output=False, min_frequency=10, handle_unknown="infrequent_if_exist")
                   if spec.features == "group_rare_categories" else
                   OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
        steps.append(("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), categorical))
    stages = [("inputs", ColumnTransformer(steps))]
    if spec.features == "lasso_select":
        stages.append(("selection", SelectFromModel(LogisticRegression(
            solver="liblinear", l1_ratio=1.0, C=0.15, max_iter=500, random_state=SEED), threshold=1e-6)))
    elif spec.features == "tree_select":
        stages.append(("selection", SelectFromModel(ExtraTreesClassifier(
            n_estimators=40, max_depth=5, n_jobs=1, random_state=SEED), threshold="median")))
    stages.append(("classifier", available[spec.family](**(DEFAULTS[spec.family] | spec.settings))))
    return Pipeline(stages)


class MemorySample:
    """Sample the process RSS during a fitted trial when psutil is available."""

    def __enter__(self):
        self.peak = None
        try:
            process = import_module("psutil").Process()
        except ImportError:
            return self
        self.finished = Event()
        self.peak = process.memory_info().rss

        def record():
            while not self.finished.wait(0.01):
                self.peak = max(self.peak, process.memory_info().rss)

        self.thread = Thread(target=record, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        if self.peak is not None:
            self.finished.set()
            self.thread.join()


def scores(model, frame):
    probability = np.asarray(model.predict_proba(frame), dtype=float)[:, list(model.classes_).index(1)]
    if not np.isfinite(probability).all() or not ((0 <= probability) & (probability <= 1)).all():
        raise ValueError("The model returned invalid positive-class probabilities.")
    return probability


def metrics(y, probability, cutoff=0.5):
    y = np.asarray(y)
    probability = np.asarray(probability, float)
    prediction = probability >= cutoff
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    precision, recall_curve, _ = precision_recall_curve(y, probability)
    bins = np.minimum((probability * 10).astype(int), 9)
    calibration = []
    for index in range(10):
        select = bins == index
        count = int(select.sum())
        calibration.append({
            "lower": index / 10, "upper": (index + 1) / 10, "count": count,
            "mean_probability": float(probability[select].mean()) if count else None,
            "observed_rate": float(y[select].mean()) if count else None,
        })
    return {
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (recall + specificity) / 2,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": recall,
        "specificity": specificity, "fpr": 1 - specificity, "fnr": 1 - recall,
        "f1": 2 * tp / (2 * tp + fp + fn), "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(auc(recall_curve, precision)), "average_precision": float(average_precision_score(y, probability)),
        "mcc": float(matthews_corrcoef(y, prediction)), "brier": float(np.mean((probability - y) ** 2)),
        "ece": sum(row["count"] * abs(row["observed_rate"] - row["mean_probability"])
                   for row in calibration if row["count"]) / len(y),
        "reliability": calibration, "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "cutoff": cutoff,
    }


def audit_predictions(frame, probability, cutoff, groups=("race", "sex")):
    audited = frame[[TARGET, *groups]].assign(phase4_probability=np.asarray(probability, float))
    config = AuditConfig(
        target_column=TARGET, sensitive_columns=list(groups),
        positive_label=1, negative_label=0, score_column="phase4_probability",
        score_scale="probability", score_cutoff=cutoff, score_operator=">=",
        min_group_size=GROUP_MIN, min_metric_denominator=DENOMINATOR_MIN,
        gap_interval_method="bonferroni_clopper_pearson", random_state=SEED,
    )
    return audit(audited, config, n_resamples=200)


def supported_eod(groups):
    supported = [
        group for group in groups
        if group.row_count >= GROUP_MIN and
        min(group.rates["tpr"].denominator, group.rates["fpr"].denominator) >= DENOMINATOR_MIN
    ]
    return equalized_odds_difference(supported).value if len(supported) > 1 else None


def audit_all_groups(data, probability, cutoff):
    breakdowns = {}
    for name, groups in (("race", ("race",)), ("sex", ("sex",)), ("race_by_sex", ("race", "sex"))):
        result = audit_predictions(data, probability, cutoff, groups)
        breakdowns[name] = {"audit": result.to_dict(), "supported_eod": supported_eod(result.by_group)}
    return breakdowns


def oof_trial(spec, train, assignment, available):
    columns = recipe_columns(train, spec.features)
    frame, y = train[columns], train[TARGET].to_numpy()
    probability = np.empty(len(train), float)
    timing, fold_sizes = [], []
    with MemorySample() as memory:
        for fold in range(5):
            kept = assignment != fold
            model = build_pipeline(spec, columns, available)
            start = perf_counter()
            model.fit(frame.iloc[kept], y[kept])
            fitted_time = perf_counter() - start
            start = perf_counter()
            probability[~kept] = scores(model, frame.iloc[~kept])
            timing.append({"fold": fold, "fit_seconds": fitted_time, "predict_seconds": perf_counter() - start})
            fold_sizes.append(int((~kept).sum()))
    race_result = audit_predictions(train, probability, 0.5, ("race",))
    return {
        "spec": asdict(spec), "metrics": metrics(y, probability), "probability": probability.tolist(),
        "folds": timing, "fold_validation_rows": fold_sizes, "peak_sampled_rss_bytes": memory.peak,
        "supported_race_eod_at_half": supported_eod(race_result.by_group),
    }


def fit_calibrator(method, probability, y):
    if method == "platt":
        return LogisticRegression(C=1000, max_iter=500).fit(
            logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1), y,
        )
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(probability, y)
    return None


def calibrate(method, model, probability):
    if method == "platt":
        return scores(model, logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1))
    if method == "isotonic":
        return np.asarray(model.predict(probability), float)
    return np.asarray(probability, float)


def crossfit_calibration(method, probability, y, assignment):
    if method == "raw":
        return probability
    result = np.empty(len(y))
    for fold in range(5):
        fit = assignment != fold
        result[~fit] = calibrate(method, fit_calibrator(method, probability[fit], y[fit]), probability[~fit])
    return result


def rank_effects(model, reference, frame):
    """Measure evidence against a fitted research pipeline with the shared solver."""
    baseline = float(scores(model, reference)[0])
    columns = frame.columns.tolist()
    width = model[:-1].transform(reference).shape[1]
    estimator = model.named_steps["classifier"]
    tree_work = int(sum(tree.tree_.max_depth + 1 for tree in getattr(estimator, "estimators_", ())
                        if hasattr(tree, "tree_")))
    records = []
    for index in frame.index:
        case = frame.loc[[index]]
        start = perf_counter()
        p = float(scores(model, case)[0])
        effects, budget, convergence = probability_effects(
            pd.concat([reference, case], ignore_index=True), lambda values: scores(model, values),
            baseline=baseline, probability=p, fitted_width=width, tree_work=tree_work,
            limits=AttributionLimits(),
        )
        reconstructed = baseline + float(effects.sum())
        if abs(reconstructed - p) > 1e-12:
            raise ValueError("A research attribution failed fitted reconstruction.")
        records.append({
            "case_id": index, "contribution": dict(zip(columns, map(float, effects), strict=True)),
            "baseline": baseline, "probability": p, "status": convergence["status"],
            "scored_rows": budget["scored_rows"], "seconds": perf_counter() - start,
        })
    return records
