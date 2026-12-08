"""Use FairGauge for decision audits and report the underlying score separately."""

import numpy as np
from sklearn.metrics import confusion_matrix, matthews_corrcoef

from experiments.phase4.study import DENOMINATOR_MIN, GROUP_MIN, TARGET, metrics
from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from .design import SEED


GROUPINGS = {"race": ["race"], "sex": ["sex"], "race_by_sex": ["race", "sex"]}


def support(y, groups):
    labels = np.asarray(y)
    groups = np.asarray(groups)
    return [
        str(group) for group in np.unique(groups)
        if (keep := groups == group).sum() >= GROUP_MIN and
        min(np.count_nonzero(labels[keep] == 0), np.count_nonzero(labels[keep] == 1)) >= DENOMINATOR_MIN
    ]


def supported_rates(y, assignment, groups):
    """Return outcome-conditional assignment rates for groups with fixed support."""
    labels, assignment, groups = np.asarray(y), np.asarray(assignment), np.asarray(groups)
    return {
        group: {"tpr": float(assignment[(labels == 1) & (groups == group)].mean()),
                "fpr": float(assignment[(labels == 0) & (groups == group)].mean())}
        for group in support(labels, groups)
    }


def selection_metrics(y, decisions, race):
    y, decisions = np.asarray(y), np.asarray(decisions)
    rates = supported_rates(y, decisions, race)
    gaps = {name: float(np.ptp([group[name] for group in rates.values()])) for name in ("tpr", "fpr")} \
        if len(rates) >= 2 else {"tpr": None, "fpr": None}
    equalized_odds = max(gaps.values()) if gaps["tpr"] is not None else None
    return {
        "accuracy": float((y == decisions).mean()),
        "balanced_accuracy": float(((decisions[y == 1] == 1).mean() + (decisions[y == 0] == 0).mean()) / 2),
        "positive_assignment_rate": float(decisions.mean()),
        "supported_race_eod": equalized_odds, "supported_tpr_gap": gaps["tpr"], "supported_fpr_gap": gaps["fpr"],
        "supported_race_groups": list(rates),
    }


def calibration(y, probability):
    y, p = np.asarray(y), np.asarray(probability, dtype=float)
    assigned = np.minimum((p * 10).astype(int), 9)
    rows = []
    for index in range(10):
        mask = assigned == index
        if mask.any():
            rows.append({"lower": index / 10, "upper": (index + 1) / 10, "rows": int(mask.sum()),
                         "mean_score": float(p[mask].mean()), "observed_rate": float(y[mask].mean())})
    return {
        "rows": len(y), "mean_score": float(p.mean()), "observed_positive_rate": float(y.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": sum(row["rows"] * abs(row["mean_score"] - row["observed_rate"]) for row in rows) / len(y),
        "bins": rows,
    }


def predictive(y, probability, decisions):
    y, decisions = np.asarray(y), np.asarray(decisions)
    score_results = metrics(y, probability)
    tn, fp, fn, tp = map(int, confusion_matrix(y, decisions, labels=(0, 1)).ravel())
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (recall + specificity) / 2,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": recall,
        "specificity": specificity, "fpr": 1 - specificity, "fnr": 1 - recall,
        "f1": 2 * tp / (2 * tp + fp + fn), "mcc": float(matthews_corrcoef(y, decisions)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        **{key: score_results[key] for key in ("roc_auc", "pr_auc", "average_precision", "brier", "ece", "reliability")},
    }


def evaluate(data, probability, decisions, action_probability):
    y = data[TARGET].to_numpy()
    rows = data[[TARGET, "race", "sex"]].assign(phase5_decision=decisions, phase5_score=probability)
    group_reports = {}
    for name, columns in GROUPINGS.items():
        config = AuditConfig(
            columns, target_column=TARGET, prediction_column="phase5_decision", score_column="phase5_score",
            positive_label=1, negative_label=0, score_scale="probability", random_state=SEED,
            min_group_size=GROUP_MIN, min_metric_denominator=DENOMINATOR_MIN,
            gap_interval_method="bonferroni_clopper_pearson",
        )
        result = audit(rows, config, n_resamples=200)
        grouped = []
        for key, subset in rows.groupby(columns, observed=True, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            grouped.append({
                "group_values": dict(zip(columns, key, strict=True)),
                **calibration(subset[TARGET], subset.phase5_score),
            })
        group_reports[name] = {"decision_audit": result.to_dict(), "score_calibration": grouped}
    return {
        "predictive": predictive(y, probability, decisions),
        "comparison": selection_metrics(y, decisions, data.race),
        "expected_supported_race_gap": selection_metrics(y, action_probability, data.race)["supported_race_eod"],
        "group_reports": group_reports,
    }
