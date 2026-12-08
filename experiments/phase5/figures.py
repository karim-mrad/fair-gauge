"""Render the Phase 5 statistical figures with a noninteractive backend."""

import matplotlib
import numpy as np

from experiments.phase2.common import save_json
from experiments.phase4.reporting import pareto_front

matplotlib.use("Agg")
from matplotlib import pyplot as plt


BLUE, ORANGE, GREEN = "#24577f", "#b74a32", "#237563"
GAPS = {
    "demographic_parity_difference": "Demographic parity", "equal_opportunity_difference": "Equal opportunity",
    "equalized_odds_difference": "Equalized odds", "predictive_parity_difference": "Predictive parity",
    "accuracy_difference": "Accuracy",
}


def _save(out, name, figure):
    figure.savefig(out / f"{name}.png", dpi=165)
    plt.close(figure)


def _race_audit(record):
    return record["group_reports"]["race"]["decision_audit"]


def _frontier(out, fixed, selected):
    points = [
        {"candidate": name, "accuracy": record["predictive"]["accuracy"],
         "supported_race_eod": record["comparison"]["supported_race_eod"]}
        for name, record in fixed.items() if "predictive" in record and record["comparison"]["supported_race_eod"] is not None
    ]
    front = pareto_front(points)
    save_json(out / "pareto-frontier.json", {"scope": "Descriptive outer-fold fixed configurations",
                                             "points": points, "non_dominated": front})
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.scatter([100 * row["supported_race_eod"] for row in points], [100 * row["accuracy"] for row in points],
               color=BLUE, alpha=.6, label="Fixed configurations")
    ax.plot([100 * row["supported_race_eod"] for row in front], [100 * row["accuracy"] for row in front],
            "o-", color=GREEN, label="Fixed-configuration frontier")
    for key, marker, label, colour in (("unmitigated", "*", "Unmitigated baseline", ORANGE),
                                      ("budget_C", "D", "Nested 1 pp procedure", "#82265b"),
                                      ("budget_D", "s", "Nested 2 pp procedure", "#000000")):
        record = selected[key]
        ax.scatter(100 * record["comparison"]["supported_race_eod"], 100 * record["predictive"]["accuracy"],
                   marker=marker, color=colour, s=92, label=label, zorder=5)
    ax.set(xlabel="Supported race equalized-odds gap (pp)", ylabel="Accuracy (%)",
           title="Accuracy and race disparity on the Phase 5 outer folds")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    _save(out, "accuracy-fairness-pareto", fig)


def _disparities(out, baseline, candidate):
    rows = [(label, key) for key, label in GAPS.items()] + [("Supported race equalized odds", "supported")]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for offset, colour, label, record in ((-.18, BLUE, "Baseline", baseline), (.18, GREEN, "Nested 2 pp procedure", candidate)):
        values = {item["metric"]: item["value"] for item in _race_audit(record)["disparities"]}
        values["supported"] = record["comparison"]["supported_race_eod"]
        ax.barh(np.arange(len(rows)) + offset, [100 * (values[key] or 0) for _, key in rows],
                height=.34, color=colour, label=label)
        for index, (_, key) in enumerate(rows):
            if values[key] is None:
                ax.text(.8, index + offset, "Undefined", va="center", fontsize=8)
    ax.set(yticks=np.arange(len(rows)), yticklabels=[name for name, _ in rows],
           xlabel="Gap (percentage points)", title="All-race disparities and supported-group sensitivity")
    ax.invert_yaxis()
    ax.legend()
    _save(out, "before-after-disparities", fig)


def _errors(out, baseline, candidate):
    zero = {row["group_values"]["race"]: row for row in _race_audit(baseline)["by_group"]}
    after = {row["group_values"]["race"]: row for row in _race_audit(candidate)["by_group"]}
    eligible = set(baseline["comparison"]["supported_race_groups"])
    names = sorted(zero)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, name, label in zip(axes, ("fpr", "fnr"), ("False positive rate", "False negative rate"), strict=True):
        for offset, source, color, desc in ((-.16, zero, BLUE, "Baseline"), (.16, after, GREEN, "Nested 2 pp procedure")):
            for index, group in enumerate(names):
                point = source[group]["rates"][name]
                if point["value"] is not None:
                    value, interval = point["value"], point["interval"]
                    direction = [[100 * max(0, value - interval["lower"])], [100 * max(0, interval["upper"] - value)]]
                    ax.errorbar(100 * value, index + offset, xerr=direction, fmt="o", color=color, capsize=3,
                                label=desc if index == 0 else None)
        ax.set(title=label, xlabel="Rate (%) and 95% Wilson interval", xlim=(-2, 102),
               yticks=np.arange(len(names)), yticklabels=[group + (" *" if group not in eligible else "") for group in names])
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8)
    fig.suptitle("Race subgroup errors (* below the supported-gap denominator rule)")
    _save(out, "subgroup-error-rates", fig)


def _confidence(out, comparisons):
    rows = [("class_weights", "Class weighting"), ("role-budget_A", "0 pp budget"), ("role-budget_B", "0.5 pp budget"),
            ("role-budget_C", "1 pp budget"), ("role-budget_D", "2 pp budget"), ("role-best_fairness", "Lowest gap")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True, layout="constrained")
    for ax, metric, axis_label in zip(axes, ("accuracy", "supported_race_eod"),
                                     ("Accuracy change (pp)", "Supported race gap change (pp)"), strict=True):
        for index, (key, _) in enumerate(rows):
            point = comparisons[key][metric]
            if point["interval"] is not None:
                value = point["difference"]
                low, high = point["interval"]
                ax.errorbar(100 * value, index, xerr=[[100 * max(0, value - low)], [100 * max(0, high - value)]],
                            fmt="o", color=BLUE, capsize=4)
        ax.axvline(0, color="#717171", linestyle="--")
        ax.set(xlabel=axis_label, yticks=np.arange(len(rows)), yticklabels=[name for _, name in rows])
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Paired changes from the matched baseline with nominal 95% intervals")
    _save(out, "paired-confidence-intervals", fig)


def _thresholds(out, fixed):
    rows = [(0.50, fixed["baseline"])] + [(float(key.rsplit("_", 1)[-1]), record)
                                        for key, record in fixed.items() if key.startswith("global_")]
    rows.sort(key=lambda row: row[0])
    thresholds = [cutoff for cutoff, _ in rows]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for key, name, color in (("accuracy", "Accuracy", BLUE), ("balanced_accuracy", "Balanced accuracy", GREEN),
                             ("f1", "F1 score", "#694880")):
        ax.plot(thresholds, [100 * record["predictive"][key] for _, record in rows], label=name, color=color)
    ax.plot(thresholds, [100 * record["comparison"]["supported_race_eod"] for _, record in rows],
            label="Supported race equalized-odds gap", color=ORANGE)
    ax.axvline(0.5, linestyle=":", color="#666666")
    ax.set(xlabel="Uniform positive assignment cutoff", ylabel="Metric (%) or gap (pp)",
           title="Descriptive outer-fold threshold sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    _save(out, "threshold-sensitivity", fig)


def _calibration(out, fixed):
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#757575", label="Perfect calibration")
    for key, label, color in (("baseline", "Baseline", BLUE), ("class_weights", "Class weighting", GREEN),
                              ("log_history", "Log history", ORANGE)):
        if "predictive" in fixed[key]:
            rows = [row for row in fixed[key]["predictive"]["reliability"] if row["count"]]
            ax.plot([row["mean_probability"] for row in rows], [row["observed_rate"] for row in rows],
                    "o-", label=label, color=color)
    ax.set(xlabel="Mean score", ylabel="Observed rearrest fraction", title="Underlying score reliability",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    _save(out, "calibration-comparison", fig)


def _features(out, explanations):
    baseline = explanations["unmitigated"]["global"]["mean_absolute_effect"]
    fields = sorted(baseline, key=baseline.get, reverse=True)[:8]
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for offset, name, label, color in ((-.22, "unmitigated", "Baseline", BLUE),
                                       (0, "budget_D", "Nested 2 pp procedure", GREEN),
                                       (.22, "class_weights", "Class weighting", ORANGE)):
        values = explanations[name]["global"]["mean_absolute_effect"]
        ax.barh(np.arange(len(fields)) + offset, [100 * values.get(field, 0) for field in fields],
                height=.20, label=label, color=color)
    ax.set(yticks=np.arange(len(fields)), yticklabels=[field.replace("_", " ") for field in fields],
           xlabel="Average absolute probability contribution (pp)", title="Score attribution on 64 matched cases")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    _save(out, "feature-contributions", fig)


def _budgets(out, report):
    names = sorted(report["scenarios"])
    limits = [100 * report["scenarios"][key]["maximum_accuracy_loss"] for key in names]
    losses = [100 * (report["baseline_accuracy"] - report["scenarios"][key]["pooled_nested_accuracy"]) for key in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.bar(np.arange(len(names)) - .18, limits, .35, label="Allowed loss", color=BLUE)
    ax.bar(np.arange(len(names)) + .18, losses, .35, label="Observed nested loss",
           color=[GREEN if loss <= limit + 1e-10 else ORANGE for loss, limit in zip(losses, limits, strict=True)])
    ax.set(xticks=np.arange(len(names)), xticklabels=names, xlabel="Prespecified budget scenario",
           ylabel="Accuracy loss (pp)", title="Inner-fold budgets tested on outer predictions")
    ax.legend()
    _save(out, "accuracy-loss-budgets", fig)


def render_figures(out, fixed, selected, comparisons, explanations, budgets):
    _frontier(out, fixed, selected)
    _disparities(out, fixed["baseline"], selected["budget_D"])
    _errors(out, fixed["baseline"], selected["budget_D"])
    _confidence(out, comparisons)
    _thresholds(out, fixed)
    _calibration(out, fixed)
    _features(out, explanations)
    _budgets(out, budgets)
