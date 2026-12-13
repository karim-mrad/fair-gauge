"""Case study 1: the synthetic equipment maintenance example at cutoffs 0.60 and 0.80."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from fair_gauge.config import AuditConfig
from fair_gauge.core.fairness import disparate_impact_ratio
from fair_gauge.io.loader import load_csv
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.workflows import audit_csv

from . import SEED

DATA = Path(__file__).resolve().parents[2] / "examples" / "equipment-maintenance.csv"
BASELINE, ALTERNATIVE = 0.60, 0.80
RATES = ("selection_rate", "tpr", "fpr", "precision")
RATE_LABELS = {"selection_rate": "Selection rate", "tpr": "True positive rate",
               "fpr": "False positive rate", "precision": "Precision"}
REFERENCE, COMPARISON = "North", "South"
GAPS = ("demographic_parity_difference", "disparate_impact_ratio", "equal_opportunity_difference",
        "equalized_odds_difference", "predictive_parity_difference", "accuracy_difference")


def config():
    return AuditConfig(
        sensitive_columns=["depot"], target_column="technician_finding",
        positive_label="service", negative_label="clear",
        score_column="maintenance_score", score_scale="probability",
        score_operator=">=", score_cutoff=BASELINE, random_state=SEED,
    )


def _rate(estimate):
    interval = estimate.interval
    return {"numerator": estimate.numerator, "denominator": estimate.denominator, "value": estimate.value,
            "interval": None if interval is None else [interval.lower, interval.upper]}


def _summary(cutoff, overall, by_group, disparities):
    gaps, all_group_gaps = {}, {}
    for item in disparities:
        if item.metric in GAPS and item.metric not in gaps:
            gaps[item.metric] = item.value
            # With six machines per depot every rate is below the minimum, so the headline is undefined.
            all_group_gaps[item.metric] = (item.all_groups or item).value
    # The Python API reports group gaps only. The ratio needs a reference group, as in the desktop app.
    depots = {group.group_values["depot"]: group for group in by_group}
    gaps["disparate_impact_ratio"] = disparate_impact_ratio(depots[COMPARISON], depots[REFERENCE]).value
    return {
        "cutoff": cutoff,
        "flagged": overall.rates["selection_rate"].numerator,
        "rows": overall.row_count,
        "groups": {group.group_values["depot"]: {key: _rate(group.rates[key]) for key in RATES}
                   for group in by_group},
        "gaps": gaps,
        "all_group_gaps": all_group_gaps,
    }


def hand_check(data, summaries, confidence):
    """Recount every group rate straight from the CSV and recompute the Wilson intervals."""
    for summary in summaries:
        decided = data.assign(flag=data.maintenance_score >= summary["cutoff"],
                              need=data.technician_finding == "service")
        for depot, rows in decided.groupby("depot"):
            counts = {
                "selection_rate": (int(rows.flag.sum()), len(rows)),
                "tpr": (int((rows.flag & rows.need).sum()), int(rows.need.sum())),
                "fpr": (int((rows.flag & ~rows.need).sum()), int((~rows.need).sum())),
                "precision": (int((rows.flag & rows.need).sum()), int(rows.flag.sum())),
            }
            for key, (hits, total) in counts.items():
                recorded = summary["groups"][depot][key]
                if (recorded["numerator"], recorded["denominator"]) != (hits, total):
                    raise AssertionError(f"{depot} {key} at {summary['cutoff']}: FairGauge counted "
                                         f"{recorded['numerator']}/{recorded['denominator']}, the CSV gives {hits}/{total}.")
                if total and recorded["interval"] is not None:
                    lower, upper = proportion_confint(hits, total, alpha=1 - confidence, method="wilson")
                    if abs(lower - recorded["interval"][0]) > 1e-12 or abs(upper - recorded["interval"][1]) > 1e-12:
                        raise AssertionError(f"{depot} {key} at {summary['cutoff']}: Wilson interval differs.")
    return True


def draw_rates(summaries, path):
    """Redraw the paper's group-rate figure: bars with 95% Wilson whiskers, one panel per cutoff."""
    figure = Figure(figsize=(7.2, 2.9), layout="constrained", facecolor="white")
    panels = figure.subplots(1, len(summaries), sharey=True)
    colours = {"North": "#215d99", "South": "#a54b17"}
    width = 0.38
    for axes, summary in zip(panels, summaries, strict=True):
        for offset, depot in ((-width / 2, "North"), (width / 2, "South")):
            values, lower, upper = [], [], []
            for key in RATES:
                rate = summary["groups"][depot][key]
                value = rate["value"] if rate["value"] is not None else 0.0
                low, high = rate["interval"] if rate["interval"] is not None else (value, value)
                values.append(value)
                lower.append(max(0.0, value - low))  # max() drops tiny negative rounding errors
                upper.append(max(0.0, high - value))
            positions = [index + offset for index in range(len(RATES))]
            axes.bar(positions, values, width, label=depot, color=colours[depot])
            axes.errorbar(positions, values, yerr=[lower, upper], fmt="none", ecolor="#182a3a",
                          elinewidth=0.9, capsize=2.5)
        axes.set_title(f"Cutoff {summary['cutoff']:.2f}", fontsize=10)
        axes.set_xticks(range(len(RATES)), [RATE_LABELS[key].replace(" ", "\n", 1) for key in RATES], fontsize=8)
        axes.set_ylim(0, 1.05)
        axes.spines[["top", "right"]].set_visible(False)
        axes.grid(axis="y", color="#dde5eb", linewidth=0.6)
        axes.set_axisbelow(True)
    panels[0].set_ylabel("Rate")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=8)
    FigureCanvasAgg(figure)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=200)


def run(out, *, data_dir=None, download=False):
    """Run case study 1 and return the full results, the checked values and the machine-specific values."""
    out.mkdir(parents=True, exist_ok=True)
    data = load_csv(DATA)
    cfg = config()
    run_ = audit_csv(data, cfg)
    result = run_.compare_cutoffs([ALTERNATIVE], operator=">=")
    alternative = result.threshold_results[0]
    summaries = [
        _summary(BASELINE, result.overall, result.by_group, result.disparities),
        _summary(ALTERNATIVE, alternative.overall, alternative.by_group, alternative.disparities),
    ]
    hand_check(pd.read_csv(DATA), summaries, cfg.confidence_level)
    export_json(result, out / "equipment-audit.json")
    export_pdf(result, out / "equipment-audit.pdf")
    draw_rates(summaries, out / "fig_rates.pdf")
    checked = {"seed": SEED, "cutoffs": summaries, "hand_check_passed": True,
               "warnings": sorted(result.warnings)}
    return {"seed": SEED, "cutoffs": summaries, "warnings": result.warnings}, checked, {}
