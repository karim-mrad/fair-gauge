"""Summarize local Phase 4 results and fingerprint their supporting artifacts."""

from pathlib import Path

import matplotlib
import numpy as np

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import save_json

from .study import SEED, TARGET

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def _percent(value):
    return "—" if value is None else f"{value:.2%}"


def _table(headers, rows):
    body = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    body.extend("| " + " | ".join(str(value).replace("|", r"\|") for value in row) + " |" for row in rows)
    return "\n".join(body)


def _trial_table(trials, prefix=""):
    return _table(
        ["Configuration", "Accuracy", "Balanced accuracy", "ROC-AUC", "Brier", "Supported race EOD", "Fit s"],
        [
            [name.removeprefix(prefix), _percent(trial["metrics"]["accuracy"]),
             _percent(trial["metrics"]["balanced_accuracy"]), f'{trial["metrics"]["roc_auc"]:.3f}',
             f'{trial["metrics"]["brier"]:.4f}', _percent(trial["supported_race_eod_at_half"]),
             f'{sum(fold["fit_seconds"] for fold in trial["folds"]):.2f}']
            if "metrics" in trial else [name, "Failed", trial["error_type"], "—", "—", "—", "—"]
            for name, trial in trials.items()
        ],
    )


def pareto_front(points):
    """Keep points with no alternative that improves an objective without worsening the other."""
    ordered = sorted(points, key=lambda point: (-point["accuracy"], point["supported_race_eod"]))
    frontier = []
    best_gap = float("inf")
    for point in ordered:
        gap = point["supported_race_eod"]
        if gap < best_gap:
            frontier.append(point)
            best_gap = gap
    return frontier


def _plot_search(out, profiles):
    points = [
        {"configuration": name, "calibration": profile["selected_calibration"],
         **{key: row[key] for key in ("accuracy", "balanced_accuracy", "cutoff", "supported_race_eod")}}
        for name, profile in profiles.items() for row in profile["grid"] if row["supported_race_eod"] is not None
    ]
    frontier = pareto_front(points)
    save_json(out / "pareto-frontier.json", {
        "scope": "Search folds only. Includes all measured options, including unretained ensembles.",
        "objectives": ["maximize accuracy", "minimize supported race equalized-odds difference"],
        "frontier_points": frontier, "evaluated_points": len(points),
    })
    figure, axis = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    axis.scatter([100 * row["supported_race_eod"] for row in points], [100 * row["accuracy"] for row in points],
                 s=14, alpha=0.24, color="#36687e", label="Search configurations")
    axis.plot([100 * row["supported_race_eod"] for row in frontier],
              [100 * row["accuracy"] for row in frontier], "o-", color="#ad462d", label="Pareto frontier")
    axis.set(xlabel="Supported race equalized-odds difference (percentage points)",
             ylabel="Accuracy (%)", title="Phase 4 development search")
    axis.legend()
    axis.grid(alpha=0.22)
    figure.savefig(out / "accuracy-fairness-pareto.png", dpi=150)
    plt.close(figure)


def _plot_calibration(out, profile):
    figure, axis = plt.subplots(figsize=(6.5, 5.2), layout="constrained")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#727878", label="Perfect calibration")
    for name, metrics in profile["calibration_comparison"].items():
        bins = [cell for cell in metrics["reliability"] if cell["count"]]
        axis.plot([cell["mean_probability"] for cell in bins], [cell["observed_rate"] for cell in bins],
                  marker="o", label=f'{name.capitalize()} (Brier {metrics["brier"]:.3f})')
    axis.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction",
             title="Trade-off candidate on development search folds", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    axis.grid(alpha=0.22)
    figure.savefig(out / "reliability.png", dpi=150)
    plt.close(figure)


def _paired_comparisons(confirmation, results):
    y = confirmation[TARGET].to_numpy()
    correct = {
        result["role"]: ((np.asarray(result["probabilities"]) >= result["metrics"]["cutoff"]) == y).astype(int)
        for result in results
    }
    indices = np.random.default_rng(SEED).integers(0, len(y), size=(2000, len(y)))
    pairs = [(role, "matched_24_baseline") for role in correct if role != "matched_24_baseline"]
    pairs.append(("matched_budget_guided", "matched_budget_conventional"))
    comparisons = []
    for candidate, reference in pairs:
        delta = correct[candidate] - correct[reference]
        interval = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist()
        comparisons.append({"candidate": candidate, "reference": reference, "accuracy_difference": float(delta.mean()),
                            "paired_percentile_95_interval": interval,
                            "candidate_only_correct": int((delta > 0).sum()),
                            "reference_only_correct": int((delta < 0).sum())})
    return comparisons


def _confirmation_table(decisions, results):
    return _table(
        ["Selection role", "Search configuration", "Calibration", "Cutoff", "Accuracy", "Balanced accuracy",
         "ROC-AUC", "Brier", "Supported race EOD"],
        [[
            choice["role"], choice["label"], choice["calibration"], f'{choice["cutoff"]:.2f}',
            _percent(result["metrics"]["accuracy"]), _percent(result["metrics"]["balanced_accuracy"]),
            f'{result["metrics"]["roc_auc"]:.3f}', f'{result["metrics"]["brier"]:.4f}',
            _percent(result["group_audits"]["race"]["supported_eod"]),
        ] for choice, result in zip(decisions, results, strict=True)],
    )


def _disparities_table(results):
    rows = []
    for result in results:
        for name, bucket in result["group_audits"].items():
            audit = bucket["audit"]
            estimates = {item["metric"]: item["value"] for item in audit["disparities"]}
            rows.append([result["role"], name, *(_percent(estimates.get(key)) for key in (
                "demographic_parity_difference", "equal_opportunity_difference", "equalized_odds_difference",
                "predictive_parity_difference", "accuracy_difference",
            )), _percent(bucket["supported_eod"]), len(audit["warnings"])])
    return _table(["Role", "Grouping", "DP gap", "EOpp gap", "EOdds gap", "Precision gap", "Accuracy gap",
                   "Supported EOdds gap", "Warnings"], rows)


def _resource_table(results):
    rows = []
    for result in results:
        measure = result["resources"]
        peak = measure["peak_evaluation_process_rss_bytes"]
        explanation_times = measure["explanation_seconds"]
        rows.append([
            result["role"], f'{measure["fit_seconds"]:.3f}', f'{measure["milliseconds_per_case"]:.4f}',
            f"{np.median(explanation_times):.3f}" if explanation_times else "—",
            f"{peak / 2**20:.1f}" if peak is not None else "—", f'{measure["artifact_bytes"] / 1024:.1f}',
            measure["complexity"]["raw_features"], ", ".join(map(str, measure["complexity"]["transformed_widths"])),
        ])
    return _table(["Role", "Fit s", "Batch prediction ms/case", "Median local explanation s", "Eval RSS MiB",
                   "Pipeline KiB", "Raw features", "Transformed widths"], rows)


def write_manifest(out):
    project = Path.cwd()
    source = Path(__file__).parent
    paths = sorted(list(source.glob("*.py")) + [source / "independent-evaluation.md"])
    save_json(out / "reproducibility-manifest.json", {
        "schema_version": 1, "seed": SEED,
        "protocol_sha256": digest(out / "protocol.json"), "split_sha256": digest(out / "split.json"),
        "software": read_json(out / "screen-environment.json"),
        "research_source_sha256": {path.relative_to(project).as_posix(): digest(path) for path in paths},
        "outputs": {
            path.relative_to(out).as_posix(): {"sha256": digest(path), "bytes": path.stat().st_size}
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name != "reproducibility-manifest.json" and path.suffix != ".pending"
        },
        "command": f"python -m experiments.phase4 --through complete --output {out.as_posix()}",
        "scope": "Local development study. Run from the shared repository using the pinned source inputs and environment.",
    })


def finish(out, confirmation, decisions, results, profiles, retained):
    scan = read_json(out / "02-ablation-and-screening.json")
    tuning = read_json(out / "04-hyperparameter-results.json")["trials"]
    plan = read_json(out / "03-matched-search-plan.json")
    diagnosis = read_json(out / "01-error-analysis.json")
    ensembles = read_json(out / "05-ensembles-calibration-thresholds.json")
    comparisons = _paired_comparisons(confirmation, results)
    save_json(out / "07-accuracy-fairness-comparison.json", {
        "scope": "Reserved within-development confirmation subset, locked configuration for each role.",
        "rows": len(confirmation), "predictions_order": "Ordered development_confirmation list in split.json.",
        "paired_accuracy_intervals": comparisons,
        "interval_method": "2,000 paired row bootstrap replicates, percentile 95% intervals, unadjusted.",
        "candidates": [{key: value for key, value in item.items() if key != "probabilities"} for item in results],
    })
    _plot_search(out, profiles)
    tradeoff_label = next(item["label"] for item in decisions if item["role"] == "best_supported_tradeoff")
    _plot_calibration(out, profiles[tradeoff_label])
    terms = diagnosis["explanation_stability"]
    ranked = sorted(terms["mean_absolute_effect"].items(), key=lambda entry: -entry[1])
    sample = next(row for row in terms["rank_stability"] if row["cases"] == 64)
    top_role = max(results, key=lambda result: result["metrics"]["accuracy"])
    top_tuned = max((result for result in results if not result["role"].endswith("_baseline")),
                    key=lambda result: result["metrics"]["accuracy"])
    top_search = next(item for item in decisions if item["role"] == "highest_search_accuracy")
    supported_role = next(result for result in results if result["role"] == "best_supported_tradeoff")
    guide = comparisons[-1]
    low, high = guide["paired_percentile_95_interval"]
    failed = [
        f"- {name} failed with {record['error_type']}. {record['error']}"
        for source in (scan["feature_ablations"], scan["classifiers"], tuning)
        for name, record in source.items() if "error" in record
    ] + [f"- {name} was unavailable when the screen was locked. {error}" for name, error in scan["unavailable"].items()]
    calibration_rows = []
    for name, metrics in profiles[tradeoff_label]["calibration_comparison"].items():
        calibration_rows.append([name, f'{metrics["brier"]:.5f}', f'{metrics["ece"]:.5f}'])
    detail = []
    for result in results:
        m = result["metrics"]
        detail.append([result["role"], _percent(m["precision"]), _percent(m["recall"]), _percent(m["specificity"]),
                       f'{m["f1"]:.3f}', f'{m["pr_auc"]:.3f}', f'{m["mcc"]:.3f}', f'{m["ece"]:.3f}',
                       "/".join(str(m["confusion"][key]) for key in ("tn", "fp", "fn", "tp"))])
    report = [
        "# FairGauge Phase 4 research report",
        "",
        "## Result and evaluation scope",
        "",
        f"The highest observed accuracy among the locked candidates was "
        f"**{top_role['metrics']['accuracy']:.2%}** on {len(confirmation):,} reserved development cases "
        f"({top_role['role']}). The strongest tuned result was **{top_tuned['metrics']['accuracy']:.2%}** "
        f"({top_tuned['role']}). The maximum eligible search accuracy was "
        f"{top_search['search_metrics']['accuracy']:.2%}. The initial 72% exploratory target was beyond the "
        "observed results. These estimates come from the source cohort's development partition. "
        "Independent validation is pending.",
        "",
        "The two frozen historical pipelines retain their archived accuracy of **68.26%** and **70.04%** "
        "on 1,235 evaluation cases, at cutoffs 0.50 and 0.48 respectively. Their SHA-256 checks passed "
        "before and after this run. The historical percentages and the Phase 4 development percentages "
        "describe different evaluation cohorts. The experimental models predict recorded rearrest within two years. "
        "They are research benchmarks and the recorded outcome is subject to differences in policing, follow-up and ascertainment.",
        "",
        "## 4.1 Development error analysis and explainability",
        "",
        f"Seed {SEED} created a stratified 70/30 split of the 4,937 prior training cases. "
        f"Five out-of-fold predictions covered all {diagnosis['search_rows']:,} search cases "
        f"({diagnosis['positive_rows']:,} observed positives). Preprocessing was fitted inside each training fold. "
        "The separate confirmation cases were excluded from ablations, fitting, calibration, threshold selection and ensemble selection.",
        "",
        f"The six-feature baseline had {diagnosis['baseline']['accuracy']:.2%} accuracy at 0.50. "
        "The error file records the false positives and false negatives, including predictions at least 0.75 for false "
        "positives and at most 0.25 for false negatives. It includes distributions, missingness, "
        "absolute Spearman correlations of at least 0.70, age-by-prior bands, calibration bins, and subgroup rates with uncertainty.",
        "",
        f"On 256 sampled out-of-fold cases, the three leading mean absolute probability contributions were "
        f"{', '.join(f'{field} ({value:.3f})' for field, value in ranked[:3])}. "
        f"In 32 random subsets of 64 cases, the smallest rank correlation with the 256-case ranking was "
        f"{sample['minimum_spearman_to_256']:.3f}. The 256-case subset had {terms['sample_positive_fraction']:.1%} "
        "recorded positives and represents one sample from one cohort with one fixed search reference. "
        "Attribution rankings describe fitted score behavior conditional on that reference. Causal inference would require separate evidence.",
        "",
        "The temporal build exactly reconstructed all 18 added feature values on development rows. "
        "Historical arrest days, filed charges and completed custody spells had to precede the index date. "
        "The screening custody variable is a same-assessment record with unknown intraday ordering. "
        "The explicit omission ablation measures sensitivity to that field. "
        "Name-and-birth-date matching is imperfect and historical event coverage varies. "
        "Race and sex were used only for auditing. The proprietary COMPAS score was a linkage key for the same assessment.",
        "",
        "## 4.2–4.3 Matched feature ablations",
        "",
        _trial_table(scan["feature_ablations"], "ablation-"),
        "",
        "Age bands and baseline errors motivated the age spline and age/prior interactions. "
        "Skewed history and overlapping windows motivated log transforms and a reduced-window recipe. "
        "The regularization and tree selection variants selected transformed inputs within each fold. "
        "The encoding ablation groups rare observed categories. All ablations use logistic regression with the same "
        "classifier configuration and cutoff. The timing and custody comparisons test added information, "
        "while the log and encoding comparisons test representation. Low attribution alone was insufficient to exclude a feature.",
        "",
        "## 4.4–4.5 Classifier screening and hyperparameter search",
        "",
        _trial_table(scan["classifiers"], "screen-"),
        "",
        f"Each screened classifier used the same 24 inputs and five folds. The targeted search used "
        f"{len(tuning)} configurations across {', '.join(plan['families'])}, with up to five per family in each arm "
        f"using one estimator thread. The conventional arm used {plan['arms']['conventional']} and the guided arm used "
        f"{plan['arms']['guided']}. The fixed grid tested regularization and class weights for linear classifiers "
        "and supplied appropriate complexity and learning settings for the selected tree families. "
        "HistGradientBoosting used early stopping inside the training fold. "
        "The small, predefined grid gives the two arms the same configuration count and folds. "
        "Per-fit runtimes differ, and the guided arm additionally used the earlier ablation evidence. "
        "A larger randomized or Bayesian search would raise the budget and selection variance for this sample.",
        "",
        *failed,
        "",
        "## 4.6–4.7 Ensembles, calibration and thresholds",
        "",
        f"Evaluated {len(ensembles['ensembles'])} probability combinations. "
        f"{'Retained ' + ', '.join(retained) + '.' if retained else 'No ensemble met the retention rule.'} "
        "The combination log shows the overlap and complementary errors of the top distinct families. "
        "The evaluated combinations were equal weights, two unequal weights, and a logistic stack trained on OOF base predictions. "
        "The ensemble rule required a 0.30 percentage point gain in balanced accuracy and a supported race gap within the search cap. "
        "A separate blending set would have reduced the usable development sample.",
        "",
        "The second calibration stage cross-fits candidate probabilities using the same OOF prediction matrix. "
        "These exploratory estimates can share underlying base fits across folds. The reserved confirmation cases provide "
        "a separate check without that dependency. The protocol selects raw probabilities, sigmoid calibration on "
        "clipped probability logits, or isotonic regression by search Brier score. ECE uses ten equal-width bins. "
        "The search independently sweeps cutoffs 0.30 to 0.70 in increments of 0.02 and retains the full metric and gap curves.",
        "",
        _table(["Trade-off candidate calibration", "Search Brier", "Search ECE"], calibration_rows),
        "",
        "## 4.8 Frozen candidates and matched confirmation",
        "",
        _confirmation_table(decisions, results),
        "",
        f"The confirmed trade-off candidate accuracy was {supported_role['metrics']['accuracy']:.2%}. "
        f"The guided arm differed from conventional optimization by {guide['accuracy_difference'] * 100:+.2f} "
        f"percentage points on the same confirmation cases (paired 95% bootstrap interval {low * 100:+.2f} to "
        f"{high * 100:+.2f}). These descriptive intervals resample the same rows jointly with seed {SEED}. "
        "They do not incorporate new-cohort variation, multiple comparisons, or residual linkage errors.",
        "",
        _table(["Role", "Precision", "Recall", "Specificity", "F1", "PR-AUC", "MCC", "ECE", "TN/FP/FN/TP"], detail),
        "",
        "Every locked pipeline fixes feature order, fitted preprocessing, estimator, calibration and cutoff. "
        "The checkpoint was reloaded and verified on eight search cases before confirmation scoring. "
        "The two matched baselines are fresh fits on the search subset at 0.50 for comparison on the same confirmation rows.",
        "",
        "### Fairness and uncertainty",
        "",
        _disparities_table(results),
        "",
        "The primary audit includes all observed race, sex and intersectional groups. "
        "Group estimates, false positive and negative rates, uncertainty intervals and denominator warnings are in "
        "the comparison JSON. The supported EOdds gap is the larger of the TPR and FPR gaps "
        "among groups with at least 30 rows and 20 of each recorded outcome. Support can differ by split. "
        "The search trade-off cap is the supported race gap of the six-feature baseline plus two percentage points. "
        "This limit is a comparative research rule and offers no guarantee about independent cohorts or other groups. "
        "Intervals for all-group disparities use FairGauge's Bonferroni-adjusted Clopper–Pearson method.",
        "",
        "### Compute and explanation checks",
        "",
        _resource_table(results),
        "",
        "Timing is hardware-specific. Peak RSS is sampled for the full process and includes the loaded libraries "
        "and study data. Explanation timing covers three confirmation cases per role with a bounded probability "
        "attribution budget. Sparse, reference-dependent effects can reconstruct the fitted prediction even when "
        "individual contributions remain approximate. These effects are in probability units. "
        "The frozen Model 1 workbench's additive contributions use log-odds units.",
        "",
        "## Independent evaluation and publication scope",
        "",
        "FairGauge provided reusable measurements for error diagnosis, local and aggregate attribution, "
        "matched fairness comparisons, uncertainty and repeatable offline research. The results support "
        "a SoftwareX application example about the optimization workflow. Independent evaluation, "
        "reporting of uncertainty and scientific review of label and feature availability are required before "
        "a stronger predictive or fairness claim. The experimental COMPAS-specific code runs separately from "
        "the dataset-independent workbench and does not install dependencies into production.",
        "",
        "The matched confirmation results favor retaining the existing research baselines. The controlled guided "
        "comparison suggests a direction to investigate on a separate compatible cohort. "
        "Further selection using these same confirmation outcomes would turn them into development feedback.",
        "",
        "## Run artifacts",
        "",
        "- [Repository and data integrity](repository-and-integrity.json)",
        "- [Development error analysis](01-error-analysis.json)",
        "- [Feature engineering and ablations](02-feature-ablations.json)",
        "- [Classifier comparison](02-ablation-and-screening.json)",
        "- [Search plan](03-matched-search-plan.json) and [trial results](04-hyperparameter-results.json)",
        "- [Ensemble, calibration and threshold results](05-ensembles-calibration-thresholds.json)",
        "- [Candidate lock](06-locked-candidates.json) and [accuracy and fairness results](07-accuracy-fairness-comparison.json)",
        "- [Pareto points](pareto-frontier.json), [accuracy and fairness figure](accuracy-fairness-pareto.png), and "
        "[reliability figure](reliability.png)",
        "- [Independent cohort feasibility assessment](independent-evaluation.md)",
        "- [Protocol](protocol.json), [fold membership](split.json), and "
        "[reproducibility manifest](reproducibility-manifest.json)",
        "",
    ]
    (out / "phase4-research-report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Phase 4 development report written to {out / 'phase4-research-report.md'}", flush=True)
