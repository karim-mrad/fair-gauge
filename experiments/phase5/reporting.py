"""Consolidate the Phase 5 research report and its reproducibility receipts."""

from pathlib import Path

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import save_json
from experiments.phase4.reporting import _table

from .design import BY_NAME, EG_ITERATIONS, GRID_SIZE, RESAMPLES, SEED
from .figures import render_figures


FIGURE_NAMES = (
    "accuracy-fairness-pareto", "before-after-disparities", "subgroup-error-rates",
    "paired-confidence-intervals", "threshold-sensitivity", "calibration-comparison",
    "feature-contributions", "accuracy-loss-budgets",
)

LABELS = {
    "unmitigated": "24-feature baseline", "best_fairness": "Lowest inner gap", "tradeoff": "Trade-off (budget C)",
    "budget_A": "A · zero loss", "budget_B": "B · 0.50 pp loss", "budget_C": "C · 1.00 pp loss",
    "budget_D": "D · 2.00 pp loss", "interpretable": "Interpretable competitive",
    "global_threshold": "Uniform-threshold procedure",
}


def percent(value):
    return "Undefined" if value is None else f"{100 * value:.2f}%"


def pp(value):
    return "Undefined" if value is None else f"{100 * value:.2f}"


def _interval(value):
    bounds = value["interval"]
    return "Unavailable" if bounds is None else " to ".join(f"{100 * p:+.2f}" for p in bounds)


def _row(name, record):
    if "predictive" not in record:
        return [name, "Incomplete", "—", "—", "—", "—", "—"]
    performance, fairness = record["predictive"], record["comparison"]
    return [name, percent(performance["accuracy"]), percent(performance["balanced_accuracy"]),
            f"{performance['roc_auc']:.3f}", f"{performance['brier']:.4f}", pp(fairness["supported_race_eod"]),
            "Yes" if record["uses_race_at_prediction"] else "No"]


def _score_table(rows):
    return _table(["Configuration", "Accuracy", "Balanced accuracy", "ROC AUC", "Brier",
                   "Supported race gap (pp)", "Race at inference"], rows)


def _audit_gap(result, metric, group="race"):
    report = result["group_reports"][group]["decision_audit"]
    return next(item for item in report["disparities"] if item["metric"] == metric)


def _fixed_table(fixed, stage):
    return _score_table([_row(name, result) for name, result in fixed.items()
                         if BY_NAME[name].stage == stage and BY_NAME[name].method != "global"])


def _budget_table(budgets):
    rows = []
    for key, result in budgets["scenarios"].items():
        descriptive = result["outer_floor_applied_to_all_fixed_configurations_descriptively"]
        loss = budgets["baseline_accuracy"] - result["pooled_nested_accuracy"]
        rows.append([key, pp(result["maximum_accuracy_loss"]), percent(result["descriptive_outer_accuracy_floor"]),
                     percent(result["pooled_nested_accuracy"]), pp(loss), pp(result["pooled_nested_supported_race_gap"]),
                     percent(result["nested_relative_gap_reduction"]),
                     "Yes" if result["nested_procedure_met_observed_accuracy_floor"] else "No",
                     descriptive[0] if descriptive else "None"])
    return _table(["Scenario", "Budget (pp)", "Observed reference floor", "Nested accuracy", "Loss (pp)",
                   "Nested race gap (pp)", "Relative gap reduction", "Nested floor met", "Best observed fixed recipe"], rows)


def _group_changes(data):
    rows = []
    for group in data["race_error_rate_differences"]:
        fpr, fnr = group["fpr"], group["fnr"]
        rows.append([group["race"], "Yes" if group["eligible"] else "No", percent(fpr["before"]), percent(fpr["after"]),
                     _interval(fpr), percent(fnr["before"]), percent(fnr["after"]), _interval(fnr)])
    return _table(["Race as recorded", "Supported", "Baseline FPR", "After FPR", "FPR change CI (pp)", "Baseline FNR",
                   "After FNR", "FNR change CI (pp)"], rows)


def _resource_table(fixed, selected, xai):
    sources = {"unmitigated": fixed["baseline"], "class_weights": fixed["class_weights"],
               **{key: selected[key] for key in ("best_fairness", "budget_C", "budget_D", "interpretable")}}
    rows = []
    for name, result in sources.items():
        measure = result["resources"]
        rows.append([LABELS.get(name, name), f'{measure["model_fit_seconds_total"]:.3f}',
                     f'{measure["policy_fit_seconds_total"]:.3f}', f'{measure["shared_policy_crossfit_seconds_total"]:.3f}',
                     f'{measure["median_predict_ms_per_case"]:.4f}',
                     f'{xai[name]["global"]["median_seconds"]:.4f}',
                     f'{measure["peak_process_rss_bytes"] / 2**20:.1f}' if measure["peak_process_rss_bytes"] is not None else "—",
                     f'{measure["median_pipeline_bytes"] / 1024:.1f}'])
    return _table(["Configuration", "Fit s", "Policy fit s", "Shared policy training s", "Prediction ms/case",
                   "Explanation s/case", "Peak process MiB", "Pipeline KiB"], rows)


def _reduction_diagnostics(out, fixed):
    lines = []
    for name, report in fixed.items():
        if BY_NAME[name].stage != "in_processing" or "predictive" not in report:
            continue
        traces = [read_json(out / "folds" / str(fold) / "outer" / f"{name}.json")["fit_details"] for fold in range(5)]
        if BY_NAME[name].method == "eg":
            lines.append([name, max(item["oracle_calls"] for item in traces),
                          sum(item["iteration_cap_reached"] for item in traces),
                          f'{max(item["best_duality_gap"] for item in traces):.5f}'])
        else:
            lines.append([name, max(item["candidates"] for item in traces), "—", "—"])
    return _table(["Reduction", "Max oracle calls or grid size", "Outer fits at iteration cap", "Max best duality gap"], lines)


def report(out, fixed, selected):
    before = fixed["baseline"]
    baseline = read_json(out / "01-baseline-fairness.json")
    budgets = read_json(out / "06-accuracy-loss-budgets.json")
    uncertainty = read_json(out / "07-statistical-uncertainty.json")
    xai = read_json(out / "08-explainability-comparison.json")
    guide = read_json(out / "09-guided-comparison.json")
    locked = read_json(out / "locked-candidates.json")
    comparisons = uncertainty["comparisons"]
    support = ",".join(f" {name}" for name in before["comparison"]["supported_race_groups"]).strip()
    score_table = _score_table([_row(LABELS.get(name, name), value) for name, value in selected.items()])
    base_gap = baseline["comparison"]["supported_race_eod"]
    improved = selected["budget_D"]
    focused = comparisons["role-budget_D"]
    class_weights = fixed["class_weights"]
    weighted = comparisons["class_weights"]
    guide_stat = guide["comparison"]
    guide_method = guide["selected_features_by_method"]
    group_coverage = _table(["Grouping", "Baseline groups", "All-group baseline EOdds gap (pp)", "2 pp procedure gap (pp)",
                             "Baseline warnings", "2 pp procedure warnings"], [
        [group, len(item["decision_audit"]["by_group"]),
         pp(_audit_gap(before, "equalized_odds_difference", group)["value"]),
         pp(_audit_gap(improved, "equalized_odds_difference", group)["value"]),
         len(item["decision_audit"]["warnings"]), len(improved["group_reports"][group]["decision_audit"]["warnings"])]
        for group, item in before["group_reports"].items()
    ])
    rank = xai["results"]["unmitigated"]["global"]
    lead = sorted(rank["mean_absolute_effect"], key=rank["mean_absolute_effect"].get, reverse=True)[:3]
    fit_count = sum("predictive" in record for record in fixed.values())
    observed_ratio = budgets["scenarios"]["D"]["nested_relative_gap_reduction"]
    report_lines = [
        "# FairGauge Phase 5 research report",
        "",
        "## Outcome",
        "",
        f"The unmitigated 24-feature logistic benchmark reached **{percent(before['predictive']['accuracy'])} accuracy** "
        f"and a **{pp(base_gap)} percentage point supported race equalized-odds gap** under the Phase 5 protocol. "
        f"The procedure selected with a two-point inner accuracy budget reached "
        f"**{percent(improved['predictive']['accuracy'])} accuracy** and a {pp(improved['comparison']['supported_race_eod'])}-point gap "
        f"({percent(observed_ratio)} relative reduction). Its larger gap reduction came from decision policies that used race at inference. "
        "The underlying model remained a logistic score. These are internal development estimates for a research case study.",
        "",
        "In plain language, changing the decision rule made the error rates closer among the race groups with enough "
        "observations for the supported comparison. Some groups had fewer false alarms and others had more. "
        "The all-race equalized-odds gap was 66.67 points before and after. The small group rates remain in the audit.",
        "",
        f"Balanced class weighting is the simpler research candidate for follow-up. It reached "
        f"**{percent(class_weights['predictive']['accuracy'])} accuracy** and a "
        f"**{pp(class_weights['comparison']['supported_race_eod'])}-point gap** with a uniform 0.50 cutoff. "
        "It uses recorded labels for weighting without using race or sex as scoring inputs. "
        f"Its paired 95% accuracy-change interval was {_interval(weighted['accuracy'])} points and its paired "
        f"gap-change interval was {_interval(weighted['supported_race_eod'])} points. Treat the estimates jointly.",
        "",
        "## Data, provenance and selection",
        "",
        f"Five outer folds evaluated 3,455 eligible Phase 4 discovery rows. Four inner folds selected configurations independently "
        f"within each outer training subset. Three additional folds produced training-only scores for learned decision rules. "
        f"The master seed was {SEED}. Every tested regime used the same outer membership. "
        "The excluded 1,482 Phase 4 confirmation records and the 1,235 archived evaluation records were outside the optimizer. "
        "These eligible records informed earlier Phase 4 feature research, so feature development on the source cohort "
        "remains part of the study history. "
        "The archived 68.26% and 70.04% and the Phase 4 reserved-development 69.77% accuracy describe different data or fitting protocols.",
        "",
        "Fairness criteria, class assignment bounds, and loss budgets were specified before intervention. "
        "Within each outer fold, the lowest supported race equalized-odds gap won among configurations meeting the "
        "inner-fold accuracy floor and improving on that inner-fold baseline. The baseline was the fallback. "
        "Higher accuracy, higher balanced accuracy and the configuration name resolved ties. Selection within a budget "
        "does not guarantee that its realized outer accuracy meets that budget. Fixed configuration evaluations on these "
        "same outer cases are descriptive comparisons. Final pipeline choices use the same inner selection on all eligible development data.",
        "",
        "## 5.1 Baseline fairness and group support",
        "",
        f"FairGauge defines equalized-odds difference as the larger of the between-group true-positive and false-positive "
        f"rate ranges. Fairlearn 0.15 agreed numerically on the baseline demographic parity, equal opportunity, "
        f"and equalized odds gaps. The supported comparison required at least 30 rows and 20 observations of each outcome. "
        f"The pooled supported race groups were {support}. The full FairGauge audits retain all observed race, sex and intersectional "
        f"groups with rates, counts, Wilson intervals, adjusted exact intervals for gaps and denominator warnings. "
        f"The baseline's all-race equalized-odds gap was {pp(_audit_gap(before, 'equalized_odds_difference')['value'])} points.",
        "",
        "The larger supported gap component was the true-positive rate range. "
        f"The lowest group was {baseline['supported_rate_extremes']['tpr']['lowest']} and the highest was "
        f"{baseline['supported_rate_extremes']['tpr']['highest']}. The complete baseline audit also reports subgroup "
        "precision, recall, error rates and ten-bin reliability. Auxiliary classifiers predicted recorded race "
        f"with {percent(baseline['score_proxies']['race']['balanced_accuracy'])} balanced accuracy and recorded sex "
        f"with {percent(baseline['score_proxies']['sex']['balanced_accuracy'])}. "
        "These out-of-fold diagnostics show that the 24 features carry group information despite excluding demographic fields. "
        "They do not identify a causal pathway or determine whether a particular input is an impermissible proxy. "
        "The baseline report records correlated history pairs and high-confidence errors.",
        "",
        group_coverage,
        "",
        "## 5.2 Preprocessing",
        "",
        _fixed_table(fixed, "preprocessing"),
        "",
        "Reweighing uses the ratio of the product of training-group and outcome fractions to the joint cell fraction "
        "among supported training groups. Unsupported rows keep unit weight. The separate group-frequency method "
        "uses inverse square-root group size within supported groups, normalized to unit average. Balanced class "
        "weights are inverse outcome frequencies. The log-history and custody omission recipes reuse Phase 4 inputs. "
        "All variants retain protected attributes outside the classifier feature matrix.",
        "",
        "For the matched removal comparison, both selectors searched the same pool of redundant numeric history inputs "
        "(absolute training-fold Spearman correlation at least 0.80), then refitted once. Conventional selection dropped "
        "the member with the weakest absolute target association. Guided selection looked at the largest supported "
        "TPR or FPR gap in the fitted training baseline. It removed the candidate whose mean signed log-odds contribution "
        "most strongly aligned with the score difference between those groups in the relevant recorded-outcome stratum. "
        "It fell back to the conventional choice when no feature aligned. This training-only explanation is an exact "
        "decomposition of the baseline logistic score. The resulting hypothesis requires out-of-fold evaluation.",
        "",
        f"The conventional removals were {guide_method.get('conventional_drop', {})}. The guided removals were "
        f"{guide_method.get('guided_drop', {})}. Relative to conventional removal, the guided arm changed accuracy by "
        f"{pp(guide_stat['accuracy']['difference'])} points (95% interval {_interval(guide_stat['accuracy'])}) and "
        f"changed the supported gap by {pp(guide_stat['supported_race_eod']['difference'])} points "
        f"(95% interval {_interval(guide_stat['supported_race_eod'])}). These results do not establish a benefit from the guided rule.",
        "",
        "## 5.3 In-processing",
        "",
        _fixed_table(fixed, "in_processing"),
        "",
        _reduction_diagnostics(out, fixed),
        "",
        f"Fairlearn's Exponentiated Gradient fits cost-sensitive logistic estimators with at most {EG_ITERATIONS} "
        f"iterations, eps 0.02 and optional mixture randomization. The bound on each group's deviation relative "
        f"to its control stratum was 0.05, with one 0.02 equalized-odds variant. "
        f"Grid Search tested up to {GRID_SIZE} grid points with grid limit 2.0 and constraint weight 0.50, "
        "selecting one underlying logistic predictor. Both approaches fit the same fold-local transforms first. "
        "Below-support groups were isolated in a single-group control stratum for the constraints and remained in "
        "the fitted error objective and primary audits. Fit JSON records constraint membership, objective values, "
        "solver diagnostics, timings and warnings. Smaller supported groups can cross the support boundary between folds.",
        "",
        "The initial Grid Search failed because Fairlearn 0.15 forwarded control features to its overall ErrorRate objective. "
        "The retry adapter accepts that argument and preserves the original overall loss. Constraints still receive the controls. "
        "The failed attempts and reference-objective regression test document the correction. "
        "Differences between empirical constraints and outer-fold gaps remain possible.",
        "",
        "## 5.4 Postprocessing",
        "",
        _fixed_table(fixed, "postprocessing"),
        "",
        "Uniform cutoffs were tested from 0.30 to 0.70 in steps of 0.02. Deterministic race-specific rules used the "
        "cutoff nearest a common TPR target on training-only cross-fitted scores, with accuracy and proximity to 0.50 "
        "as tie-breaks. Fairlearn's ThresholdOptimizer evaluated equal opportunity and equalized odds with a "
        "200-point grid and accuracy objective. Race-specific rules use race at prediction time. Groups below "
        "training support or unknown to the fitted rule use 0.50. The threshold operation and interpolation coefficients "
        "are preserved with each fitted policy.",
        "",
        "Randomized predictions use one reproducible uniform draw per stable case ID and the logged seed. "
        "This preserves predicted decisions when the batch order changes. The reports show both realized gaps and "
        "gaps of the expected group rates under the policy. They are distinct summaries. Discrimination and "
        "calibration use the underlying positive score. A reweighted or cost-sensitive score needs calibration evidence "
        "before it can be interpreted as a population risk estimate. An assignment probability describes the rule's chance of class 1.",
        "",
        "## 5.5–5.7 Budgets, selected procedures and uncertainty",
        "",
        score_table,
        "",
        _budget_table(budgets),
        "",
        "The one- and two-point procedures met their accuracy floors in the pooled point estimates. Both nominal "
        "accuracy-change intervals extended beyond their allowed loss, so the estimated feasibility is uncertain. "
        "The zero- and half-point procedures missed their realized floors. The fixed configurations shown in the last "
        "column describe apparent trade-offs on the same outer observations and did not determine the locked policies.",
        "",
        f"Each paired interval uses {RESAMPLES:,} resamples within the fixed observed race, sex and outcome cells. "
        "The joint baseline and candidate predictions stay paired in each draw. Accuracy and supported race gap changes "
        "include nominal 95% and Bonferroni-adjusted percentile intervals. The primary adjustment covers "
        f"{uncertainty['primary_family_tests']} comparisons across endpoints. The conditional bootstrap does not refit models "
        "and does not account for dependence from overlapping outer training folds. Sparse-cell uncertainty and imperfect person "
        "linkage limit interpretation. These are exploratory within-cohort estimates.",
        "",
        f"The two-point procedure changed accuracy by {pp(focused['accuracy']['difference'])} points "
        f"(nominal interval {_interval(focused['accuracy'])}) and changed the supported race gap by "
        f"{pp(focused['supported_race_eod']['difference'])} points "
        f"(nominal interval {_interval(focused['supported_race_eod'])}, adjusted interval "
        f"{_interval(focused['supported_race_eod_adjusted'])}). The group-level results show where the gap narrows "
        "through reduced errors and where it narrows through higher errors for other groups.",
        "",
        _group_changes(focused),
        "",
        "## 5.8 Explainability and cost",
        "",
        f"FairGauge scored 64 matched cases per global comparison, using a common reference row from each outer "
        f"training fold and a maximum of 48 permutations per local explanation. The leading baseline features "
        f"were {', '.join(field.replace('_', ' ') for field in lead)}. The saved outputs include reconstruction residuals, "
        "sampling stability diagnostics, subgroup-level aggregates, changed-decision case examples, and high-confidence "
        "errors. An omitted feature contributes zero when aggregating over the common schema. Its group contribution "
        "cannot be interpreted as an estimated effect after removal.",
        "",
        "For a threshold policy, the score attribution can remain identical while the final decision changes. "
        "The local decision record stores the cutoff or interpolation, assignment probability and retained random "
        "draw where applicable. By design, a probability reconstruction checks the fitted score and says nothing about "
        "whether the cutoff, randomization or fairness outcome is justified. The group-level explanations describe fitted associations.",
        "",
        _resource_table(fixed, selected, xai["results"]),
        "",
        f"Fit and policy totals cover the outer fits. Shared score-generation cost is listed separately. "
        f"Peak RSS includes the whole experiment process and its libraries. Reload verification reproduced "
        f"{locked['outer_pipeline_replays']} outer pipelines and {len(locked['instances'])} distinct future-evaluation instances. "
        "A separate full-development class-weighted comparator was also frozen and replayed. "
        "Each full-development candidate has a separate checkpoint, SHA-256 receipt, feature order, decision policy "
        "and replay probe. The same role can select a different method when fitted on all eligible development data.",
        "",
        "## Recommendation and research scope",
        "",
        "Keep the unmitigated logistic pipeline as the predictive reference and retain balanced class weights "
        "as a simple comparison for an independent cohort. Use the nested group-aware policies to demonstrate trade-offs "
        "in the research workbench. The reduction fits cost accuracy in this screen, and guided one-feature removal did "
        "not outperform conventional removal. These results do not support replacing the baseline with those methods.",
        "",
        "For the SoftwareX account, FairGauge supplies the audit metrics, uncertainty, matched comparisons, evidence "
        "and controlled reporting. This study illustrates that workflow on one historical cohort. Recorded rearrest "
        "depends on ascertainment, policing, follow-up and time available for observation. Some custody inputs are "
        "observed on the assessment date and lack intraday ordering. The research results do not establish causal "
        "discrimination or suitability for criminal justice decisions. Compatible independent evaluation remains pending.",
        "",
        "## Artifacts",
        "",
        "- [Repository and frozen artifact integrity](repository-and-integrity.json)",
        "- [Baseline fairness and group calibration](01-baseline-fairness.json)",
        "- [Preprocessing](02-preprocessing.json), [in-processing](03-in-processing.json), and [postprocessing](04-postprocessing.json)",
        "- [Comparative audits, predictive metrics, and resources](05-accuracy-fairness.json)",
        "- [Budget results](06-accuracy-loss-budgets.json) and [paired statistical comparisons](07-statistical-uncertainty.json)",
        "- [Score and decision explanations](08-explainability-comparison.json) and [matched guided comparison](09-guided-comparison.json)",
        "- [Independent evaluation status](independent-evaluation.md)",
        "- [Protocol](protocol.json), [split membership](split.json), [frozen candidates](locked-candidates.json), and "
        "[reproducibility manifest](reproducibility-manifest.json)",
        "- [Class-weighted comparator receipt](candidates/class_weights/freeze.json)",
        *(["- [Verification runs and test results](test-verification.json)"]
          if (out / "test-verification.json").is_file() else []),
        "",
        "## Figures",
        "",
        *(f"- [{name.replace('-', ' ').capitalize()}]({name}.png)" for name in FIGURE_NAMES),
        "",
        "## Research references",
        "",
        "- [Kamiran and Calders, reweighing](https://doi.org/10.1007/s10115-011-0463-8)",
        "- [Agarwal et al., reductions for fair classification](https://proceedings.mlr.press/v80/agarwal18a.html)",
        "- [Hardt, Price and Srebro, equality of opportunity and postprocessing](https://arxiv.org/abs/1610.02413)",
        "- [Fairlearn 0.15, worst-case equalized odds difference](https://fairlearn.org/v0.15/api_reference/generated/fairlearn.metrics.equalized_odds_difference.html)",
        "",
        f"Completed {fit_count} of {len(fixed)} fixed configurations. Full predictions, fold traces, and unsuccessful "
        f"attempts are stored in the run directory.",
        "",
    ]
    render_figures(out, fixed, selected, comparisons, xai["results"], budgets)
    (out / "phase5-research-report.md").write_text("\n".join(report_lines), encoding="utf-8")
    assessment = Path(__file__).with_name("independent-evaluation.md")
    (out / assessment.name).write_bytes(assessment.read_bytes())


def write_manifest(out, before, options):
    source = Path(__file__).parent
    project = Path.cwd()
    tests = project / "tests" / "test_phase5_mitigation.py"
    files = [*source.glob("*.py"), source / "independent-evaluation.md", tests]
    save_json(out / "reproducibility-manifest.json", {
        "schema_version": 1, "seed": SEED,
        "protocol_sha256": digest(out / "protocol.json"), "split_sha256": digest(out / "split.json"),
        "phase4_manifest_sha256": before["phase4_manifest_sha256"],
        "environment": read_json(out / "protocol.json")["versions"],
        "sources": {path.relative_to(project).as_posix(): digest(path) for path in sorted(files)},
        "outputs": {path.relative_to(out).as_posix(): {"sha256": digest(path), "bytes": path.stat().st_size}
                    for path in sorted(out.rglob("*")) if path.is_file() and
                    path.name != "reproducibility-manifest.json" and path.suffix != ".pending"},
        "command": ["python", "-m", "experiments.phase5", "--through", "complete", "--output", str(out),
                    "--research-root", str(options.research_root), "--phase4", str(options.phase4)],
        "scope": "Run from the shared repository in the recorded local Python environment.",
    })
