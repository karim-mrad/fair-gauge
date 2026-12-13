"""Format audit results and case evidence for the desktop."""

from ..explainability import CaseExplanation
from ..fitted_explainability import BACKGROUND_SOURCES
from ..results import AuditResult, ConfidenceInterval, RateEstimate


def _interval_text(interval: ConfidenceInterval | None) -> str:
    if interval is None:
        return ""
    method = interval.method.replace("_", " ")
    return f"  [{interval.lower:.4g}, {interval.upper:.4g}]  ({method}, {interval.level * 100:g}%)"


def audit_text(result: AuditResult) -> str:
    lines = [f"{result.overall.row_count:,} audited rows"]
    split = result.metadata.get("training_split")
    model = result.metadata.get("model_provenance")
    if model:
        lines.append(f"Model  {model['algorithm']}")
    if split:
        lines.append(f"Training rows  {split['training_rows']:,}    Held-out rows  {split['held_out_rows']:,}")

    for summary in [result.overall, *result.by_group]:
        group = summary.group_values
        name = "Overall" if not group else " / ".join(f"{key} = {value}" for key, value in group.items())
        lines.extend(("", f"{name}   (n = {summary.row_count:,})"))
        for key, rate in summary.rates.items():
            title = key.replace("_", " ")
            title = title.upper() if key in {"tpr", "fpr", "fnr"} else title.capitalize()
            if rate.value is None:
                lines.append(f"  {title}  Unavailable. {rate.undefined_reason or ''}".rstrip())
                continue
            lines.append(
                f"  {title}  {rate.value:.4g}  ({rate.numerator}/{rate.denominator})"
                + _interval_text(rate.interval)
            )

    if result.disparities:
        lines.extend(("", "Group disparities"))
    for estimate in result.disparities:
        name = estimate.metric.replace("_", " ").capitalize()
        if estimate.comparison_group is not None:
            name += f" ({estimate.comparison_group} vs {estimate.reference_group})"
        if estimate.value is None:
            lines.append(f"  {name}  Unavailable. {estimate.undefined_reason or ''}".rstrip())
            continue
        lines.append(f"  {name}  {estimate.value:.4g}" + _interval_text(estimate.interval))
    for estimate in result.disparities:
        everyone = estimate.all_groups
        if everyone is None:
            continue
        name = estimate.metric.replace("_", " ").capitalize()
        value = "Unavailable" if everyone.value is None else f"{everyone.value:.4g}"
        lines.append(f"  {name}, every group  {value}" + _interval_text(everyone.interval))
    if result.warnings:
        lines.extend(("", "Warnings", *result.warnings))
    return "\n".join(lines)


def cutoff_text(result: AuditResult) -> str:
    alternatives = result.threshold_results
    if not alternatives:
        return "\n".join(result.warnings)

    settings = result.metadata["threshold_exploration"]
    comparisons = [result, *alternatives]
    labels = ["Baseline", *(f"{settings['operator']} {entry.threshold}" for entry in alternatives)]
    table = [["Metric", *labels]]
    empty = [""] * len(labels)

    def add_estimates(name, estimates):
        values = []
        intervals = []
        for estimate in estimates:
            if estimate is None or estimate.value is None:
                values.append("—")
                intervals.append("—")
                continue
            value = f"{estimate.value:.4g}"
            if isinstance(estimate, RateEstimate):
                value += f" ({estimate.numerator}/{estimate.denominator})"
            values.append(value)
            interval = estimate.interval
            intervals.append("—" if interval is None else f"[{interval.lower:.3g}, {interval.upper:.3g}]")
        table.append([name, *values])
        if any(bounds != "—" for bounds in intervals):
            table.append([f"    {result.metadata['confidence_level'] * 100:g}% interval", *intervals])

    def add_summary(name, summaries):
        table.append([name, *empty])
        counts = [str(summary.row_count) if summary is not None else "—" for summary in summaries]
        table.append(["  Audited rows", *counts])
        for key in summaries[0].rates:
            title = key.upper() if key in {"tpr", "fpr", "fnr"} else key.replace("_", " ").capitalize()
            rates = [summary.rates.get(key) if summary is not None else None for summary in summaries]
            add_estimates(f"  {title}", rates)

    add_summary("Overall", [item.overall for item in comparisons])
    grouped = [
        {tuple(sorted(summary.group_values.items())): summary for summary in item.by_group}
        for item in comparisons
    ]
    for group in grouped[0]:
        name = " / ".join(f"{key} = {value}" for key, value in group)
        add_summary(name, [groups.get(group) for groups in grouped])

    disparities = [
        {
            (estimate.metric, tuple(sorted((estimate.comparison_group or {}).items())),
             tuple(sorted((estimate.reference_group or {}).items()))): estimate
            for estimate in item.disparities
        }
        for item in comparisons
    ]
    if disparities[0]:
        table.append(["Group disparities", *empty])
    for key, estimate in disparities[0].items():
        name = estimate.metric.replace("_", " ").capitalize()
        if estimate.comparison_group is not None:
            name += f" ({estimate.comparison_group} vs {estimate.reference_group})"
        add_estimates(f"  {name}", [estimates.get(key) for estimates in disparities])

    lines = ["Exploratory cutoff comparison"]
    baseline_rule = result.metadata.get("score_rule")
    if baseline_rule is not None:
        lines.append(f"Baseline rule  {baseline_rule['column']} {baseline_rule['operator']} {baseline_rule['cutoff']}")
    lines.append(
        f"Alternatives use {settings['included_rows']:,} scored rows "
        f"out of {result.overall.row_count:,} audited rows."
    )
    lines.extend(("Rates show the numerator and denominator. A dash means unavailable.", ""))
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    lines.extend(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in table
    )

    warning_sets = [set(entry.warnings) for entry in alternatives]
    common = warning_sets[0].intersection(*warning_sets[1:])
    if common:
        shared_warnings = [warning for warning in alternatives[0].warnings if warning in common]
        lines.extend(("", "Warnings for all cutoffs", *shared_warnings))
    for label, alternative in zip(labels[1:], alternatives, strict=True):
        warnings = [warning for warning in alternative.warnings if warning not in common]
        if warnings:
            lines.extend(("", f"Warnings for {label}", *warnings))
    return "\n".join(lines)


def technical_text(explanation: CaseExplanation) -> str:
    evidence = explanation.technical_view
    trace = evidence["decision_trace"]
    lines = [
        f"Predicted class  {trace['predicted_class']}",
        f"Class 1 means {trace['positive_meaning']}.",
    ]
    if trace["score"] is not None:
        label = "Positive-class probability" if trace["score_scale"] == "probability" else "Score"
        lines.append(f"{label}  {trace['score']:.8g}")
    if trace["applied_cutoff"] is None:
        lines.append("Applied cutoff  Unavailable")
    else:
        lines.append(f"Applied rule  score {trace['operator']} {trace['applied_cutoff']:.8g}")
        lines.append(f"Class from rule  {trace['class_from_rule']}")
    if explanation.feature_evidence_message:
        lines.extend(("", explanation.feature_evidence_message))

    attribution = evidence.get("attribution")
    if attribution:
        model = evidence.get("model", {})
        lines.extend(("", f"Model  {model.get('algorithm', model.get('id', 'Fitted classifier'))}"))
        if attribution.get("units") == "log_odds":
            lines.extend((
                "Exact analytical log-odds effects",
                "Reference  Mean transformed training input",
                f"Reference log odds  {attribution['baseline_log_odds']:.8g}",
                f"Reconstructed log odds  {attribution['reconstructed_log_odds']:.8g}",
            ))
            info = evidence.get("attribution_computation")
            if info:
                lines.append(f"Replay and explanation  {info['replay_runtime_ms']:.3f} ms")
            units = "log-odds"
        else:
            budget = attribution.get("computation", {})
            diagnostic = attribution.get("convergence", {})
            orders = attribution["permutations"]
            if budget.get("exact_subsets") is not None:
                method = f"Reference-based Shapley, exact across all {budget['exact_subsets']:,} subsets"
            elif attribution["exact_shapley"]:
                method = f"Reference-based Shapley, exact across all {orders:,} feature orders"
            else:
                method = f"Reference-based Shapley, approximate using {orders:,} feature orders"
            background = attribution.get("background")
            if background and background["source"] != "supplied_reference":
                source = BACKGROUND_SOURCES[background["source"]]
                reference = f"{background['rows']:,} {source}"
                if background["seed"] is not None:
                    reference += f" (seed {background['seed']}, pool {background['pool_rows']:,})"
            else:
                reference = ("First evaluation row" if attribution["reference"] == "first_evaluation_row"
                             else "Supplied reference row")
            row_id = attribution.get("reference_input", {}).get("row_id")
            if row_id is not None:
                reference += f" (row {row_id})"
            lines.extend((
                method,
                f"Reference  {reference}",
                f"Mean reference probability  {attribution['baseline_probability']:.8g}",
                f"Reconstructed probability  {attribution['reconstructed_probability']:.8g}",
            ))
            if background and "group" in background:
                group = ", ".join(f"{name} = {value}" for name, value in background["group"].items())
                lines.append(f"Reference group  {group}")
            if background and background.get("source_row_ids"):
                row_ids = ", ".join(str(value) for value in background["source_row_ids"])
                lines.append(f"Reference source rows  {row_ids}")
            if budget:
                lines.append(f"Hybrid rows scored  {budget['scored_rows']:,} of {budget['limits']['max_score_evaluations']:,} allowed")
                lines.append(f"Attribution runtime  {budget['runtime_ms']:.3f} ms")
            if diagnostic.get("status") in {"converged", "unconverged"}:
                why = diagnostic["stop_reason"].replace("_", " ")
                lines.append(f"Sampling status  {diagnostic['status']} ({why})")
                half_width = diagnostic["max_heuristic_mc_half_width"]
                if half_width is not None:
                    lines.append(f"Largest heuristic Monte Carlo half-width  {100 * half_width:.4g} pp")
            units = "probability"
        lines.extend(("", f"Signed contributions on the {units} scale"))
        lines.extend(
            f"  {item['feature']}   {item['contribution']:+.6g}"
            for item in attribution["ranked_features"]
        )
        quality = evidence.get("data_quality_warnings", ())
        if quality:
            lines.extend(("", "Missing input in the selected case or reference"))
            lines.extend(f"  {warning['feature']}" for warning in quality)
        lines.extend(("", *evidence.get("attribution_limitations", ())))
    return "\n".join(lines)
