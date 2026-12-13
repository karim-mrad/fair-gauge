"""Export an audit to strict JSON, a paginated PDF, or a ZIP of PNG charts."""

from collections import Counter
from collections.abc import Callable
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from ..config import GAP_INTERVAL_METHOD_LABELS
from ..explainability import CaseExplanation
from ..model_explanation import ModelExplanation
from ..results import AuditResult, ConfidenceInterval, ThresholdResult
from .interpretation import fairness_findings, review_context
from .plots import audit_plots, cutoff_label, group_label, plot_png


_MARGIN = 44
_WIDTH = A4[0] - 2 * _MARGIN - 12  # The document frame has 6 pt padding on each side.
_INK = colors.HexColor("#182a3a")
_MUTED = colors.HexColor("#52657a")
_HEADER = colors.HexColor("#20374d")
_GRID = colors.HexColor("#dce5ec")
_PALE = colors.HexColor("#f2f6fa")
_NORMAL = "FairGaugeSans"
_BOLD = "FairGaugeSansBold"


def _atomic_export(path: str | Path, write: Callable[[BinaryIO], object]) -> Path:
    target = Path(path)
    stream = NamedTemporaryFile(dir=target.parent, prefix=".fair-gauge-", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            write(stream)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def export_json(result: AuditResult, path: str | Path) -> Path:
    """Save the exact serialized audit, including denominator and provenance data."""
    content = (result.to_json() + "\n").encode("utf-8")
    return _atomic_export(path, lambda stream: stream.write(content))


def export_case(
    path: str | Path, explanation: CaseExplanation, *, source_row: int,
    groups: dict, observed_class: int | None, audit_metadata: dict,
) -> Path:
    """Save the selected baseline case and the provenance of its explanation."""
    if Path(path).suffix.lower() != ".json":
        raise ValueError("Use a .json filename for the case explanation.")
    evidence = {
        "format": "fair-gauge-case",
        "version": 1,
        "audit": {key: audit_metadata[key] for key in (
            "dataset_filename", "dataset_sha256", "source_row_id", "prediction_source", "prediction_column",
            "target_column", "labels", "score_column", "score_scale", "score_rule", "sensitive_bins", "missing_policy",
            "model_provenance", "training_split", "feature_types", "header_repair", "versions",
        ) if key in audit_metadata},
        "source_row_id": source_row,
        "sensitive_groups": groups,
        "observed_class": observed_class,
        "plain_language": explanation.text,
        "technical": explanation.technical_view,
        "feature_evidence_reason": explanation.feature_evidence_reason,
        "wording_source": explanation.wording_source,
    }
    content = (json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    return _atomic_export(path, lambda stream: stream.write(content))


def export_charts(result: AuditResult, path: str | Path) -> Path:
    """Save all applicable charts in one ZIP."""
    def write(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name, figure in audit_plots(result):
                archive.writestr(name, plot_png(figure))
            if not archive.namelist():
                raise ValueError("This audit has no applicable charts.")
    return _atomic_export(path, write)


def _report_styles() -> dict[str, ParagraphStyle]:
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, filename in ((_NORMAL, "DejaVuSans.ttf"), (_BOLD, "DejaVuSans-Bold.ttf")):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    body = ParagraphStyle(
        "AuditBody", fontName=_NORMAL, fontSize=9.5, leading=14, textColor=_INK, spaceAfter=6,
    )
    return {
        "body": body,
        "title": ParagraphStyle(
            "AuditTitle", parent=body, fontName=_BOLD, fontSize=24, leading=29, spaceAfter=12, keepWithNext=True,
        ),
        "heading": ParagraphStyle(
            "AuditHeading", parent=body, fontName=_BOLD, fontSize=13, leading=17,
            spaceBefore=15, spaceAfter=6, keepWithNext=True,
        ),
        "warning": ParagraphStyle("AuditWarning", parent=body, fontSize=9, leading=12, spaceAfter=4),
        "cell": ParagraphStyle("AuditCell", parent=body, fontSize=8.2, leading=11, spaceAfter=0),
        "header": ParagraphStyle(
            "AuditTableHeader", parent=body, fontName=_BOLD, fontSize=8.2, leading=11,
            textColor=colors.white, spaceAfter=0,
        ),
    }


def _paragraph(value: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(value)).replace("\n", "<br/>"), style)


def _add_table(story, styles, title, headers, rows, widths) -> None:
    data = [
        [_paragraph(title, styles["heading"]), *([""] * (len(headers) - 1))],
        [_paragraph(header, styles["header"]) for header in headers],
    ]
    data.extend([_paragraph(value, styles["cell"]) for value in row] for row in rows)
    table = LongTable(
        data, colWidths=[_WIDTH * width for width in widths],
        repeatRows=2, splitInRow=1, hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 1), (-1, 1), _HEADER),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, _PALE]),
        ("SPAN", (0, 0), (-1, 0)),
        ("LEFTPADDING", (0, 0), (-1, 0), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, _GRID),
    ]))
    story.append(table)

def _rule(rule: dict) -> str:
    return f"{rule['column']} {rule['operator']} {rule['cutoff']}"


def _pairs(values: dict) -> str:
    return ", ".join(f"{key} = {value}" for key, value in values.items())


def _run_details(result: AuditResult) -> list[tuple[str, object]]:
    meta = result.metadata
    source = meta.get("prediction_source")
    sources = {
        "supplied_labels": "Supplied CSV labels",
        "score_cutoff": "CSV scores with an explicit cutoff",
        "trained_model": "Model trained on this dataset",
        "imported_model": "Imported fitted model",
    }
    rows = [
        ("Prediction source", sources.get(source, source or "Unavailable")),
        ("Observed outcome column", meta.get("target_column") or "Unavailable"),
    ]
    for field, label in (("dataset_filename", "Input CSV"), ("dataset_sha256", "Input CSV SHA-256")):
        if meta.get(field):
            rows.append((label, meta[field]))
    for field, label in (("prediction_column", "Predicted label column"), ("score_column", "Score column")):
        if meta.get(field) is not None:
            rows.append((label, meta[field]))
    if meta.get("score_column") is not None:
        rows.append(("Score scale", meta.get("score_scale", "score")))
    if meta.get("score_rule"):
        rows.append(("Baseline positive rule", _rule(meta["score_rule"])))
    if meta.get("sensitive_columns"):
        rows.append(("Sensitive attributes", ", ".join(meta["sensitive_columns"])))
    if meta.get("sensitive_bins"):
        rows.append(("Sensitive attribute bins", _pairs(meta["sensitive_bins"])))
    if meta.get("labels"):
        rows.append(("Class mapping", _pairs(meta["labels"])))
    if mapping := meta.get("outcome_mapping"):
        matched, fallback = ("Positive", "Negative") if mapping["rule"] == "other_negative" else ("Negative", "Positive")
        rows.append(("Observed outcome mapping",
                     f"{mapping['label']!r} maps to {matched}. All other nonmissing values map to {fallback}."))
    if meta.get("feature_types"):
        rows.append(("Model features", _pairs(meta["feature_types"])))
    if meta.get("missing_policy"):
        rows.append(("Required missing values", meta["missing_policy"]["missing_required"]))
    if meta.get("dropped_columns"):
        rows.append(("Dropped columns", ", ".join(meta["dropped_columns"])))
    if meta.get("reference_group") is not None:
        rows.append(("Reference group", group_label(meta["reference_group"])))
    if meta.get("confidence_level") is not None:
        rows.append(("Confidence level", f"{100 * meta['confidence_level']:g}%"))
    if meta.get("review_limit_pp") is not None:
        rows.append(("Fairness review limit", f"{meta['review_limit_pp']:g} percentage points"))
    method = meta.get("gap_interval_method")
    if method in GAP_INTERVAL_METHOD_LABELS:
        rows.append(("Overall gap intervals", GAP_INTERVAL_METHOD_LABELS[method]))
    if meta.get("exclude_low_support") is not None:
        rows.append(("Low-support rates in overall gaps",
                     "Left out (gap over every group shown separately)" if meta["exclude_low_support"]
                     else "Included"))
    for field, label in (
        ("min_group_size", "Minimum group size"), ("min_metric_denominator", "Minimum rate denominator"),
        ("bootstrap_n_resamples", "Bootstrap draws"), ("random_state", "Audit seed"),
    ):
        if meta.get(field) is not None:
            rows.append((label, meta[field]))
    model = meta.get("model_provenance") or {}
    for field, label in (
        ("algorithm", "Model algorithm"), ("scikit_learn_version", "scikit-learn version"),
        ("artifact_sha256", "Imported model SHA-256"),
    ):
        if model.get(field):
            rows.append((label, model[field]))
    split = meta.get("training_split")
    if split:
        rows.append((
            "Training split",
            f"{split['training_rows']:,} training and {split['held_out_rows']:,} held-out rows. "
            f"Model seed {split['model_seed']}. Stratified {split['stratified']}.",
        ))
    if meta.get("versions"):
        rows.append(("Audit software versions", _pairs(meta["versions"])))
    return rows


def _interval_text(interval: ConfidenceInterval | None, reason: str | None) -> str:
    if interval is None:
        return reason or "n/a"
    method = interval.method.replace("_", " ")
    return f"[{interval.lower:.4g}, {interval.upper:.4g}] ({interval.level * 100:g}% {method})"


def _metric_name(key: str) -> str:
    prefix, _, suffix = key.partition("_")
    if prefix in {"tpr", "fpr", "fnr"}:
        return f"{prefix.upper()} {suffix}".replace("_", " ").rstrip()
    return key.replace("_", " ").capitalize()


def _rate_rows(summary):
    for key, estimate in summary.rates.items():
        value = "n/a" if estimate.value is None else f"{estimate.value:.4g}"
        yield (
            _metric_name(key), value, f"{estimate.numerator:,}/{estimate.denominator:,}",
            _interval_text(estimate.interval, estimate.undefined_reason),
        )


def _add_measurements(story, styles, result: AuditResult | ThresholdResult, scope: str = "") -> None:
    _add_table(
        story, styles, f"Overall performance{scope}", ["Metric", "Estimate", "Count", "Interval or reason"],
        _rate_rows(result.overall), (0.32, 0.13, 0.15, 0.40),
    )
    if result.by_group:
        group_rows = (
            (group_label(summary.group_values), f"{summary.row_count:,}", *row)
            for summary in result.by_group for row in _rate_rows(summary)
        )
        _add_table(
            story, styles, f"Group performance{scope}",
            ["Group", "Rows", "Metric", "Estimate", "Count", "Interval or reason"],
            group_rows, (0.21, 0.08, 0.15, 0.11, 0.14, 0.31),
        )
    if result.disparities:
        rows = []
        for estimate in result.disparities:
            direction = (
                "Larger of TPR and FPR gaps" if estimate.metric == "equalized_odds_difference"
                else "Highest minus lowest group rate"
            )
            if estimate.comparison_group is not None:
                operator = "divided by" if estimate.is_ratio else "minus"
                direction = (
                    f"{group_label(estimate.comparison_group)} {operator} {group_label(estimate.reference_group)}"
                )
            info = estimate.bootstrap_metadata or {}
            reason = estimate.undefined_reason or info.get("interval_unavailable_reason")
            value = "n/a" if estimate.value is None else f"{estimate.value:.4g}{'×' if estimate.is_ratio else ''}"
            if estimate.excluded_rates:
                direction += ", low-support rates left out"
            rows.append((
                _metric_name(estimate.metric), direction, value,
                _interval_text(estimate.interval, reason),
            ))
            everyone = estimate.all_groups
            if everyone is not None:
                rows.append((
                    _metric_name(estimate.metric), "Every group, including low-support rates",
                    "n/a" if everyone.value is None else f"{everyone.value:.4g}",
                    _interval_text(everyone.interval, everyone.undefined_reason),
                ))
        _add_table(
            story, styles, f"Group disparities{scope}", ["Metric", "Comparison", "Estimate", "Interval or reason"],
            rows, (0.26, 0.26, 0.11, 0.37),
        )
        left_out = [
            (_metric_name(estimate.metric), group_label(item.group_values), _metric_name(item.rate),
             f"{item.denominator:,}")
            for estimate in result.disparities for item in estimate.excluded_rates or ()
        ]
        if left_out:
            _add_table(
                story, styles, f"Rates left out of the overall gaps{scope}", ["Gap", "Group", "Rate", "Cases"],
                left_out, (0.30, 0.36, 0.20, 0.14),
            )
        evidence = next((estimate.component_rates for estimate in result.disparities
                         if estimate.metric == "equalized_odds_difference"), None)
        if evidence:
            component_rows = []
            for group in evidence:
                values = []
                for key in ("tpr", "fpr"):
                    rate = group.rates.get(key)
                    count = "n/a" if rate is None else f"{rate.numerator:,}/{rate.denominator:,}"
                    value = "n/a" if rate is None or rate.value is None else f"{rate.value:.1%}"
                    values.extend((count, value))
                component_rows.append((group_label(group.group_values), *values))
            _add_table(
                story, styles, f"Equalized odds counts by group{scope}",
                ["Group", "TP / observed positives", "Recall", "FP / observed negatives", "FPR"],
                component_rows, (0.32, 0.21, 0.13, 0.21, 0.13),
            )


def _add_warnings(story, styles, result: AuditResult) -> None:
    if not result.threshold_results:
        if result.warnings:
            story.append(_paragraph("Warnings", styles["heading"]))
            story.extend(_paragraph(warning, styles["warning"]) for warning in result.warnings)
        return

    runs = [
        ("Baseline", result.warnings),
        *((cutoff_label(result, entry.threshold), entry.warnings) for entry in result.threshold_results),
    ]
    scope_by_warning = {}
    for label, warnings in runs:
        for warning in dict.fromkeys(warnings):
            scope_by_warning.setdefault(warning, []).append(label)
    if scope_by_warning:
        rows = (
            ("All runs" if len(scopes) == len(runs) else ", ".join(scopes), warning)
            for warning, scopes in scope_by_warning.items()
        )
        _add_table(story, styles, "Warnings", ["Applies to", "Recorded warning"], rows, (0.21, 0.79))

def _add_charts(story, styles, result: AuditResult) -> None:
    first = True
    for _, figure in audit_plots(result):
        if first:
            story.append(_paragraph("Charts", styles["heading"]))
            first = False
        chart = Image(BytesIO(plot_png(figure)))
        chart.drawWidth = _WIDTH
        chart.drawHeight = _WIDTH * chart.imageHeight / chart.imageWidth
        chart.hAlign = "LEFT"
        story.extend((chart, Spacer(1, 12)))


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(_GRID)
    canvas.line(_MARGIN, 35, A4[0] - _MARGIN, 35)
    canvas.setFont(_NORMAL, 8)
    canvas.setFillColor(_MUTED)
    canvas.drawString(_MARGIN, 23, "FairGauge")
    canvas.drawRightString(A4[0] - _MARGIN, 23, f"Page {doc.page}")
    canvas.restoreState()


def _build_pdf(result: AuditResult, stream: BinaryIO, *, model_summary: ModelExplanation | None = None) -> None:
    styles = _report_styles()
    story = []
    story.append(_paragraph("FairGauge audit report", styles["title"]))
    meta = result.metadata
    excluded = meta.get("excluded_rows", ())
    audited_noun = "row" if result.overall.row_count == 1 else "rows"
    excluded_noun = "row" if len(excluded) == 1 else "rows"
    story.append(_paragraph(
        f"{result.overall.row_count:,} {audited_noun} audited. {len(excluded):,} input {excluded_noun} excluded.",
        styles["body"],
    ))
    findings = fairness_findings(result)
    if findings:
        story.append(_paragraph("What the audit found", styles["heading"]))
        story.append(_paragraph(review_context(result), styles["body"]))
        for finding in findings:
            story.append(_paragraph(f"{finding.title} · {finding.status}", styles["heading"]))
            story.append(_paragraph(finding.text, styles["body"]))
    if model_summary is not None:
        story.append(_paragraph("Global model explanation", styles["heading"]))
        story.append(_paragraph(model_summary.text, styles["body"]))
    _add_table(story, styles, "Run details", ["Setting", "Recorded value"], _run_details(result), (0.29, 0.71))
    if excluded:
        reasons = Counter(reason for row in excluded for reason in row["reasons"])
        _add_table(
            story, styles, "Input exclusions", ["Recorded reason", "Affected rows"], reasons.items(), (0.8, 0.2),
        )
        story.append(_paragraph(
            "A row can have more than one exclusion reason. JSON lists the affected source row IDs.",
            styles["body"],
        ))

    _add_measurements(story, styles, result)
    if result.threshold_results:
        story.append(_paragraph("Exploratory cutoff comparisons", styles["heading"]))
        exploration = meta.get("threshold_exploration", {})
        if exploration.get("included_rows") is not None:
            story.append(_paragraph(
                f"Alternatives use {exploration['included_rows']:,} scored rows out of "
                f"{result.overall.row_count:,} audited rows. Score scale {exploration['score_scale']}.",
                styles["body"],
            ))
        for entry in result.threshold_results:
            label = cutoff_label(result, entry.threshold)
            story.append(_paragraph(
                f"Positive when score {label} ({entry.overall.row_count:,} rows)",
                styles["heading"],
            ))
            _add_measurements(story, styles, entry, scope=f" at {label}")

    story.append(_paragraph("Methods and limitations", styles["heading"]))
    methods = [
        "Each rate uses its recorded numerator and denominator. Wilson intervals describe uncertainty "
        "for binomial rates. Pairwise Newcombe intervals compare rates from disjoint groups.",
        "Overall bootstrap gaps use group-level binomial count draws. For pairwise rate ratios, seeded "
        "multinomial draws let the numerator and its eligible denominator vary within each fixed-size group. "
        "A zero reference rate leaves the ratio undefined.",
        "n/a marks an unavailable estimate or interval. Cutoff comparisons are exploratory and use the available scores.",
    ]
    if meta.get("exclude_low_support"):
        methods.append(
            "An overall gap is the highest group rate minus the lowest. Small groups push it upward, because a "
            f"rate on a few cases moves in large steps. Rates with fewer than {meta.get('min_metric_denominator', 1):,} "
            "cases are left out of each overall gap. The gap over every group is reported next to it with "
            "adjusted exact binomial limits."
        )
    methods.append(
        "When a group rate is 0% or 100%, the bootstrap has no spread to draw from, so that gap uses "
        "adjusted exact binomial limits instead."
    )
    if meta.get("gap_interval_method") == "bonferroni_clopper_pearson":
        methods.append(
            "Adjusted exact binomial limits use a Bonferroni adjustment across the rates for each overall gap. "
            "They assume independent observations within the relevant strata. Sparse cells can give wide intervals."
        )
    if result.overall.confusion_counts is None:
        methods.append("Observed outcomes were unavailable. Selection rates and applicable group comparisons are reported.")
    story.extend(_paragraph(text, styles["body"]) for text in methods)
    _add_charts(story, styles, result)
    _add_warnings(story, styles, result)

    doc = SimpleDocTemplate(
        stream, pagesize=A4, title="FairGauge audit report", author="FairGauge",
        leftMargin=_MARGIN, rightMargin=_MARGIN, topMargin=_MARGIN, bottomMargin=_MARGIN + 5,
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def export_pdf(result: AuditResult, path: str | Path, *, model_summary: ModelExplanation | None = None) -> Path:
    """Save a paginated report and its applicable audit charts."""
    if model_summary is not None and model_summary.audited_rows != result.overall.row_count:
        raise ValueError("The global explanation must cover the same audit population as the report.")
    return _atomic_export(path, lambda stream: _build_pdf(result, stream, model_summary=model_summary))
