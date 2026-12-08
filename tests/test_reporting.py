"""Check report contents and the data passed into the figures."""

from dataclasses import replace
import json
from zipfile import ZipFile

import pandas as pd
import pytest
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from skops.io import dump

from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.gui.presentation import audit_text, cutoff_text
from fair_gauge.reporting.exporter import export_charts, export_json, export_pdf
from fair_gauge.reporting.plots import audit_plots
from fair_gauge.results import AuditResult, PerformanceSummary, RateEstimate, ThresholdResult
from fair_gauge.workflows import audit_csv, import_and_audit, train_and_audit


def _example_audit():
    data = pd.DataFrame({
        "district": ["North & West", "North & West", "South", "South"] * 2 + ["South"],
        "channel": ["App", "Office"] * 4 + ["App"],
        "actual": [0, 1, 1, 0, 0, 1, 0, 1, 1],
        "score": [0.2, 0.6, 0.4, 0.8, 0.1, 0.9, 0.5, 0.7, None],
    })
    config = AuditConfig(
        sensitive_columns=["district", "channel"], target_column="actual",
        score_column="score", score_scale="probability", score_cutoff=0.5, score_operator=">=",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    run = audit_csv(data, config, n_resamples=40)
    return run.compare_cutoffs([0.4, 0.7], operator=">=")


def _text(path):
    return "\n".join(page.extract_text() for page in PdfReader(path).pages)


def test_pdf_and_json_match_the_desktop_result(tmp_path):
    result = _example_audit()
    json_path = export_json(result, tmp_path / "audit.json")
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported == json.loads(result.to_json())
    assert [item["threshold"] for item in exported["threshold_results"]] == [0.4, 0.7]
    assert exported["metadata"]["excluded_rows"][0]["source_row_id"] == 9
    assert exported["metadata"]["excluded_rows"][0]["reasons"] == ["missing score"]

    path = export_pdf(result, tmp_path / "audit.pdf")
    text = _text(path)
    assert "8 audited rows" in audit_text(result)
    assert "0.625 (5/8)" in " ".join(audit_text(result).split())
    assert "Alternatives use 8 scored rows out of 8 audited rows" in cutoff_text(result)
    assert "8 rows audited. 1 input row excluded" in text
    assert "Baseline positive rule" in text and "score >= 0.5" in text
    assert "North & West" in text and "missing score" in text
    assert "0.625" in text and "5/8" in text
    assert "Positive when score >= 0.4 (8 rows)" in text
    assert "Positive when score >= 0.7 (8 rows)" in text
    assert "Audit software versions" in text and "Methods and limitations" in text
    assert "Page 1" in text


def test_plots_use_the_recorded_counts_rates_and_cutoffs(tmp_path):
    result = _example_audit()
    figures = dict(audit_plots(result))
    assert list(figures) == [
        "confusion-matrix.png", "intersection-selection-rates.png", "cutoff-comparison.png",
    ]
    matrix = figures["confusion-matrix.png"].axes[0].images[0].get_array()
    counts = result.overall.confusion_counts
    assert matrix.tolist() == [
        [counts.true_negatives, counts.false_positives],
        [counts.false_negatives, counts.true_positives],
    ]
    groups = figures["intersection-selection-rates.png"].axes[0]
    labels = [tick.get_text() for tick in groups.get_yticklabels()]
    assert all("n=2" in label for label in labels)
    assert len(set(labels)) == 4
    assert any("North & West" in label and "channel = App" in label for label in labels)
    cutoffs = figures["cutoff-comparison.png"].axes[0]
    assert [tick.get_text() for tick in cutoffs.get_xticklabels()] == [
        "Baseline\nn=8", ">= 0.4\nn=8", ">= 0.7\nn=8",
    ]
    selection, = [line for line in cutoffs.lines if line.get_label() == "Selection rate"]
    assert selection.get_ydata().tolist() == [
        entry.overall.rates["selection_rate"].value for entry in (result, *result.threshold_results)
    ]
    chart_path = export_charts(result, tmp_path / "charts.zip")
    with ZipFile(chart_path) as archive:
        assert archive.namelist() == list(figures)
        assert all(archive.read(name).startswith(b"\x89PNG\r\n\x1a\n") for name in archive.namelist())


def _audit_without_outcomes():
    data = pd.DataFrame({"district": ["North", "North"], "classification": [1, 0]})
    config = AuditConfig(sensitive_columns=["district"], prediction_column="classification")
    return audit_csv(data, config, n_resamples=40).result


def test_targetless_report_and_long_warnings_paginate(tmp_path):
    result = _audit_without_outcomes()
    warnings = [
        f"Test warning {index:03d}. Review the recorded group size and the metric denominator before comparison."
        for index in range(130)
    ]
    result = replace(result, warnings=[*result.warnings, *warnings])
    assert [name for name, _ in audit_plots(result)] == ["subgroup-selection-rates.png"]
    pdf = export_pdf(result, tmp_path / "targetless.pdf")
    pages = [page.extract_text() for page in PdfReader(pdf).pages]
    assert len(pages) >= 4
    assert not any("Confusion matrix" in page for page in pages)
    assert any("Observed outcomes were unavailable" in page for page in pages)
    assert any("At least two groups are required" in page for page in pages)
    warning_pages = [i for i, page in enumerate(pages) if "Test warning" in page]
    assert len(warning_pages) > 1
    assert "Test warning 000" in pages[warning_pages[0]]
    assert "Test warning 129" in pages[warning_pages[-1]]


def test_failed_exports_keep_the_previous_files(tmp_path):
    result = _audit_without_outcomes()
    json_path = tmp_path / "audit.json"
    charts_path = tmp_path / "charts.zip"
    for path in (json_path, charts_path):
        path.write_bytes(b"existing file")
    invalid_json = replace(result, metadata={"non_finite": float("nan")})
    with pytest.raises(ValueError):
        export_json(invalid_json, json_path)
    with pytest.raises(ValueError, match="no applicable charts"):
        export_charts(replace(result, by_group=[]), charts_path)
    for path in (json_path, charts_path):
        assert path.read_bytes() == b"existing file"

    destination_directory = tmp_path / "destination.json"
    destination_directory.mkdir()
    with pytest.raises(OSError):
        export_json(result, destination_directory)
    assert destination_directory.is_dir()
    assert not list(tmp_path.glob(".fair-gauge-*.tmp"))


def test_reports_identify_trained_and_imported_models(tmp_path):
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"] * 4,
        "amount": [i * 2 for i in range(16)],
        "actual": [0, 1] * 8,
    })
    config = AuditConfig(
        sensitive_columns=["district"], target_column="actual", feature_columns=["amount"],
    )
    trained = train_and_audit(
        data, config, algorithm="Logistic Regression",
        feature_types={"amount": "numeric"}, held_out_fraction=0.25, n_resamples=40,
    )
    trained_text = _text(export_pdf(trained.result, tmp_path / "trained.pdf"))
    assert "Model trained on this dataset" in trained_text
    assert "LogisticRegression" in trained_text
    assert "12 training and 4 held-out rows" in trained_text
    assert "scikit-learn version" in trained_text

    artifact = tmp_path / "model.skops"
    dump(LogisticRegression().fit(data[["amount"]], data["actual"]), artifact)
    imported = import_and_audit(data, config, path=artifact, feature_types={}, n_resamples=40)
    imported_text = _text(export_pdf(imported.result, tmp_path / "imported.pdf"))
    assert "Imported fitted model" in imported_text
    assert "Imported model SHA-256" in imported_text
    assert imported.result.metadata["model_provenance"]["artifact_sha256"] in imported_text

    metadata = imported.result.metadata
    widest_digest = "8" * 64
    provenance = {**metadata["model_provenance"], "artifact_sha256": widest_digest}
    wide_report = replace(imported.result, metadata={**metadata, "model_provenance": provenance})
    assert widest_digest in _text(export_pdf(wide_report, tmp_path / "wide-digest.pdf"))


def test_charts_paginate_groups_and_cutoffs_without_dropping_cases():
    groups = [f"Population with a descriptive category label {index:02d}" for index in range(11)]
    data = pd.DataFrame({"district": groups, "risk": list(range(11))})
    config = AuditConfig(
        sensitive_columns=["district"], score_column="risk", score_cutoff=5, score_operator=">=",
    )
    run = audit_csv(data, config, n_resamples=20)
    figs = dict(audit_plots(run.compare_cutoffs(list(range(7)), operator=">=")))
    assert list(figs) == [
        "subgroup-selection-rates-01.png", "subgroup-selection-rates-02.png",
        "cutoff-comparison-01.png", "cutoff-comparison-02.png",
    ]
    group_labels = [
        tick.get_text()
        for name, figure in figs.items() if name.startswith("subgroup")
        for tick in figure.axes[0].get_yticklabels()
    ]
    assert len(set(group_labels)) == 11
    assert all(f"{index:02d} (n=1)" in label for index, label in enumerate(group_labels))
    cutoff_labels = [
        tick.get_text()
        for name, figure in figs.items() if name.startswith("cutoff")
        for tick in figure.axes[0].get_xticklabels() if "Baseline" not in tick.get_text()
    ]
    assert cutoff_labels == [f">= {cutoff}\nn=11" for cutoff in range(7)]

def test_reports_preserve_bins_and_dropped_column_provenance(tmp_path):
    data = pd.DataFrame({
        "age": [20, 21, 50, 51], "prediction": [0, 1, 0, 1], "unused": [None] * 4,
    })
    config = AuditConfig(
        sensitive_columns=["age"], sensitive_bins={"age": [18, 40, 100]},
        prediction_column="prediction", missing_data=MissingDataPolicy(drop_columns=["unused"]),
    )
    result = audit_csv(data, config, n_resamples=20).result
    report = _text(export_pdf(result, tmp_path / "binned-report.pdf"))
    assert "Sensitive attribute bins" in report
    assert "age = [18, 40, 100]" in report
    assert "Dropped columns unused" in report


def test_optional_report_fields_stay_absent_in_a_partial_audit(tmp_path):
    valid_rate = RateEstimate(numerator=1, denominator=2, value=0.5)
    unknown_rate = RateEstimate(numerator=0, denominator=0, value=None)
    overall = PerformanceSummary(2, {"selection_rate": valid_rate})
    result = AuditResult(overall, metadata={})
    summary = _text(export_pdf(result, tmp_path / "summary.pdf"))
    assert "Overall performance" in summary
    assert "Group performance" not in summary
    assert "Group disparities" not in summary
    assert "Warnings" not in summary
    assert "Selection rate" in audit_text(result)
    assert cutoff_text(replace(result, warnings=["Scores are required."])) == "Scores are required."
    with pytest.raises(FileNotFoundError):
        export_json(result, tmp_path / "missing-folder" / "audit.json")

    groups = [
        PerformanceSummary(2, {"selection_rate": valid_rate}, group_values={"district": "North"}),
        PerformanceSummary(0, {"selection_rate": unknown_rate}, group_values={"district": "South"}),
    ]
    alternative = ThresholdResult(0.12345678901234568, overall, by_group=groups)
    metadata = {"confidence_level": 0.95, "threshold_exploration": {"operator": ">="}}
    compared = replace(result, metadata=metadata, by_group=groups, threshold_results=[alternative])
    pdf = _text(export_pdf(compared, tmp_path / "partial-comparison.pdf"))
    assert "Exploratory cutoff comparisons" in pdf
    assert "Warnings" not in pdf
    comparison = cutoff_text(replace(compared, metadata={
        "confidence_level": 0.95, "threshold_exploration": {"operator": ">=", "included_rows": 2},
    }))
    assert "Baseline" in comparison
    assert "Group disparities" not in comparison and "Warnings" not in comparison
    charts = dict(audit_plots(compared))
    assert "Unavailable" in [text.get_text() for text in charts["subgroup-selection-rates.png"].axes[0].texts]
    cutoff_ticks = charts["cutoff-comparison.png"].axes[0].get_xticklabels()
    assert cutoff_ticks[1].get_text().splitlines()[0].endswith("...")
