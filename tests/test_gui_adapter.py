from dataclasses import replace
import hashlib
import json

import pytest
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from skops.io import dump

from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.gui import engine_adapter
from fair_gauge.io.model_loader import inspect_model
from fair_gauge.io.validation import validate_dataset
from fair_gauge.reporting.exporter import export_pdf


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "applications.csv"
    path.write_text(
        "Decision,Outcome,Score,Region,Age\n"
        "Yes,Yes,0.8,East,26\nNo,No,,East,32\n"
        "Yes,Yes,0.2,West,45\nYes,No,0.7,West,52\n"
        "No,No,0.1,,\n", encoding="utf-8",
    )
    return engine_adapter.open_and_profile(path)


def test_retention_counts_each_row_once_and_preserves_optional_scores(dataset):
    config = AuditConfig(
        ["Region", "Age"], prediction_column="Decision", score_column="Score",
        positive_label="Yes", negative_label="No",
    )
    retention = engine_adapter.preview_retention(dataset, config)
    assert retention.affected == 1
    assert retention.reasons == {"missing Region": 1, "missing Age": 1}
    assert retention.missing_optional_scores == 1
    with pytest.raises(ValueError, match="missing required"):
        validate_dataset(dataset.data, config)


def test_export_preserves_baseline_breakdowns_and_exploration(tmp_path, dataset):
    config = AuditConfig(
        ["Region", "Age"], prediction_column="Decision", target_column="Outcome",
        score_column="Score", score_scale="probability", positive_label="Yes", negative_label="No",
        sensitive_bins={"Age": [20, 40, 70]}, confidence_level=.9, review_limit_pp=10,
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    run = engine_adapter.run_existing_engine(dataset, config, validate_dataset(dataset.data, config))
    assert set(run.breakdowns) == {("Region",), ("Age",), ("Region", "Age")}
    east, west = run.breakdowns[("Region",)].by_group
    pair = engine_adapter.compare_groups(east, west, config.confidence_level)
    assert pair["selection_rate"].value == -.5
    assert pair["selection_rate"].interval.level == .9
    assert pair["ratio"].value == .5

    exploratory = engine_adapter.explore_cutoff(run, ("Region",), .736, ">=")
    output = tmp_path / "report.json"
    engine_adapter.save_report(output, run, ("Region",), west, east, exploratory)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["metadata"]["reference_group"] == {"Region": "West"}
    assert report["metadata"]["dataset_sha256"] == hashlib.sha256(dataset.path.read_bytes()).hexdigest()
    assert report["metadata"]["review_limit_pp"] == 10
    assert report["metadata"]["score_rule"] is None
    assert report["overall"]["row_count"] == 4
    assert report["overall"]["rates"]["selection_rate"]["numerator"] == 3
    assert report["threshold_results"][0]["threshold"] == .736
    assert report["threshold_results"][0]["overall"]["row_count"] == 3
    assert report["threshold_results"][0]["overall"]["rates"]["selection_rate"]["numerator"] == 1
    baseline_estimates = {estimate["metric"]: estimate for estimate in report["disparities"]}
    assert baseline_estimates["accuracy_ratio"]["value"] == 2
    assert baseline_estimates["fpr_ratio"]["value"] == 0
    assert baseline_estimates["fnr_ratio"]["value"] is None
    assert "zero FNR" in baseline_estimates["fnr_ratio"]["undefined_reason"]
    equalized_odds = baseline_estimates["equalized_odds_difference"]["component_rates"]
    assert equalized_odds[0]["group_values"] == {"Region": "East"}
    assert equalized_odds[0]["rates"]["tpr"]["numerator"] == 1
    assert equalized_odds[0]["rates"]["fpr"]["denominator"] == 1
    alternate_estimates = {estimate["metric"]: estimate for estimate in report["threshold_results"][0]["disparities"]}
    assert alternate_estimates["accuracy_ratio"]["value"] == 2
    assert report["metadata"]["threshold_exploration"]["reference_group"] == {"Region": "West"}


def test_pdf_export_includes_fairness_summary_and_fitted_explanation(tmp_path, dataset):
    config = AuditConfig(
        ["Region"], target_column="Outcome", positive_label="Yes", negative_label="No",
        feature_columns=["Age"], review_limit_pp=5,
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    run = engine_adapter.run_model_engine(dataset, config, engine_adapter.ModelSettings({"Age": "numeric"}, .5))
    reference = run.breakdowns[("Region",)].by_group[0]
    path = tmp_path / "report.pdf"
    engine_adapter.save_report(path, run, ("Region",), reference, None, None, writer=export_pdf)
    text = " ".join(" ".join(page.extract_text().split()) for page in PdfReader(path).pages)
    assert "What the audit found" in text
    assert "The review limit is 5 percentage points" in text
    assert "Global model explanation" in text
    assert "1 verified case from 1 selected audit row" in text
    assert f"Input CSV SHA-256 {dataset.sha256}" in text


def test_case_exports_keep_the_baseline_trace_and_source_row(tmp_path, dataset):
    config = AuditConfig(
        ["Region"], prediction_column="Decision", score_column="Score", positive_label="Yes",
        negative_label="No", missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    run = engine_adapter.run_existing_engine(dataset, config, validate_dataset(dataset.data, config))
    exploratory = engine_adapter.explore_cutoff(run, ("Region",), .9, ">=")
    assert exploratory.threshold_results[0].overall.rates["selection_rate"].numerator == 0
    case = run.explain(1)
    report = run.save_case(tmp_path / "case.json", 1, case)
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["source_row_id"] == 1
    assert document["audit"]["dataset_filename"] == dataset.path.name
    assert document["audit"]["dataset_sha256"] == dataset.sha256
    assert document["audit"]["score_rule"] is None
    assert document["sensitive_groups"] == {"Region": "East"}
    assert document["technical"]["decision_trace"]["score"] == .8
    assert document["technical"]["decision_trace"]["predicted_class"] == 1
    assert document["plain_language"] == case.text
    assert document["observed_class"] is None
    with pytest.raises(ValueError, match="outside this audit"):
        run.explain(5)


def test_desktop_model_runs_keep_scored_rows_and_provenance(tmp_path, dataset):
    config = AuditConfig(
        ["Region"], target_column="Outcome", feature_columns=["Age"], positive_label="Yes",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    retention = engine_adapter.preview_retention(dataset, config, require_prediction=False)
    assert retention.affected == 1
    assert retention.reasons == {"missing Region": 1}
    run = engine_adapter.run_model_engine(
        dataset, config, engine_adapter.ModelSettings({"Age": "numeric"}, .55, held_out_fraction=.5),
    )
    assert len(run.rows) == 2
    assert set(run.rows.index) <= {1, 2, 3, 4}
    assert sum(group.row_count for group in run.baseline.by_group) == 2
    assert run.config.score_scale == "probability"
    case = run.explain(int(run.rows.index[0]))
    assert case.technical_view["attribution"]["units"] == "probability"
    assert case.technical_view["decision_trace"]["applied_cutoff"] == .55
    alternative = engine_adapter.explore_cutoff(run, ("Region",), .25, ">")
    assert alternative.threshold_results[0].overall.row_count == 2

    features = dataset.data.loc[:3, ["Age"]].astype(float)
    model = LogisticRegression().fit(features, [0, 0, 1, 1])
    path = tmp_path / "model.skops"
    dump(model, path)
    artifact = engine_adapter.ModelArtifact(path, *inspect_model(path))
    settings = engine_adapter.ModelSettings({"Age": "numeric"}, None, artifact=artifact)
    imported = engine_adapter.run_model_engine(
        dataset, replace(config, target_column=None, positive_label="0"), settings,
    )
    assert imported.rows.index.tolist() == [1, 2, 3, 4]
    assert imported.rows["y_pred"].tolist() == (model.predict(features) == 0).astype(int).tolist()
    selected = imported.explain(3)
    report = imported.save_case(tmp_path / "imported-case.json", 3, selected)
    evidence = json.loads(report.read_text(encoding="utf-8"))
    assert evidence["audit"]["model_provenance"]["artifact_sha256"] == artifact.digest
    assert evidence["technical"]["verification"] == "fitted_model_replayed"

    dump(LogisticRegression().fit(features, [1, 1, 0, 0]), path)
    with pytest.raises(ValueError, match="model file changed"):
        engine_adapter.run_model_engine(dataset, replace(config, positive_label="0"), settings)
