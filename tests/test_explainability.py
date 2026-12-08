import sys
from dataclasses import asdict
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from fair_gauge.explainability import CaseEvidenceProvider, CaseExplanation, Model1Explainer


def test_explains_supplied_label_and_missing_model_evidence(sample_result):
    original = sample_result.to_json()
    explanation = sample_result.explain_case({"y_pred": 1})

    assert explanation.level == "prediction_details"
    assert "class 1" in explanation.text
    assert "the original label 'approved'" in explanation.text
    assert "cutoff was unavailable" in explanation.text
    assert explanation.feature_evidence_reason == "no_model_evidence"
    assert "No model evidence is available" in explanation.feature_evidence_message
    assert explanation.technical is None
    assert sample_result.to_json() == original


@pytest.mark.parametrize(("comparison", "expected_class", "relation"), [
    (">=", 1, "at or above"), (">", 0, "above"), ("<=", 1, "at or below"), ("<", 0, "below"),
])
def test_explains_applied_cutoff_on_original_score_scale(sample_result, comparison, expected_class, relation):
    sample_result.metadata["score_rule"] = {"cutoff": 5, "comparison": comparison}
    row = pd.DataFrame({"y_pred": [expected_class], "y_score": [5]}).iloc[0].to_dict()
    explanation = sample_result.explain_case(row)

    assert explanation.level == "decision_rule"
    assert f"score is {relation} 5.0" in explanation.text
    assert f"gives class {expected_class}" in explanation.text
    assert explanation.technical is None


def test_decision_text_preserves_comparison_at_probability_boundary(sample_result):
    sample_result.metadata.update(score_kind="probability", score_rule={"cutoff": 0.5, "comparison": ">="})
    close_score = 0.49999999999999994
    checked = sample_result.explain_case({"y_pred": 0, "y_score": close_score})
    conflicting = sample_result.explain_case({"y_pred": 1, "y_score": close_score})

    assert checked.level == "decision_rule"
    assert str(close_score) in checked.text
    assert conflicting.level == "prediction_details"
    assert "That rule would give class 0" in conflicting.text


def test_optional_score_can_be_displayed_without_attributing_a_cutoff(sample_result):
    sample_result.metadata["score_kind"] = "probability"
    row = pd.DataFrame({"y_pred": [0], "y_score": [0.78]}).iloc[0].to_dict()
    known = sample_result.explain_case(row)
    missing = sample_result.explain_case({"y_pred": 0, "y_score": float("nan")})
    with pytest.raises(ValueError, match="between 0 and 1"):
        sample_result.explain_case({"y_pred": 0, "y_score": 9})

    assert known.level == missing.level == "prediction_details"
    assert "positive-class probability is 0.78" in known.text
    assert "cutoff was unavailable" in known.text
    assert "nan" not in missing.text.casefold()


def test_model_provider_is_optional(sample_result, monkeypatch):
    monkeypatch.setitem(sys.modules, "fairaudit_explainability", None)

    assert sample_result.explain_case({"y_pred": 0}).feature_evidence_reason == "no_model_evidence"
    with pytest.raises(RuntimeError, match="Install the current fairaudit_explainability package"):
        Model1Explainer.from_project(".")


def test_model_provider_passes_row_provenance_and_returns_technical_evidence(sample_result, monkeypatch):
    source = {"model_id": "frozen-model1", "experiment_id": "known-run"}
    sample_result.metadata.update(model_provenance=source, score_kind="probability")
    experiment, service = object(), object()
    captured = []
    module = ModuleType("fairaudit_explainability.workbench")
    module.PredictionDetails = lambda predicted_class, positive_meaning, **kwargs: (predicted_class, kwargs)
    evidence = {
        "model": {"id": "frozen-model1"}, "dataset": {}, "experiment": {},
        "prediction": {"probability": 0.72}, "attribution": {"baseline_log_odds": -0.1},
        "data_quality_warnings": [], "attribution_limitations": [],
        "recorded_inputs": {"test-input": 3},
    }

    def explain(details, *, case_id, source, experiment, service):
        captured.append((details, case_id, source, experiment, service))
        if case_id != "row-a":
            return SimpleNamespace(
                presentation=None, level="prediction_details", text="Recorded prediction.",
                feature_evidence_reason="case_not_found", feature_evidence_message="Check the case ID.",
            )
        return SimpleNamespace(
            level="verified_feature_effects", text="Verified wording.",
            presentation=SimpleNamespace(
                case={"mathematical_evidence": {"payload": evidence, "verification": "model_verified", "sha256": "hash"}},
                explanation=SimpleNamespace(source="deterministic_fallback", fallback_reason="Ollama unavailable."),
            ),
        )

    module.explain_audit_case = explain
    monkeypatch.setitem(sys.modules, "fairaudit_explainability.workbench", module)
    provider = Model1Explainer(experiment, service)
    verified = sample_result.explain_case({"y_pred": 1, "y_score": 0.72, "case_id": "row-a"}, model1=provider)
    missing = sample_result.explain_case({"y_pred": 1, "y_score": 0.72, "case_id": "other-row"}, model1=provider)

    details = (1, {"score": 0.72, "score_kind": "probability", "applied_cutoff": None, "comparison": ">="})
    assert captured[0] == (details, "row-a", source, experiment, service)
    assert verified.level == "verified_feature_effects" and verified.feature_evidence_reason is None
    assert verified.wording_source == "deterministic_fallback"
    assert verified.wording_fallback_reason == "Ollama unavailable."
    assert verified.technical["verification"] == "model_verified"
    assert verified.technical["attribution"] == evidence["attribution"]
    assert "recorded_inputs" not in asdict(verified)["technical"]
    assert missing.feature_evidence_reason == "case_not_found" and missing.technical is None


@pytest.mark.parametrize(("row", "metadata", "message"), [
    ({"y_pred": True}, {}, "normalized y_pred"),
    ({"y_pred": 1, "y_score": float("inf")}, {}, "y_score must be a finite number"),
    ({"y_pred": 1}, {"score_kind": "score", "score_scale": "probability"}, "score_scale and score_kind disagree"),
    ({"y_pred": 1}, {"score_scale": "log_odds"}, "score scale must be"),
    ({"y_pred": 1}, {"score_rule": "risk >= 5"}, "record a cutoff and a comparison"),
    ({"y_pred": 1}, {"score_rule": {"cutoff": 5, "operator": ">=", "comparison": "<"}}, "operator and comparison disagree"),
    ({"y_pred": 1}, {"score_rule": {"cutoff": 5, "operator": "=="}}, "score_rule comparison must be"),
])
def test_unreliable_decision_evidence_is_rejected(sample_result, row, metadata, message):
    sample_result.metadata.update(metadata)
    with pytest.raises(ValueError, match=message):
        sample_result.explain_case(row)


def test_missing_score_preserves_the_recorded_rule_without_claiming_a_replay(sample_result):
    sample_result.metadata.update(
        positive_meaning="  approved by the classifier.  ",
        score_rule={"cutoff": 5, "operator": "<="},
    )
    view = sample_result.explain_case({"y_pred": 1, "y_score": pd.NA})
    trace = view.technical_view["decision_trace"]
    assert view.level == "prediction_details"
    assert "Class 1 means approved by the classifier." in view.text
    assert "A score is needed to check the recorded cutoff of 5.0" in view.text
    assert trace["score"] is trace["class_from_rule"] is trace["rule_matches_prediction"] is None
    assert (trace["applied_cutoff"], trace["operator"]) == (5.0, "<=")


def test_pick_one_fitted_evidence_source_per_case(sample_result):
    with pytest.raises(ValueError, match="Supply one case evidence provider"):
        sample_result.explain_case({"y_pred": 1}, model=object(), model1=object())


@pytest.mark.parametrize("wording_model", [None, "local-test-model"])
def test_frozen_bridge_loads_current_workbench_and_tracks_its_provenance(tmp_path, monkeypatch, wording_model):
    package = ModuleType("fairaudit_explainability")
    workbench = ModuleType("fairaudit_explainability.workbench")
    ollama = ModuleType("fairaudit_explainability.ollama")
    package.workbench = workbench
    source = {"experiment_id": "local-fixture"}
    experiment = SimpleNamespace(bundle=SimpleNamespace(source=source))
    opened = []
    service_names = []
    service = object()

    def open_experiment(path):
        opened.append(path)
        return experiment

    def open_wording_model(name):
        service_names.append(name)
        return service

    workbench.open_experiment = open_experiment
    ollama.LocalOllama = open_wording_model
    monkeypatch.setitem(sys.modules, "fairaudit_explainability", package)
    monkeypatch.setitem(sys.modules, "fairaudit_explainability.workbench", workbench)
    monkeypatch.setitem(sys.modules, "fairaudit_explainability.ollama", ollama)

    with pytest.raises(RuntimeError, match="Install the current fairaudit_explainability package"):
        Model1Explainer.from_project(tmp_path, ollama_model=wording_model)
    workbench.explain_audit_case = object()
    provider = Model1Explainer.from_project(tmp_path, ollama_model=wording_model)

    assert opened == [tmp_path]
    assert service_names == ([] if wording_model is None else [wording_model])
    assert provider._service is (None if wording_model is None else service)
    provenance = provider.provenance
    assert provenance == source
    provenance["experiment_id"] = "changed"
    assert provider.provenance == {"experiment_id": "local-fixture"}

def test_technical_evidence_can_be_read_before_a_decision_trace_is_attached():
    explanation = CaseExplanation(
        "prediction_details", "Review the fitted record.", "case_not_found", "Check the case ID.",
        technical={"verification": "unavailable"},
    )
    assert explanation.technical_view == {
        "level": "prediction_details",
        "verification": "unavailable",
        "feature_evidence_message": "Check the case ID.",
    }


def test_an_incomplete_provider_fails_with_an_explicit_contract_error(sample_result):
    class IncompleteProvider(CaseEvidenceProvider):
        pass

    with pytest.raises(NotImplementedError, match="implement _explain"):
        sample_result.explain_case({"y_pred": 1}, model=IncompleteProvider())
