from copy import deepcopy
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from fair_gauge.gui.presentation import technical_text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from skops import io

from fair_gauge.config import AuditConfig
from fair_gauge.core.performance import summarize_performance
from fair_gauge.fitted_explainability import AttributionLimits, FittedModelExplainer
from fair_gauge.io.loader import load_csv
from fair_gauge.io.validation import validate_dataset
from fair_gauge.results import AuditResult


def _scientific_view(technical):
    evidence = deepcopy(technical)
    runtime = evidence["attribution"]["computation"].pop("runtime_ms")
    assert runtime >= 0
    return evidence


def test_csv_workflow_has_both_views_from_real_validation_metadata(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("district,score,decision\nNorth,0.5,approved\nSouth,0.8,denied\n")
    config = AuditConfig(
        sensitive_columns=["district"], target_column="decision",
        positive_label="approved", negative_label="denied",
        score_column="score", score_cutoff=0.5, score_operator="<=", score_scale="probability",
    )
    validated = validate_dataset(load_csv(path), config)
    rows = validated.evaluation_rows
    audit = AuditResult(summarize_performance(rows), validated.metadata)
    view = audit.explain_case(rows.iloc[0].to_dict())
    assert view.level == "decision_rule"
    assert "positive-class probability" in view.text
    assert "at or below 0.5" in view.text
    assert view.technical_view["decision_trace"] == {
        "predicted_class": 1, "positive_meaning": "the original label 'approved'",
        "score": 0.5, "score_scale": "probability", "applied_cutoff": 0.5,
        "operator": "<=", "class_from_rule": 1, "rule_matches_prediction": True,
    }
    assert "No model evidence is available" in view.technical_view["feature_evidence_message"]
    assert "attribution" not in view.technical_view
    json.dumps(view.technical_view, allow_nan=False)


def test_csv_supplied_labels_do_not_claim_an_exploratory_cutoff():
    config = AuditConfig(
        sensitive_columns=["district"], target_column=None, prediction_column="label",
        positive_label="approved", negative_label="denied",
        score_column="score", score_cutoff=0.5, score_operator=">=", score_scale="probability",
    )
    validated = validate_dataset(pd.DataFrame({"district": ["North"], "label": ["approved"], "score": [0.25]}), config)
    rows = validated.evaluation_rows
    result = AuditResult(summarize_performance(rows), validated.metadata)
    view = result.explain_case(rows.iloc[0].to_dict())
    trace = view.technical_view["decision_trace"]
    assert view.level == "prediction_details" and trace["score"] == 0.25
    assert trace["applied_cutoff"] is trace["rule_matches_prediction"] is None


@pytest.fixture
def inputs():
    train = pd.DataFrame({"balance": [0, 1, 2, 3, 4, 5], "years": [1, 0, 0, 1, 0, 1]})
    labels = ["denied", "denied", "denied", "approved", "approved", "approved"]
    evaluate = pd.DataFrame({"balance": [4, 1], "years": [1, 0]}, index=[31, 46])
    return train, labels, evaluate


@pytest.mark.parametrize("classifier", [
    LogisticRegression(), DecisionTreeClassifier(random_state=42),
    RandomForestClassifier(n_estimators=10, random_state=42),
], ids=["logistic", "tree", "forest"])
@pytest.mark.parametrize("imported", [False, True], ids=["trained", "imported"])
def test_model_workflows_replay_both_views(classifier, imported, inputs, tmp_path):
    train, labels, evaluate = inputs
    model = classifier.fit(train, labels)
    artifact = tmp_path / "model.skops"
    options = {"positive_label": "approved", "reference": train.iloc[[0]], "cutoff": 0.5}
    if imported:
        io.dump(model, artifact)
        trusted = ()
        if isinstance(model, (DecisionTreeClassifier, RandomForestClassifier)):
            trusted = ("sklearn.tree._tree.Tree",)
            if "sklearn.tree._tree.Tree" in io.get_untrusted_types(file=artifact):
                with pytest.raises(ValueError, match=r"sklearn\.tree\._tree\.Tree"):
                    FittedModelExplainer.from_skops(artifact, evaluate, **options)
        provider = FittedModelExplainer.from_skops(artifact, evaluate, trusted_types=trusted, **options)
    else:
        provider = FittedModelExplainer(model, evaluate, **options)

    rows = provider.evaluation_rows.assign(y_true=[1, 0], district=["North", "South"])
    result = AuditResult(summarize_performance(rows), provider.metadata)
    row = rows.loc[31].to_dict()
    explanation = result.explain_case(row, model=provider)
    technical = explanation.technical_view
    assert technical["level"] == "verified_feature_effects"
    assert technical["verification"] == "fitted_model_replayed"
    assert technical["decision_trace"]["rule_matches_prediction"]
    assert technical["model"]["prediction_source"] == ("imported_model" if imported else "trained_model")
    if imported:
        assert technical["model"]["artifact_sha256"] == sha256(artifact.read_bytes()).hexdigest()
    assert explanation.wording_source == "deterministic" and explanation.feature_evidence_reason is None
    assert "original label 'approved'" in explanation.text
    assert list(model.classes_) == ["approved", "denied"]
    assert row["y_score"] == pytest.approx(model.predict_proba(evaluate)[0, 0])
    attribution = technical["attribution"]
    assert attribution["units"] == "probability" and attribution["exact_shapley"]
    assert attribution["baseline_probability"] == pytest.approx(model.predict_proba(train.iloc[[0]])[0, 0])
    strongest = attribution["ranked_features"][0]
    assert strongest["feature"] == "balance"
    assert f"balance (up {strongest['contribution'] * 100:.3g} percentage points)" in explanation.text
    assert attribution["baseline_probability"] + sum(
        term["contribution"] for term in attribution["ranked_features"]
    ) == pytest.approx(row["y_score"], abs=1e-12)
    assert _scientific_view(result.explain_case(row, model=provider).technical_view) == _scientific_view(technical)
    json.dumps(technical, allow_nan=False)


def test_background_shapley_splits_interaction_evenly():
    features = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    model = DecisionTreeClassifier(random_state=0).fit(features, [0, 0, 0, 1])
    provider = FittedModelExplainer(model, features, positive_label=1)
    rows = provider.evaluation_rows
    result = AuditResult(summarize_performance(rows), provider.metadata)
    explanation = result.explain_case(rows.iloc[-1].to_dict(), model=provider)
    attribution = explanation.technical_view["attribution"]
    assert attribution["reference"] == "audit_background"
    assert attribution["background"]["rows"] == 4
    assert attribution["baseline_probability"] == 0.25
    assert [term["contribution"] for term in attribution["ranked_features"]] == [0.375, 0.375]
    assert "4 retained audit rows" in explanation.text
    assert explanation.technical_view["decision_trace"]["applied_cutoff"] is None
    reference_view = result.explain_case(rows.iloc[0].to_dict(), model=provider)
    assert [term["contribution"] for term in reference_view.technical_view["attribution"]["ranked_features"]] == [-.125, -.125]


def test_wide_mixed_pipeline_uses_reproducible_orders_and_preserves_missingness():
    features = pd.DataFrame({
        "amount": [1.0, 2.0, 4.0, 5.0, 6.0, 9.0],
        "term": [1, 1, 2, 2, 3, 3], "count": [0, 2, 1, 3, 5, 1],
        "plan": pd.Categorical(["b", "b", "b", "a", "b", "a"]),
    })
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(), ["amount", "term", "count"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
    ])
    model = make_pipeline(preprocess, LogisticRegression()).fit(features, [0, 0, 0, 1, 1, 1])
    cases = features.iloc[[1, 5]].copy()
    cases.loc[5, "amount"] = np.nan
    provider = FittedModelExplainer(
        model, cases, positive_label=1, limits=AttributionLimits(max_exact_subsets=0, max_permutations=8),
    )
    rows = provider.evaluation_rows
    result = AuditResult(summarize_performance(rows), provider.metadata)
    view = result.explain_case(rows.loc[5].to_dict(), model=provider)
    technical = view.technical_view
    assert technical["attribution"]["permutations"] == 8
    assert technical["attribution"]["exact_shapley"] is False
    assert technical["attribution"]["probability_error"] <= 1e-12
    assert technical["data_quality_warnings"] == [{"code": "missing_input", "feature": "amount"}]
    ranked = technical["attribution"]["ranked_features"]
    assert len(ranked) == 4
    summaries = []
    for term in ranked[:3]:
        direction = "up" if term["contribution"] > 0 else "down"
        summaries.append(f"{term['feature']} ({direction} {term['magnitude'] * 100:.3g} percentage points)")
    assert f"{summaries[0]}, {summaries[1]} and {summaries[2]}" in view.text
    assert "(up " in view.text and "(down " in view.text
    assert f"{ranked[3]['feature']} (" not in view.text
    rendered = technical_text(view)
    assert "Missing input in the selected case or reference" in rendered
    assert "  amount" in rendered
    assert f"  {ranked[3]['feature']}   " in rendered
    repeated = result.explain_case(rows.loc[5].to_dict(), model=provider)
    assert _scientific_view(repeated.technical_view) == _scientific_view(technical)


def test_wrong_source_case_or_prediction_keeps_decision_trace(inputs):
    train, labels, evaluate = inputs
    model = LogisticRegression().fit(train, labels)
    provider = FittedModelExplainer(model, evaluate, positive_label="approved", cutoff=0.5)
    rows = provider.evaluation_rows
    row = rows.iloc[0].to_dict()
    result = AuditResult(summarize_performance(rows), provider.metadata)
    for patch, reason in [
        ({"case_id": "absent"}, "case_not_found"),
        ({"case_id": None}, "case_not_found"),
        ({"y_score": 0.01}, "prediction_mismatch"),
        ({"y_pred": 0}, "prediction_mismatch"),
    ]:
        view = result.explain_case(row | patch, model=provider)
        assert view.feature_evidence_reason == reason
        assert "attribution" not in view.technical_view
        assert view.technical_view["decision_trace"]["predicted_class"] == (row | patch)["y_pred"]
    result.metadata["labels"]["positive"] = "denied"
    assert result.explain_case(row, model=provider).feature_evidence_reason == "prediction_mismatch"
    result.metadata["model_provenance"] = {"verification": "model_verified"}
    assert result.explain_case(row, model=provider).feature_evidence_reason == "model_provenance_mismatch"


def test_model_mutation_and_input_misalignment_are_detected(inputs):
    train, labels, evaluate = inputs
    model = LogisticRegression().fit(train, labels)
    provider = FittedModelExplainer(model, evaluate, positive_label="approved")
    rows = provider.evaluation_rows
    result = AuditResult(summarize_performance(rows), provider.metadata)
    model.coef_ *= 2
    view = result.explain_case(rows.iloc[0].to_dict(), model=provider)
    assert view.feature_evidence_reason == "evidence_verification_failed"
    assert view.technical is None
    with pytest.raises(ValueError, match="names and order"):
        FittedModelExplainer(model, evaluate[["years", "balance"]], positive_label="approved")
    with pytest.raises(ValueError, match="unique"):
        FittedModelExplainer(model, evaluate.set_axis([1, "1"]), positive_label="approved")


def _double_inputs(frame):
    return frame * 2


def test_skops_import_rejects_unreviewed_types_and_other_formats(inputs, tmp_path):
    train, labels, evaluate = inputs
    model = make_pipeline(FunctionTransformer(_double_inputs), LogisticRegression()).fit(train, labels)
    artifact = tmp_path / "model.skops"
    io.dump(model, artifact)
    with pytest.raises(ValueError, match="_double_inputs"):
        FittedModelExplainer.from_skops(artifact, evaluate, positive_label="approved")
    with pytest.raises(ValueError, match="Import a .skops"):
        FittedModelExplainer.from_skops(tmp_path / "model.pkl", evaluate, positive_label="approved")


def test_probability_replay_mismatch_falls_back_to_the_recorded_case(inputs, monkeypatch):
    train, labels, evaluate = inputs
    model = LogisticRegression().fit(train, labels)
    provider = FittedModelExplainer(model, evaluate, positive_label="approved")
    rows = provider.evaluation_rows
    result = AuditResult(summarize_performance(rows), provider.metadata)
    recorded = rows.iloc[0].to_dict()

    def replay_wrong_probabilities(self, frame):
        return np.tile([0.01, 0.99], (len(frame), 1))

    monkeypatch.setattr(LogisticRegression, "predict_proba", replay_wrong_probabilities)
    view = result.explain_case(recorded, model=provider)
    assert view.feature_evidence_reason == "evidence_verification_failed"
    assert "attribution" not in view.technical_view
    assert view.technical_view["decision_trace"]["score"] == recorded["y_score"]


def test_fitted_explainer_requires_aligned_nonempty_background_rows(inputs):
    train, labels, evaluation = inputs
    model = LogisticRegression().fit(train, labels)
    with pytest.raises(ValueError, match="background rows with the same ordered model features"):
        FittedModelExplainer(model, evaluation, positive_label="approved", reference=train.iloc[:0])
    with pytest.raises(ValueError, match="background rows with the same ordered model features"):
        FittedModelExplainer(model, evaluation, positive_label="approved", reference=train[train.columns[::-1]])

def test_fitted_provider_rejects_unsupported_classifiers_and_schema(inputs):
    from sklearn.dummy import DummyClassifier

    train, labels, evaluation = inputs
    with pytest.raises(ValueError, match="Use a fitted Logistic Regression"):
        FittedModelExplainer(DummyClassifier().fit(train, labels), evaluation, positive_label="approved")
    multiclass = LogisticRegression().fit(train, [0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="binary classifier"):
        FittedModelExplainer(multiclass, evaluation, positive_label=1)
    model = LogisticRegression().fit(train, labels)
    with pytest.raises(ValueError, match="uniquely matches one fitted class"):
        FittedModelExplainer(model, evaluation, positive_label="unknown")
    unnamed = LogisticRegression().fit(train.to_numpy(), labels)
    with pytest.raises(ValueError, match="named DataFrame columns"):
        FittedModelExplainer(unnamed, evaluation, positive_label="approved")
    blank_name = LogisticRegression().fit(train.rename(columns={"balance": " "}), labels)
    with pytest.raises(ValueError, match="distinct, nonblank feature names"):
        FittedModelExplainer(blank_name, evaluation, positive_label="approved")


def test_fitted_provider_rejects_non_normalized_probabilities(inputs, monkeypatch):
    train, labels, evaluation = inputs
    model = LogisticRegression().fit(train, labels)
    monkeypatch.setattr(LogisticRegression, "predict_proba", lambda model, frame: np.tile([0.6, 0.6], (len(frame), 1)))
    with pytest.raises(ValueError, match="invalid binary probabilities"):
        FittedModelExplainer(model, evaluation, positive_label="approved")


def test_missing_class_mapping_keeps_the_decision_trace(inputs):
    train, labels, evaluation = inputs
    model = LogisticRegression().fit(train, labels)
    provider = FittedModelExplainer(model, evaluation, positive_label="approved")
    rows = provider.evaluation_rows
    metadata = provider.metadata
    metadata["labels"].pop("positive")
    result = AuditResult(summarize_performance(rows), metadata)
    recorded = rows.iloc[0].to_dict()

    view = result.explain_case(recorded, model=provider)
    assert view.feature_evidence_reason == "prediction_mismatch"
    assert view.technical_view["decision_trace"]["predicted_class"] == recorded["y_pred"]
    assert "attribution" not in view.technical_view


@pytest.mark.parametrize("corruption", ["endpoints", "reconstruction"])
def test_attribution_checks_preserve_decision_trace_on_inconsistent_evidence(inputs, monkeypatch, corruption):
    import fair_gauge.fitted_explainability as fitted

    train, labels, evaluation = inputs
    model = LogisticRegression().fit(train, labels)
    provider = FittedModelExplainer(model, evaluation, positive_label="approved")
    rows = provider.evaluation_rows
    result = AuditResult(summarize_performance(rows), provider.metadata)
    recorded = rows.iloc[0].to_dict()
    predict_proba = LogisticRegression.predict_proba

    def contaminated_batch(estimator, frame):
        if len(frame) == 1:
            return predict_proba(estimator, frame)
        return np.tile([0.0, 1.0], (len(frame), 1))

    if corruption == "endpoints":
        monkeypatch.setattr(LogisticRegression, "predict_proba", contaminated_batch)
    else:
        monkeypatch.setattr(fitted, "fsum", lambda contributions: sum(contributions) + 0.01)
    view = result.explain_case(recorded, model=provider)
    assert view.feature_evidence_reason == "evidence_verification_failed"
    assert view.technical_view["decision_trace"]["score"] == recorded["y_score"]
    assert "attribution" not in view.technical_view
