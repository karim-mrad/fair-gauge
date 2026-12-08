"""Exercise the desktop workflows through the shared audit and case APIs."""

from hashlib import sha256

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from skops.io import dump

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.io.model_loader import inspect_model
from fair_gauge.workflows import CLASSIFIERS, audit_csv, import_and_audit, train_and_audit


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "outcome": ["denied", "approved"] * 12,
        "score": ["0.22", "0.88"] * 12,
        "amount": [str(index * 2) for index in range(24)],
        "channel": ["app", "branch", "chat"] * 8,
        "case_id": ["A", "A", "B", "B"] * 6,
    })


def test_csv_audit_keeps_source_rows_and_the_applied_rule(dataset):
    dataset.loc[1, "score"] = ""
    config = AuditConfig(
        sensitive_columns=["case_id"], target_column="outcome", positive_label="approved",
        score_column="score", score_scale="probability", score_cutoff=0.5, score_operator=">=",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    run = audit_csv(dataset, config, n_resamples=20)
    assert run.result.to_dict() == audit(dataset, config, n_resamples=20).to_dict()
    assert 2 not in run.rows.index
    with pytest.raises(ValueError, match="outside this audit"):
        run.explain(2)
    explanation = run.explain(3)
    assert explanation.technical_view["decision_trace"]["rule_matches_prediction"]
    assert "positive-class probability" in explanation.text
    assert explanation.feature_evidence_reason == "no_model_evidence"


@pytest.mark.parametrize("algorithm", list(CLASSIFIERS))
def test_trained_audit_explains_only_the_held_out_rows(dataset, algorithm):
    dataset.loc[0, "channel"] = "?"
    config = AuditConfig(
        sensitive_columns=["case_id"], target_column="outcome", positive_label="approved",
        feature_columns=["amount", "channel"],
    )
    run = train_and_audit(
        dataset, config, algorithm=algorithm,
        feature_types={"amount": "numeric", "channel": "categorical"},
        held_out_fraction=0.25, n_resamples=20,
    )
    train_ids, holdout_ids = train_test_split(
        pd.RangeIndex(1, len(dataset) + 1), test_size=6,
        random_state=config.random_state, stratify=dataset["outcome"],
    )
    assert list(run.rows.index) == sorted(holdout_ids)
    assert run.result.overall.row_count == 6
    assert run.result.metadata["training_split"]["training_rows"] == 18
    assert run.rows["case_id"].tolist() == dataset["case_id"].iloc[run.rows.index - 1].tolist()
    with pytest.raises(ValueError, match="outside this audit"):
        run.explain(train_ids[0])
    explanation = run.explain(holdout_ids[0])
    assert explanation.level == "verified_feature_effects"
    assert explanation.technical_view["model"]["prediction_source"] == "trained_model"
    evidence = explanation.technical_view["attribution"]
    assert evidence["exact_shapley"]
    assert evidence["reconstructed_probability"] == pytest.approx(run.rows.loc[holdout_ids[0], "y_score"])
    assert "Relative to that reference" in explanation.text or "no feature effects" in explanation.text
    compared = run.compare_cutoffs([0.0, 1.0], operator=">=")
    assert compared.overall == run.result.overall
    assert [entry.overall.row_count for entry in compared.threshold_results] == [6, 6]
    assert compared.threshold_results[0].overall.rates["selection_rate"].numerator == 6
    assert compared.threshold_results[1].overall.rates["selection_rate"].numerator == run.rows["y_score"].eq(1).sum()


def test_import_uses_fitted_schema_and_provenance(dataset, tmp_path):
    train = pd.DataFrame({"amount": [0., 1., 8., 9.], "weight": [5., 6., 5., 6.]})
    model = LogisticRegression().fit(train, ["denied", "denied", "approved", "approved"])
    artifact = tmp_path / "model.skops"
    dump(model, artifact)
    digest, types = inspect_model(artifact)
    evaluation = dataset.assign(weight="5").loc[:, ["weight", "outcome", "case_id", "amount"]]
    # Evaluation data may contain only the fitted negative class.
    evaluation = evaluation.loc[evaluation["outcome"] == "denied"]
    config = AuditConfig(sensitive_columns=["case_id"], target_column="outcome", positive_label="approved")
    run = import_and_audit(
        evaluation, config, path=artifact, feature_types={},
        trusted_types=types, expected_digest=digest, cutoff=0.5, n_resamples=20,
    )
    assert run.result.metadata["labels"] == {"positive": "approved", "negative": "denied"}
    assert run.result.metadata["model_provenance"]["artifact_sha256"] == sha256(artifact.read_bytes()).hexdigest()
    assert run.result.overall.row_count == len(evaluation)
    explanation = run.explain(1)
    assert explanation.technical_view["verification"] == "fitted_model_replayed"
    assert explanation.technical_view["decision_trace"]["rule_matches_prediction"]
    assert explanation.text
    compared = run.compare_cutoffs([0.4, 0.7], operator=">=")
    assert compared.overall == run.result.overall
    assert compared.metadata["threshold_exploration"]["score_scale"] == "probability"
    assert [entry.overall.row_count for entry in compared.threshold_results] == [len(evaluation)] * 2
    with pytest.raises(ValueError, match="model file changed"):
        import_and_audit(
            evaluation, config, path=artifact, feature_types={}, trusted_types=types,
            expected_digest="0" * 64, n_resamples=20,
        )


def test_training_uses_the_normalized_observed_outcome(dataset):
    dataset.loc[0, "outcome"] = "pending"
    config = AuditConfig(
        ["case_id"], target_column="outcome", feature_columns=["amount"],
        outcome_mapping="other_negative", positive_label="approved",
    )

    run = train_and_audit(dataset, config, algorithm="Decision Tree", feature_types={}, n_resamples=10)

    expected = dataset.iloc[run.rows.index - 1]["outcome"].eq("approved").astype(int)
    assert run.rows.y_true.tolist() == expected.tolist()
    assert run.result.metadata["labels"] == {"positive": 1, "negative": 0}
    assert run.result.metadata["outcome_mapping"]["fallback_counts"] == {"denied": 11, "pending": 1}


def test_training_does_not_use_the_outcome_as_an_input(dataset):
    config = AuditConfig(
        sensitive_columns=["case_id"], target_column="outcome", positive_label="approved",
        feature_columns=["amount", "outcome"],
    )
    with pytest.raises(ValueError, match="Remove the observed outcome"):
        train_and_audit(dataset, config, algorithm="Decision Tree", feature_types={})


@pytest.mark.parametrize(("settings", "options", "message"), [
    ({"target_column": None}, {}, "Select the observed outcome"),
    ({"score_column": "score"}, {}, "without supplied predictions or scores"),
    ({"prediction_column": "score"}, {}, "without supplied predictions or scores"),
    ({"feature_columns": []}, {}, "distinct model feature columns"),
    ({"feature_columns": ["amount", "amount"]}, {}, "distinct model feature columns"),
    ({}, {"algorithm": "unsupported"}, "Choose Logistic Regression"),
    ({}, {"held_out_fraction": 0}, "greater than 0 and less than 100"),
    ({}, {"held_out_fraction": 0.99}, "smaller held-out percentage"),
    ({}, {"feature_types": {"outcome": "numeric"}}, "choices must refer to model inputs"),
    ({}, {"feature_types": {"amount": "ordinal"}}, "Choose Auto, Numeric or Categorical"),
])
def test_invalid_training_setup_is_rejected(dataset, settings, options, message):
    mappings = {
        "sensitive_columns": ["case_id"], "target_column": "outcome",
        "positive_label": "approved", "feature_columns": ["amount"],
    }
    config = AuditConfig(**(mappings | settings))
    training_options = {"algorithm": "Decision Tree", "feature_types": {}} | options
    with pytest.raises(ValueError, match=message):
        train_and_audit(dataset, config, **training_options)


def test_single_class_training_requires_a_second_outcome(dataset):
    config = AuditConfig(
        sensitive_columns=["case_id"], target_column="outcome", positive_label="approved",
        feature_columns=["amount"],
    )
    with pytest.raises(ValueError, match="both outcome classes"):
        train_and_audit(
            dataset.assign(outcome="approved"), config, algorithm="Decision Tree", feature_types={},
        )


@pytest.mark.parametrize(("size", "positives", "fraction", "test_rows"), [
    (9, 1, 1 / 3, 3),
    (20, 2, 0.85, 17),
])
def test_rare_class_stays_in_training_when_stratification_cannot_preserve_it(size, positives, fraction, test_rows):
    data = pd.DataFrame({
        "district": (["North", "South"] * size)[:size],
        "amount": list(range(size)),
        "outcome": [0] * (size - positives) + [1] * positives,
    })
    config = AuditConfig(
        sensitive_columns=["district"], target_column="outcome", feature_columns=["amount"],
    )
    options = {
        "algorithm": "Decision Tree", "feature_types": {}, "held_out_fraction": fraction, "n_resamples": 20,
    }
    first = train_and_audit(data, config, **options)
    repeated = train_and_audit(data, config, **options)
    assert len(first.rows) == test_rows
    assert not first.result.metadata["training_split"]["stratified"]
    assert any("retained both outcome classes" in warning for warning in first.result.warnings)
    assert set(data.loc[~(data.index + 1).isin(first.rows.index), "outcome"]) == {0, 1}
    pd.testing.assert_frame_equal(first.rows, repeated.rows)
    assert first.explain(int(first.rows.index[0])).level == "verified_feature_effects"


@pytest.mark.parametrize(("classes", "named_columns", "message"), [
    ([0, 0, 1, 1], False, "fitted with named DataFrame columns"),
    ([0, 1, 2, 2], True, "Use a fitted binary model"),
])
def test_import_rejects_models_with_unverifiable_schema_or_nonbinary_classes(tmp_path, classes, named_columns, message):
    features = pd.DataFrame({"amount": [0.1, 0.2, 0.8, 0.9]})
    estimator = LogisticRegression().fit(features if named_columns else features.to_numpy(), classes)
    path = tmp_path / "model.skops"
    dump(estimator, path)
    config = AuditConfig(sensitive_columns=["district"])
    evaluation = features.assign(district=["A", "B"] * 2)
    with pytest.raises(ValueError, match=message):
        import_and_audit(evaluation, config, path=path, feature_types={})


@pytest.mark.parametrize(("positive", "negative", "message"), [
    ("unexpected", None, "Enter the positive label used by the fitted model"),
    ("approved", "unexpected", "Enter the negative label used by the fitted model"),
])
def test_import_checks_selected_class_labels(tmp_path, positive, negative, message):
    features = pd.DataFrame({"amount": [0.1, 0.2, 0.8, 0.9]})
    model = LogisticRegression().fit(features, ["denied", "denied", "approved", "approved"])
    path = tmp_path / "model.skops"
    dump(model, path)
    config = AuditConfig(sensitive_columns=["district"], positive_label=positive, negative_label=negative)
    with pytest.raises(ValueError, match=message):
        import_and_audit(features.assign(district=["A", "B"] * 2), config, path=path, feature_types={})
