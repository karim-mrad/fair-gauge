import pytest
import numpy as np

from fair_gauge.config import AuditConfig, MissingDataPolicy


@pytest.mark.parametrize("seed", [-1, 2.5, "42", True, None])
def test_config_rejects_invalid_random_state(seed):
    with pytest.raises(ValueError, match="random_state"):
        AuditConfig(sensitive_columns=["district"], random_state=seed)


def test_config_accepts_zero_as_a_reproducible_seed():
    config = AuditConfig(sensitive_columns=["district"], random_state=np.int64(0))
    assert type(config.random_state) is int
    assert config.random_state == 0


@pytest.mark.parametrize(
    ("target", "prediction", "sensitive", "positive"),
    [
        ("two_year_recid", "predicted_recid", ["race", "sex"], 1),
        ("loan_decision", "predicted_decision", ["district"], "approved"),
    ],
)
def test_config_accepts_different_schemas(target, prediction, sensitive, positive):
    config = AuditConfig(
        target_column=target,
        prediction_column=prediction,
        sensitive_columns=sensitive,
        positive_label=positive,
    )

    assert config.target_column == target
    assert config.prediction_column == prediction
    assert config.sensitive_columns == sensitive
    assert config.positive_label == positive
    assert config.score_column is None
    assert config.confidence_level == 0.95


def test_config_accepts_optional_score_and_three_sensitive_columns():
    config = AuditConfig(
        target_column="outcome",
        score_column="probability",
        sensitive_columns=["district", "age_band", "employment_type"],
        confidence_level=0.90,
    )

    assert config.score_column == "probability"
    assert config.prediction_column is None
    assert config.confidence_level == 0.90


@pytest.mark.parametrize("level", [-0.1, 0, 1, 1.1])
def test_config_rejects_invalid_confidence_level(level):
    with pytest.raises(ValueError, match="confidence_level"):
        AuditConfig(
            target_column="outcome",
            sensitive_columns=["district"],
            confidence_level=level,
        )


@pytest.mark.parametrize(
    "columns",
    [
        [],
        ["district", "district"],
        ["district", "age_band", "job_type", "region"],
        [" "],
    ],
)
def test_config_rejects_invalid_sensitive_columns(columns):
    with pytest.raises(ValueError, match="sensitive column"):
        AuditConfig(target_column="outcome", sensitive_columns=columns)


@pytest.mark.parametrize(
    ("prediction", "score"),
    [
        ("outcome", None),
        (None, "outcome"),
        ("model_output", "model_output"),
    ],
)
def test_config_rejects_conflicting_column_roles(prediction, score):
    with pytest.raises(ValueError, match="assigned to both"):
        AuditConfig(
            target_column="outcome",
            prediction_column=prediction,
            score_column=score,
            sensitive_columns=["district"],
        )


@pytest.mark.parametrize(("settings", "message"), [
    ({"score_scale": "rank"}, "score_scale must be"),
    ({"score_column": "risk", "score_cutoff": 2}, "cutoff and its operator together"),
    ({"score_column": "risk", "score_cutoff": float("inf"), "score_operator": ">="}, "finite number"),
    ({"sensitive_bins": {"district": [0, 1, 1]}}, "increasing finite edges"),
    ({"target_column": " "}, "target column must have a nonblank name"),
    ({"target_column": "outcome", "outcome_mapping": "other_positive"}, "requires negative_label"),
])
def test_audit_settings_reject_ambiguous_roles_and_cutoffs(settings, message):
    with pytest.raises(ValueError, match=message):
        AuditConfig(sensitive_columns=["district"], **settings)


@pytest.mark.parametrize(("settings", "message"), [
    ({"row_columns": [""]}, "nonblank strings"),
    ({"row_columns": ["income"], "drop_row_at_fraction": 0}, "row fraction must be greater than zero"),
    ({"row_columns": ["income", "income"]}, "Row threshold columns must be distinct"),
])
def test_missing_data_settings_reject_empty_or_repeated_scope(settings, message):
    with pytest.raises(ValueError, match=message):
        MissingDataPolicy(**settings)
