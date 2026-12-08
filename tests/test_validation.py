import json

import numpy as np
import pandas as pd
import pytest

from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.core.intersections import summarize_by_intersection
from fair_gauge.core.performance import summarize_performance
from fair_gauge.io.loader import load_csv
from fair_gauge.io.missing import preview_missing_data
from fair_gauge.io.validation import validate_dataset
from fair_gauge.results import AuditResult


def test_preview_and_validation_explain_overlapping_exclusions_without_mutating_csv(tmp_path):
    path = tmp_path / "loans.csv"
    path.write_text(
        'District,Decision,Actual,Score,Job,Income,Note\n'
        'NA,yes,no,,dev,,?\n'
        'North,N/A,yes,7,,,?\n'
        'North,no,yes,2,,5,?\n'
        ',yes,yes,2,dev,5,?\n', encoding="utf-8")
    raw = load_csv(path)
    raw.index = [8, 8, 9, 3]
    original = raw.copy()
    policy = MissingDataPolicy(
        column_tokens={"District": ("",)}, row_columns=["Job", "Income"],
        drop_row_at_count=2, drop_column_above=0.5, missing_required="exclude",
    )
    cfg = AuditConfig(["District"], target_column="Actual", prediction_column="Decision",
                      score_column="Score", positive_label="yes", negative_label="no", missing_data=policy)
    preview = preview_missing_data(raw, cfg)
    assert preview.errors == []
    assert preview.columns.index[preview.columns["drop"]].tolist() == ["Note"]
    assert preview.rows.loc[2, "missing_columns"] == ["Decision", "Job", "Income", "Note"]
    assert preview.rows.loc[2, "missing_count"] == 4
    assert preview.rows.loc[2, "scoped_count"] == 2
    assert preview.rows.loc[2, "reasons"] == ["row threshold", "missing Decision"]
    assert preview.rows["exclude"].tolist() == [False, True, False, True]
    north = preview.group_impact.loc[preview.group_impact.group == "North"].iloc[0]
    assert (north.before, north.excluded, north.after) == (2, 1, 1)
    result = validate_dataset(raw, cfg)
    pd.testing.assert_frame_equal(raw, original)
    pd.testing.assert_frame_equal(result.preview.rows, preview.rows)
    assert "Note" not in result.cleaned_data
    rows = result.evaluation_rows
    assert rows.index.tolist() == [1, 3]
    assert rows.y_pred.tolist() == [1, 0] and rows.y_true.tolist() == [0, 1]
    assert pd.isna(rows.loc[1, "y_score"])
    assert rows.District.tolist() == ["NA", "North"]
    groups = summarize_by_intersection(rows, cfg.sensitive_columns)
    audit = AuditResult(summarize_performance(rows), result.metadata, by_group=groups, warnings=result.warnings)
    assert json.loads(audit.to_json())["metadata"]["excluded_rows"][0]["source_row_id"] == 2
    assert audit.overall.rates["accuracy"].value == 0
    assert any("optional scores" in warning for warning in audit.warnings)


def test_blocking_proposals_and_boundaries():
    raw = pd.DataFrame({"g": ["A", "B"], "pred": ["?", "1"], "note": ["", "ok"]})
    cfg = AuditConfig(["g"], prediction_column="pred")
    preview = preview_missing_data(raw, cfg)
    assert preview.errors and not preview.rows["exclude"].any()
    with pytest.raises(ValueError, match="missing required.*pred"):
        validate_dataset(raw, cfg)
    cfg.missing_data = MissingDataPolicy(drop_column_above=0.49, missing_required="exclude")
    with pytest.raises(ValueError, match="mapped columns.*pred"):
        validate_dataset(raw, cfg)
    cfg.missing_data = MissingDataPolicy(row_columns=["note", "pred"], drop_row_at_fraction=1,
                                         drop_column_above=.5, drop_columns=["note"])
    result = validate_dataset(raw, cfg)
    assert result.metadata["dropped_columns"] == ["note"]
    assert result.evaluation_rows.index.tolist() == [2]
    assert "y_true" not in result.evaluation_rows


@pytest.mark.parametrize(("op", "expected"), [
    (">=", [0, 1, 1]), (">", [0, 0, 1]), ("<=", [1, 1, 0]), ("<", [1, 0, 0]),
])
def test_score_only_original_scale_and_bins(op, expected):
    raw = pd.DataFrame({"age": [0, 10, 11], "risk": ["4", "5", "7"]})
    cfg = AuditConfig(["age"], score_column="risk", score_cutoff=5, score_operator=op,
                      sensitive_bins={"age": [0, 10, 20]})
    result = validate_dataset(raw, cfg)
    assert result.evaluation_rows.y_pred.tolist() == expected
    assert result.evaluation_rows.age.tolist() == ["[0, 10]", "[0, 10]", "(10, 20]"]
    assert result.metadata["score_rule"] == {"column": "risk", "cutoff": 5, "operator": op}
    assert summarize_performance(result.evaluation_rows).confusion_counts is None


@pytest.mark.parametrize(("scores", "kwargs", "message"), [
    ([0, 1], {}, "explicit cutoff"), ([0, "N/A"], {}, "missing required"),
    ([0, "bad"], {}, "finite numbers"), ([0, np.inf], {}, "finite numbers"),
    ([0, 2], {"score_scale": "probability"}, "Probabilities"),
])
def test_invalid_scores(scores, kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate_dataset(pd.DataFrame({"g": ["A", "B"], "s": scores}), AuditConfig(["g"], score_column="s", **kwargs))


def test_label_domain_includes_single_negative_and_rejects_typos():
    cfg = AuditConfig(["g"], prediction_column="p", target_column="t", positive_label="no", negative_label="yes")
    raw = pd.DataFrame({"g": ["N", "n"], "t": ["yes", "yes"], "p": ["yes", "yes"]})
    result = validate_dataset(raw, cfg)
    assert result.evaluation_rows.y_pred.tolist() == [0, 0]
    assert any("distinct group labels" in warning for warning in result.warnings)
    raw.loc[0, "p"] = "yess"
    with pytest.raises(ValueError, match="Unexpected binary labels.*yess"):
        validate_dataset(raw, cfg)
    cfg.negative_label = None
    raw.loc[1, "t"] = "no"
    with pytest.raises(ValueError, match="binary domain"):
        validate_dataset(raw, cfg)


@pytest.mark.parametrize(("rule", "anchor", "expected"), [
    ("other_negative", "Approved", [1, 0, 0, 0]),
    ("other_positive", "Denied", [0, 1, 1, 1]),
])
def test_outcome_fallback_applies_only_to_retained_observed_values(rule, anchor, expected):
    raw = pd.DataFrame({
        "group": ["A", "B", "A", "B", "A"],
        "outcome": pd.Categorical(
            [anchor, anchor.lower(), "Pending", "Pending", "N/A"],
            categories=[anchor, anchor.lower(), "Pending", "N/A", "Unused"],
        ),
        "decision": ["Approved", "Denied", "Denied", "Approved", "Approved"],
    })
    config = AuditConfig(
        ["group"], target_column="outcome", prediction_column="decision",
        positive_label="Approved", negative_label="Denied" if rule == "other_positive" else None,
        outcome_mapping=rule, missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    result = validate_dataset(raw, config)
    assert result.evaluation_rows.y_true.tolist() == expected
    assert result.evaluation_rows.y_pred.tolist() == [1, 0, 0, 1]
    assert result.metadata["labels"] == {"positive": "Approved", "negative": "Denied"}
    assert result.metadata["outcome_mapping"] == {
        "rule": rule, "label": anchor, "validated_rows": 4, "matched_rows": 1,
        "fallback_counts": {"Pending": 2, anchor.lower(): 1},
    }
    assert result.metadata["excluded_rows"] == [{"source_row_id": 5, "reasons": ["missing outcome"]}]

    raw.loc[0, "decision"] = "Pending"
    config.negative_label = "Denied"
    with pytest.raises(ValueError, match="Unexpected binary labels.*Pending"):
        validate_dataset(raw, config)


def test_policy_names_and_empty_result():
    raw = pd.DataFrame({"District": ["N"], "p": ["?"]})
    with pytest.raises(ValueError, match="Did you mean 'District'"):
        validate_dataset(raw, AuditConfig(["Distrct"], prediction_column="p"))
    with pytest.raises(ValueError, match="excludes all rows"):
        validate_dataset(raw, AuditConfig(["District"], prediction_column="p",
                                          missing_data=MissingDataPolicy(missing_required="exclude")))


def test_two_schemas_produce_equivalent_rows_with_reversed_positive_label():
    first = pd.DataFrame({"area": ["A", "B"], "approved": [0, 1], "outcome": [1, 1]})
    second = pd.DataFrame({"region": ["A", "B"], "decision": ["fail", "pass"], "observed": ["pass", "pass"]})
    a = validate_dataset(first, AuditConfig(["area"], prediction_column="approved", target_column="outcome",
                                            positive_label=0))
    b = validate_dataset(second, AuditConfig(["region"], prediction_column="decision", target_column="observed",
                                              positive_label="fail"))
    pd.testing.assert_frame_equal(a.evaluation_rows.rename(columns={"area": "region"}), b.evaluation_rows)
    assert a.metadata["labels"] == {"positive": 0, "negative": 1}
    assert a.evaluation_rows.y_pred.tolist() == [1, 0]


@pytest.mark.parametrize("settings", [
    {"drop_row_at_count": 1}, {"drop_row_at_fraction": 0.5}, {"drop_column_above": 1.1},
    {"row_columns": ["x"], "drop_row_at_fraction": 0.5, "drop_row_at_count": 1},
    {"missing_required": "impute"}, {"column_tokens": {"x": "NA"}},
])
def test_rejects_ambiguous_or_invalid_policies(settings):
    with pytest.raises(ValueError):
        MissingDataPolicy(**settings)


@pytest.mark.parametrize(("frame", "settings", "message"), [
    (pd.DataFrame(columns=["district", "decision"]), {}, "nonempty table"),
    (pd.DataFrame({"district": ["North"], "decision": [1]}),
     {"sensitive_columns": ["decision"]}, "Sensitive columns also assigned"),
    (pd.DataFrame({"district": ["North"], "decision": [1]}),
     {"prediction_column": None}, "Select a prediction column or score column"),
    (pd.DataFrame({"district": ["North"], "decision": [float("inf")]}),
     {}, "nonmissing, finite binary label"),
    (pd.DataFrame({"district": ["North"], "decision": [1]}),
     {"negative_label": "1"}, "positive and negative labels must be distinct"),
    (pd.DataFrame({"y_score": ["North"], "decision": [1]}),
     {"sensitive_columns": ["y_score"]}, "reserved evaluation column"),
    (pd.DataFrame({"district": [90], "decision": [1]}),
     {"sensitive_bins": {"district": [0, 80]}}, "fall outside the chosen bin edges"),
    (pd.DataFrame({"district": [float("inf")], "decision": [1]}),
     {}, "Infinite values in sensitive column"),
])
def test_invalid_inputs_cannot_enter_normalized_audit_rows(frame, settings, message):
    config = AuditConfig(**({"sensitive_columns": ["district"], "prediction_column": "decision"} | settings))
    with pytest.raises(ValueError, match=message):
        validate_dataset(frame, config)


def test_boolean_labels_keep_original_meanings_with_numeric_groups():
    frame = pd.DataFrame({"age": [20, 21], "decision": [False, True]})
    config = AuditConfig(
        sensitive_columns=["age"], prediction_column="decision", positive_label=False, negative_label=True,
    )
    result = validate_dataset(frame, config)
    assert result.metadata["labels"] == {"positive": False, "negative": True}
    assert all(isinstance(label, bool) for label in result.metadata["labels"].values())
    assert result.evaluation_rows["y_pred"].tolist() == [1, 0]
    assert result.evaluation_rows["age"].tolist() == [20, 21]
