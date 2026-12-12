from collections import defaultdict
from dataclasses import replace
from itertools import product
from math import fsum

import pandas as pd
import pytest

from fair_gauge.config import AuditConfig
from fair_gauge.workflows import audit_csv, train_and_audit


def test_global_summary_ranks_mean_absolute_verified_effects_and_repeats_sampling():
    data = pd.DataFrame({
        "outcome": [0, 1] * 60,
        "signal": [0, 1] * 60,
        "constant": [5] * 120,
        "group": ["A", "B", "A", "B", "B", "A"] * 20,
    })
    config = AuditConfig(
        target_column="outcome", positive_label=1, negative_label=0,
        sensitive_columns=["group"], feature_columns=["signal", "constant"],
    )
    run = train_and_audit(data, config, algorithm="Decision Tree", feature_types={}, n_resamples=20)
    summary = run.explain_model()
    assert summary.audited_rows == summary.selected_rows == summary.explained_rows == 24
    assert summary.units == "probability" and summary.approximate_rows == 0
    effects = defaultdict(list)
    for row in run.rows.index:
        evidence = run.explain(row).technical["attribution"]["ranked_features"]
        for term in evidence:
            effects[term["feature"]].append(abs(term["contribution"]))
    assert [item.feature for item in summary.ranked_features] == ["signal", "constant"]
    for item in summary.ranked_features:
        assert item.mean_absolute_effect == pytest.approx(fsum(effects[item.feature]) / 24)
    assert "signal had the largest" in summary.text

    sampled = run.explain_model(max_cases=8)
    assert sampled.audited_rows == 24 and sampled.selected_rows == sampled.explained_rows == 8
    assert sampled == run.explain_model(max_cases=8)

    modified = run.rows.copy()
    modified.loc[modified.index[0], "y_score"] = 0.25
    partial = replace(run, rows=modified).explain_model()
    assert partial.selected_rows == 24 and partial.explained_rows == 23
    assert "Missing feature evidence affected 1 of the selected cases" in partial.text


def test_global_summary_of_prediction_csv_preserves_available_evidence():
    config = AuditConfig(
        sensitive_columns=["group"], prediction_column="prediction",
        positive_label=1, negative_label=0,
    )
    run = audit_csv(pd.DataFrame({"prediction": [1, 0, 1], "group": ["A", "A", "B"]}), config)
    summary = run.explain_model()
    assert summary.audited_rows == 3 and summary.explained_rows == 0
    assert "Positive predictions account for 2 of 3 audited cases" in summary.text
    assert summary.ranked_features == ()
    with pytest.raises(ValueError, match="requires a fitted model"):
        run.explain(1, reference_rows=[2])


def test_plain_language_lists_the_three_largest_verified_features():
    features = ["hull_area", "grain_length", "grain_width", "outline_shape"]
    data = pd.DataFrame(product(range(3), repeat=4), columns=features)
    data["outcome"] = ((data[features] * [4, 3, 2, 1]).sum(axis=1) >= 10).astype(int)
    data["group"] = ["A" if i % 2 else "B" for i in range(len(data))]
    config = AuditConfig(sensitive_columns=["group"], target_column="outcome", feature_columns=features)
    run = train_and_audit(data, config, algorithm="Logistic Regression", feature_types={}, n_resamples=20)
    summary = run.explain_model()
    assert len(summary.ranked_features) == 4
    for feature in summary.ranked_features[:3]:
        assert feature.feature.replace("_", " ") in summary.text
    assert summary.ranked_features[3].feature.replace("_", " ") not in summary.text
    assert "percentage points" in summary.text


def test_group_comparison_decomposes_the_verified_score_gap():
    data = pd.DataFrame({
        "group": ["A", "B", "B"] * 32, "signal": [0, 1, 0] * 32, "constant": [5] * 96,
    })
    data["outcome"] = data["signal"]
    config = AuditConfig(
        sensitive_columns=["group"], target_column="outcome", feature_columns=["signal", "constant"],
        min_group_size=30,
    )
    run = train_and_audit(data, config, algorithm="Decision Tree", feature_types={}, n_resamples=10,
                          background_size=8, background_seed=12)
    comparison, reference = {"group": "B"}, {"group": "A"}
    result = run.explain_group_difference(comparison, reference)
    scores = run.rows.groupby("group")["y_score"].mean()
    gap = scores["B"] - scores["A"]
    assert result.score_difference == pytest.approx(gap)
    assert fsum(row.difference for row in result.ranked_features) == pytest.approx(gap)
    assert [row.feature for row in result.ranked_features] == ["signal", "constant"]
    assert result.comparison_counts[2] + result.reference_counts[2] == len(run.rows)
    assert any("Low support" in warning for warning in result.warnings)
    assert run.explain_group_difference(reference, comparison).score_difference == pytest.approx(-gap)
    limited = run.explain_group_difference(comparison, reference, max_cases=2)
    assert limited.comparison_counts[1:] == limited.reference_counts[1:] == (2, 2)
    assert limited == run.explain_group_difference(comparison, reference, max_cases=2)
    with pytest.raises(ValueError, match="distinct groups"):
        run.explain_group_difference(reference, reference)
    assert run.explain_group_difference(comparison, {"group": "missing"}).score_difference is None


def test_audit_background_selection_does_not_change_predictions():
    data = pd.DataFrame({
        "group": ["A", "B"] * 60, "signal": list(range(120)), "outcome": [0, 1] * 60,
    })
    config = AuditConfig(sensitive_columns=["group"], target_column="outcome", feature_columns=["signal"])
    settings = dict(algorithm="Logistic Regression", feature_types={}, n_resamples=10, background_size=8)
    first = train_and_audit(data, config, **settings)
    alternate = train_and_audit(data, config, background_seed=43, **settings)
    held_out = train_and_audit(data, config, background_from_audit=True, **settings)
    bg_first = first.result.metadata["explanation_background"]
    bg_alternate = alternate.result.metadata["explanation_background"]
    bg_held_out = held_out.result.metadata["explanation_background"]
    assert bg_first["source"] == "training_background" and bg_first["rows"] == 8
    assert bg_first["sha1"] != bg_alternate["sha1"] and bg_alternate["seed"] == 43
    assert bg_held_out["source"] == "audit_background" and bg_held_out["pool_rows"] == len(held_out.rows)
    pd.testing.assert_frame_equal(first.rows, alternate.rows)
    pd.testing.assert_frame_equal(first.rows, held_out.rows)
    assert first.result.disparities == held_out.result.disparities


def test_local_background_can_sample_a_group_or_replay_exact_audited_rows():
    data = pd.DataFrame({
        "group": ["A", "B"] * 80, "site": ["X", "X", "Y", "Y"] * 40,
        "amount": list(range(160)), "signal": [0, 1, 1, 0] * 40,
        "outcome": [0] * 80 + [1] * 80,
    })
    config = AuditConfig(sensitive_columns=["group", "site"], target_column="outcome",
                         feature_columns=["amount", "signal"])
    run = train_and_audit(data, config, algorithm="Logistic Regression", feature_types={}, n_resamples=10,
                          background_size=3, background_seed=21)
    source_row = run.rows.index[0]
    default = run.explain(source_row)
    group = {"group": "B", "site": "X"}
    group_rows = run.rows.loc[run.rows["group"].eq("B") & run.rows["site"].eq("X")]
    grouped = run.explain(source_row, reference_group=group)
    attribution = grouped.technical_view["attribution"]
    background = attribution["background"]
    reference_ids = background["source_row_ids"]
    assert len(group_rows) > 3
    assert background == run.explain(source_row, reference_group=group).technical_view["attribution"]["background"]
    assert (background["source"], background["group"], background["seed"]) == ("group_background", group, 21)
    assert background["pool_rows"] == len(group_rows)
    assert len(set(reference_ids)) == background["rows"] == 3
    assert set(reference_ids) <= set(group_rows.index)
    assert attribution["baseline_probability"] == pytest.approx(group_rows.loc[reference_ids, "y_score"].mean())
    assert attribution["reconstructed_probability"] == pytest.approx(run.rows.at[source_row, "y_score"])
    assert grouped.decision_trace == default.decision_trace

    exact = run.explain(source_row, reference_rows=reference_ids[::-1]).technical_view["attribution"]
    assert exact["background"]["source"] == "selected_background"
    assert exact["background"]["source_row_ids"] == reference_ids
    assert exact["background"]["sha1"] == background["sha1"]
    assert exact["baseline_probability"] == attribution["baseline_probability"]
    assert exact["ranked_features"] == attribution["ranked_features"]
    assert exact["background"]["seed"] is None
    assert run.explain(source_row).technical_view["attribution"]["background"] == (
        run.result.metadata["explanation_background"]
    )
    assert run.explain_group_difference({"group": "B"}, {"group": "A"}).ranked_features

    with pytest.raises(ValueError, match="either a reference group or specific reference cases"):
        run.explain(source_row, reference_group=group, reference_rows=reference_ids)
    with pytest.raises(ValueError, match="no evaluated rows"):
        run.explain(source_row, reference_group={"site": "missing"})
    with pytest.raises(ValueError, match="audited attributes"):
        run.explain(source_row, reference_group={"outcome": 0})
    with pytest.raises(ValueError, match="audited attributes"):
        run.explain(source_row, reference_group={"group": run.rows["group"]})
    with pytest.raises(ValueError, match="once"):
        run.explain(source_row, reference_rows=[reference_ids[0]] * 2)
    with pytest.raises(ValueError, match="whole reference row numbers"):
        run.explain(source_row, reference_rows=[])
    with pytest.raises(ValueError, match="outside this audit"):
        run.explain(source_row, reference_rows=[next(row for row in range(1, 161) if row not in run.rows.index)])
