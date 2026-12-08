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
