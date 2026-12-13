import json

import pandas as pd
import pytest

from fair_gauge.audit import audit
from fair_gauge.core.uncertainty import pairwise_ratio_with_bootstrap
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.io.loader import load_csv


def test_audit_labeled_csv_reports_metrics_intervals_and_exclusions(tmp_path):
    path = tmp_path / "decisions.csv"
    path.write_text(
        "district,actual,prediction\n"
        "North,yes,yes\n"
        "North,yes,no\n"
        "North,no,yes\n"
        "North,no,no\n"
        "South,yes,yes\n"
        "South,yes,yes\n"
        "South,no,yes\n"
        "South,no,no\n"
        "South,yes,\n",
        encoding="utf-8",
    )
    config = AuditConfig(
        sensitive_columns=["district"],
        target_column="actual",
        prediction_column="prediction",
        positive_label="yes",
        confidence_level=0.90,
        random_state=17,
        missing_data=MissingDataPolicy(missing_required="exclude"),
        exclude_low_support=False,
    )

    result = audit(load_csv(path), config, n_resamples=200)

    accuracy = result.overall.rates["accuracy"]
    assert result.overall.row_count == 8
    assert (accuracy.numerator, accuracy.denominator, accuracy.value) == (5, 8, 0.625)
    assert accuracy.interval is not None
    assert (accuracy.interval.method, accuracy.interval.level) == ("wilson", 0.90)

    groups = {summary.group_values["district"]: summary for summary in result.by_group}
    north_tpr = groups["North"].rates["tpr"]
    assert (north_tpr.numerator, north_tpr.denominator, north_tpr.value) == (1, 2, 0.50)
    assert north_tpr.interval is not None

    disparities = {disparity.metric: disparity for disparity in result.disparities}
    parity = disparities["demographic_parity_difference"]
    assert parity.value == pytest.approx(0.25)
    assert parity.interval is not None
    assert parity.interval.level == 0.90
    assert disparities["equalized_odds_difference"].value == pytest.approx(0.50)
    # A 0% or 100% rate stops the bootstrap, so the gap uses the exact limits instead.
    assert disparities["equalized_odds_difference"].interval.method == "bonferroni_clopper_pearson"
    assert any(
        warning.startswith("EXACT_INTERVAL_FALLBACK: equalized_odds_difference.")
        for warning in result.warnings
    )

    report = json.loads(result.to_json())
    metadata = report["metadata"]
    assert (metadata["input_rows"], metadata["included_rows"]) == (9, 8)
    assert metadata["excluded_rows"] == [
        {"source_row_id": 9, "reasons": ["missing prediction"]},
    ]
    assert metadata["labels"] == {"positive": "yes", "negative": "no"}
    assert metadata["prediction_source"] == "supplied_labels"
    assert metadata["random_state"] == 17
    assert metadata["bootstrap_n_resamples"] == 200
    assert report["warnings"] == result.warnings


def test_audit_predictions_only_reports_selection_rates_and_demographic_parity():
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "prediction": [1, 0, 1, 1],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        prediction_column="prediction",
        exclude_low_support=False,
    )

    result = audit(data, config, n_resamples=200)

    assert result.overall.confusion_counts is None
    assert set(result.overall.rates) == {"selection_rate"}
    assert result.overall.rates["selection_rate"].value == 0.75
    disparities = {disparity.metric: disparity.value for disparity in result.disparities}
    assert disparities["demographic_parity_difference"] == 0.50
    assert "equalized_odds_difference" not in disparities
    assert any("No observed outcomes supplied" in warning for warning in result.warnings)


def test_audit_score_only_uses_the_configured_cutoff_and_records_it():
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "actual": [0, 1, 0, 0],
        "score": [4, 5, 4, 4],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        target_column="actual",
        score_column="score",
        score_cutoff=5,
        score_operator=">=",
    )

    result = audit(data, config, n_resamples=200)

    selection = result.overall.rates["selection_rate"]
    assert (selection.numerator, selection.denominator, selection.value) == (1, 4, 0.25)
    assert result.overall.rates["accuracy"].value == 1.0
    assert result.metadata["prediction_source"] == "score_cutoff"
    assert result.metadata["score_rule"] == {
        "column": "score",
        "operator": ">=",
        "cutoff": 5,
    }

@pytest.mark.parametrize("target_column", [None, "actual"])
def test_audit_reference_comparisons_keep_the_full_group_identity(target_column):
    data = pd.DataFrame({
        "district": ["North"] * 100 + ["South"] * 100 + ["North"] * 100,
        "age_band": ["Adult"] * 200 + ["Senior"] * 100,
        "prediction": [1] * 60 + [0] * 40 + [1] * 40 + [0] * 160,
        "actual": [1, 0] * 150,
    })
    config = AuditConfig(
        sensitive_columns=["district", "age_band"],
        target_column=target_column,
        prediction_column="prediction",
        confidence_level=0.90,
    )
    reference = {"district": "South", "age_band": "Adult"}
    comparison = {"district": "North", "age_band": "Adult"}

    result = audit(data, config, n_resamples=40, reference_group=reference)
    pair = {
        disparity.metric: disparity
        for disparity in result.disparities
        if disparity.comparison_group == comparison
    }

    ratio = pair["disparate_impact_ratio"]
    assert ratio.value == pytest.approx(1.50)
    assert ratio.reference_group == reference
    assert ratio.interval is not None
    assert ratio.interval.method == "stratified_bootstrap_percentile"
    assert ratio.bootstrap_metadata["valid_resamples"] == 40

    difference = pair["selection_rate_difference"]
    assert difference.value == pytest.approx(0.20)
    assert difference.reference_group == reference
    assert difference.interval is not None
    assert difference.interval.method == "newcombe"
    assert difference.interval.level == 0.90

    if target_column is None:
        assert set(pair) == {"selection_rate_difference", "disparate_impact_ratio"}
    else:
        assert pair["tpr_difference"].value == pytest.approx(0.20)
        expected = {"accuracy_ratio": 1.0, "precision_ratio": 1.0, "tpr_ratio": 1.5,
                    "fpr_ratio": 1.5, "fnr_ratio": 2 / 3}
        for metric, value in expected.items():
            estimate = pair[metric]
            assert estimate.value == pytest.approx(value)
            assert estimate.interval.method == "stratified_bootstrap_percentile"
            assert estimate.interval.level == .9
            assert estimate.bootstrap_metadata["valid_resamples"] == 40

    metadata = json.loads(result.to_json())["metadata"]
    assert metadata["reference_group"] == reference
    assert metadata["versions"]["python"]
    assert metadata["versions"]["statsmodels"]
    for name in ("operating_system", "scikit-learn", "fairlearn", "skops", "matplotlib", "reportlab"):
        assert metadata["versions"][name]


def test_audit_zero_reference_rate_keeps_difference_and_warns_about_ratio():
    data = pd.DataFrame({
        "district": ["North", "North", "South", "South"],
        "prediction": [1, 0, 0, 0],
    })
    config = AuditConfig(sensitive_columns=["district"], prediction_column="prediction")

    result = audit(data, config, n_resamples=40, reference_group={"district": "South"})
    disparities = {item.metric: item for item in result.disparities}

    ratio = disparities["disparate_impact_ratio"]
    assert ratio.value is None
    assert ratio.interval is None
    assert ratio.bootstrap_metadata["valid_resamples"] == 0
    assert disparities["selection_rate_difference"].value == 0.50
    assert any(
        warning.startswith("UNDEFINED_METRIC: disparate_impact_ratio")
        and "zero selection rate" in warning
        for warning in result.warnings
    )


def test_audit_rejects_reference_group_removed_by_missing_data_policy():
    data = pd.DataFrame({
        "district": ["North", "North", "South"],
        "prediction": [1, 0, None],
    })
    config = AuditConfig(
        sensitive_columns=["district"],
        prediction_column="prediction",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )

    with pytest.raises(ValueError, match="no matching group in the validated data"):
        audit(data, config, n_resamples=40, reference_group={"district": "South"})

def test_bootstrap_ratio_checks_both_group_identities(sample_result):
    with pytest.raises(ValueError, match="require distinct named groups"):
        pairwise_ratio_with_bootstrap(
            sample_result.by_group[0], sample_result.overall, "selection_rate", n_resamples=20, seed=42,
        )


def test_sparse_false_positive_counts_keep_the_ratio_without_a_bootstrap_interval():
    data = pd.DataFrame({
        "group": ["A"] * 4 + ["B"] * 4,
        "actual": [0, 0, 1, 1] * 2,
        "prediction": [1, 1, 1, 0, 1, 0, 0, 0],
    })
    config = AuditConfig(["group"], target_column="actual", prediction_column="prediction")
    result = audit(data, config, reference_group={"group": "B"}, n_resamples=300)
    ratio = next(estimate for estimate in result.disparities if estimate.metric == "fpr_ratio")
    assert ratio.value == 2
    assert ratio.interval is None
    assert 0 < ratio.bootstrap_metadata["valid_resamples"] < 300
    assert ratio.bootstrap_metadata["interval_unavailable_reason"] == "Some bootstrap draws had undefined results."
    groups = {summary.group_values["group"]: summary for summary in result.by_group}
    assert pairwise_ratio_with_bootstrap(groups["A"], groups["B"], "fpr", n_resamples=300, seed=42) == ratio
