"""Check audited values against the source CSV and exported evidence."""

import json
from math import sqrt
from statistics import NormalDist, median

import pandas as pd
import pytest
from pypdf import PdfReader
from sklearn.model_selection import train_test_split

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.io.loader import load_csv
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.workflows import CLASSIFIERS, audit_csv, train_and_audit


def _read_json(result, path):
    return json.loads(export_json(result, path).read_text(encoding="utf-8"))


def _read_pdf(result, path):
    pdf = PdfReader(export_pdf(result, path))
    return " ".join(" ".join(page.extract_text() for page in pdf.pages).split())


def test_score_csv_audit_exports_known_counts_and_distinct_cutoff_rules(tmp_path):
    path = tmp_path / "risk.csv"
    path.write_text(
        "district,channel,housing,outcome,risk\n"
        "North,online,rental,1,4\n"
        "North,online,rental,1,5\n"
        "North,branch,owned,1,6\n"
        "North,branch,owned,0,8\n"
        "South,online,owned,0,7\n"
        "South,online,owned,0,4\n"
        "South,branch,rental,1,1\n"
        "South,branch,temporary,1,10\n"
        "South,branch,rental,0,\n",
        encoding="utf-8",
    )
    config = AuditConfig(
        sensitive_columns=["district", "channel", "housing"],
        target_column="outcome", positive_label=0, negative_label=1,
        score_column="risk", score_cutoff=5, score_operator="<=",
        missing_data=MissingDataPolicy(missing_required="exclude"),
        exclude_low_support=False,
    )
    run = audit_csv(load_csv(path), config, n_resamples=40)
    assert run.rows.index.tolist() == list(range(1, 9))
    explanation = run.explain(2)
    assert "original label 0" in explanation.text
    assert explanation.technical_view["decision_trace"]["rule_matches_prediction"]
    assert explanation.technical_view["decision_trace"]["operator"] == "<="

    compared = run.compare_cutoffs([5, 8], operator=">=")
    exported = _read_json(compared, tmp_path / "risk-audit.json")
    assert exported["metadata"]["labels"] == {"positive": 0, "negative": 1}
    assert exported["metadata"]["score_rule"] == {"column": "risk", "cutoff": 5, "operator": "<="}
    assert exported["metadata"]["threshold_exploration"]["operator"] == ">="
    assert exported["metadata"]["excluded_rows"] == [{"source_row_id": 9, "reasons": ["missing risk"]}]
    assert exported["overall"]["confusion_counts"] == {
        "true_positives": 1, "true_negatives": 2, "false_positives": 3, "false_negatives": 2,
    }
    rates = exported["overall"]["rates"]
    assert rates["accuracy"]["value"] == 3 / 8
    assert rates["precision"]["value"] == 1 / 4
    assert rates["tpr"]["value"] == 1 / 3
    assert rates["fpr"]["value"] == 3 / 5
    interval = rates["selection_rate"]["interval"]
    z = NormalDist().inv_cdf(0.975)
    half_width = z / (2 * sqrt(8 + z**2))
    assert interval["method"] == "wilson"
    assert interval["lower"] == pytest.approx(0.5 - half_width)
    assert interval["upper"] == pytest.approx(0.5 + half_width)

    assert [entry["overall"]["rates"]["selection_rate"]["numerator"]
            for entry in exported["threshold_results"]] == [5, 2]
    assert next(item["value"] for item in exported["disparities"]
                if item["metric"] == "demographic_parity_difference") == 1.0
    rare = next(group for group in exported["by_group"] if group["group_values"]["housing"] == "temporary")
    assert rare["row_count"] == 1
    assert any("SMALL_GROUP" in warning and "temporary" in warning for warning in exported["warnings"])

    text = _read_pdf(compared, tmp_path / "risk-audit.pdf")
    assert "risk <= 5" in text and "Positive when score >= 5 (8 rows)" in text
    assert "Positive when score >= 8 (8 rows)" in text
    assert "8 rows audited. 1 input row excluded." in text


def test_targetless_csv_exports_undefined_ratio_for_zero_reference_rate(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("district,decision\nNorth,1\nNorth,0\nSouth,0\nSouth,0\n", encoding="utf-8")
    config = AuditConfig(sensitive_columns=["district"], prediction_column="decision")
    result = audit(load_csv(path), config, reference_group={"district": "South"}, n_resamples=40)

    exported = _read_json(result, tmp_path / "labels-audit.json")
    assert exported["overall"]["confusion_counts"] is None
    disparities = {item["metric"]: item for item in exported["disparities"]}
    ratio = disparities["disparate_impact_ratio"]
    assert ratio["value"] is None and ratio["interval"] is None
    assert ratio["comparison_group"] == {"district": "North"}
    assert ratio["reference_group"] == {"district": "South"}
    assert "zero selection rate" in ratio["undefined_reason"]
    assert disparities["selection_rate_difference"]["value"] == 0.5
    assert disparities["selection_rate_difference"]["interval"]["method"] == "newcombe"

    text = _read_pdf(result, tmp_path / "labels-audit.pdf")
    assert "district = North divided by district = South" in text
    assert "Observed outcomes were unavailable" in text
    assert "zero selection rate" in text


@pytest.mark.parametrize("algorithm", list(CLASSIFIERS))
def test_preprocessing_learns_from_training_rows_and_handles_unseen_categories(tmp_path, algorithm):
    records = pd.DataFrame({
        "zone": ["East", "East", "West", "West"] * 6,
        "decision": ["accepted", "declined"] * 12,
        "balance_eur": [float(index) for index in range(24)],
        "application_source": ["portal", "agent"] * 12,
    })
    row_ids = pd.RangeIndex(1, 25)
    training, holdout = train_test_split(row_ids, test_size=6, stratify=records["decision"], random_state=42)
    records.loc[holdout - 1, "application_source"] = "unseen channel"
    records.loc[holdout - 1, "balance_eur"] += 10_000
    records.loc[training[0] - 1, "balance_eur"] = None
    seen_training_values = records.loc[training - 1, "balance_eur"].dropna().tolist()
    training_median = median(seen_training_values)
    expected_mean = (sum(seen_training_values) + training_median) / len(training)
    path = tmp_path / "train.csv"
    records.to_csv(path, index=False)

    config = AuditConfig(
        sensitive_columns=["zone"], target_column="decision", positive_label="accepted",
        feature_columns=["balance_eur", "application_source"],
    )
    run = train_and_audit(
        load_csv(path), config, algorithm=algorithm, feature_types={},
        held_out_fraction=0.25, n_resamples=40,
    )
    assert run.rows.index.tolist() == sorted(holdout)
    transformers = run.model._estimator.named_steps["columntransformer"].named_transformers_
    numeric = transformers["numeric"].named_steps
    assert numeric["simpleimputer"].statistics_[0] == training_median
    assert numeric["standardscaler"].mean_[0] == pytest.approx(expected_mean)
    categories = transformers["categorical"].named_steps["onehotencoder"].categories_[0]
    assert categories.tolist() == ["agent", "portal"]

    explanation = run.explain(int(min(holdout)))
    assert explanation.level == "verified_feature_effects"
    assert "original label 'accepted'" in explanation.text
    assert explanation.technical_view["attribution"]["reconstructed_probability"] == pytest.approx(
        run.rows.loc[min(holdout), "y_score"]
    )
    exported = _read_json(run.result, tmp_path / "fitted-audit.json")
    assert exported["metadata"]["training_split"]["training_rows"] == 18
    assert exported["metadata"]["labels"]["positive"] == "accepted"
    assert exported["overall"]["row_count"] == 6
