"""Overall gaps leave out rates on too few cases and still report the gap over every group."""

from itertools import permutations
import json

import pandas as pd
from pypdf import PdfReader
import pytest
from statsmodels.stats.proportion import proportion_confint

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.core.uncertainty import (
    accuracy_with_bootstrap_interval,
    demographic_parity_with_bootstrap_interval,
    equal_opportunity_with_bootstrap_interval,
    equalized_odds_with_bootstrap_interval,
    gap_with_adjusted_exact_interval,
    predictive_parity_with_bootstrap_interval,
)
from fair_gauge.core.fairness import (
    accuracy_difference,
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    predictive_parity_difference,
)
from fair_gauge.gui.presentation import audit_text
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.reporting.interpretation import fairness_findings
from fair_gauge.results import ExcludedRate
from fair_gauge.workflows import audit_csv

EXACT = "bonferroni_clopper_pearson"


def _rows(group, negatives, false_positives, positives, true_positives):
    """Rows for one group with the given observed negatives and positives and their decisions."""
    observed = [0] * negatives + [1] * positives
    decision = ([1] * false_positives + [0] * (negatives - false_positives)
                + [1] * true_positives + [0] * (positives - true_positives))
    return pd.DataFrame({"group": group, "observed": observed, "decision": decision})


def _student_like():
    # Group A has one observed negative, like the Student group behind the 100-point gap.
    return pd.concat([
        _rows("A", 1, 0, 20, 15),    # FPR 0/1, TPR 15/20
        _rows("B", 12, 6, 20, 16),   # FPR 6/12, TPR 16/20
        _rows("C", 12, 3, 20, 12),   # FPR 3/12, TPR 12/20
    ], ignore_index=True)


def _config(**settings):
    return AuditConfig(["group"], target_column="observed", prediction_column="decision",
                       negative_label=0, **settings)


def _gaps(result):
    return {item.metric: item for item in result.disparities if item.reference_group is None}


def _exact_gap_bounds(families, level=0.95):
    """Independent Bonferroni Clopper-Pearson gap bounds: all ordered pairs, largest component."""
    counts = [rate for family in families for rate in family]
    lower, upper = proportion_confint([n for n, _ in counts], [d for _, d in counts],
                                      alpha=(1 - level) / len(counts), method="beta")
    smallest, largest, start = [], [], 0
    for family in families:
        bounds = list(zip(lower[start:start + len(family)], upper[start:start + len(family)]))
        start += len(family)
        smallest.append(max(0.0, max(low for low, _ in bounds) - min(high for _, high in bounds)))
        largest.append(max(bounds[i][1] - bounds[j][0] for i, j in permutations(range(len(bounds)), 2)))
    return max(smallest), max(largest)


def test_one_case_rate_is_left_out_of_the_headline_but_reported_with_every_group():
    result = audit(_student_like(), _config(), n_resamples=200)
    gaps = _gaps(result)

    odds = gaps["equalized_odds_difference"]
    assert odds.excluded_rates == [ExcludedRate({"group": "A"}, "fpr", 1)]
    # TPR gap 0.8 - 0.6 over all groups. FPR gap 0.5 - 0.25 without group A.
    assert odds.value == pytest.approx(0.25)
    assert odds.interval.method == "stratified_bootstrap_simultaneous_bounds"
    assert odds.interval.lower <= odds.value <= odds.interval.upper

    everyone = odds.all_groups
    assert everyone.value == pytest.approx(0.5)
    assert everyone.excluded_rates is None and everyone.all_groups is None
    assert everyone.interval.method == EXACT
    expected = _exact_gap_bounds([[(15, 20), (16, 20), (12, 20)], [(0, 1), (6, 12), (3, 12)]])
    assert (everyone.interval.lower, everyone.interval.upper) == pytest.approx(expected, abs=1e-12)

    # Gaps that only use well-supported rates are unchanged and carry no all-groups copy.
    opportunity = gaps["equal_opportunity_difference"]
    assert opportunity.value == pytest.approx(0.2)
    assert opportunity.excluded_rates == [] and opportunity.all_groups is None

    notice = next(w for w in result.warnings if w.startswith("HEADLINE_EXCLUDES_LOW_SUPPORT: equalized_odds"))
    assert "{'group': 'A'} fpr (1 case)" in notice
    assert "Including every group, the gap is 50 percentage points" in notice
    assert result.metadata["exclude_low_support"] is True


def test_exclusion_is_decided_per_rate_not_per_group():
    result = audit(_student_like(), _config(), n_resamples=50)
    gaps = _gaps(result)
    # Group A's 20 observed positives keep it in the TPR part and in every other gap.
    for name in ("demographic_parity_difference", "equal_opportunity_difference",
                 "predictive_parity_difference", "accuracy_difference"):
        assert gaps[name].excluded_rates == []
    assert [item.rate for item in gaps["equalized_odds_difference"].excluded_rates] == ["fpr"]


def test_headline_is_undefined_when_fewer_than_two_groups_have_enough_cases():
    data = pd.concat([_rows("A", 3, 1, 20, 15), _rows("B", 12, 6, 20, 16)], ignore_index=True)
    result = audit(data, _config(), n_resamples=50)
    odds = _gaps(result)["equalized_odds_difference"]

    assert odds.value is None and odds.interval is None
    assert odds.undefined_reason == (
        "Fewer than two groups have at least 10 observed negatives for the false positive rate."
    )
    assert odds.all_groups.value == pytest.approx(max(16 / 20 - 15 / 20, 6 / 12 - 1 / 3))
    assert any(w.startswith("UNDEFINED_METRIC: equalized_odds_difference. Fewer than two groups")
               for w in result.warnings)
    finding = next(item for item in fairness_findings(result) if item.title == "Equalized odds")
    assert finding.status == "Insufficient data"
    assert "Left out of this gap because they have fewer than 10 cases" in finding.text
    assert "A false-positive rate (3 observed negatives)" in finding.text


def test_switching_the_filter_off_reproduces_the_gaps_over_every_group():
    data = _student_like()
    off = audit(data, _config(exclude_low_support=False), n_resamples=120)
    summaries = off.by_group
    settings = {"n_resamples": 120, "seed": 42, "confidence_level": 0.95}

    bootstrap = _gaps(off)
    legacy = {
        "demographic_parity_difference": demographic_parity_with_bootstrap_interval(summaries, **settings),
        "equal_opportunity_difference": equal_opportunity_with_bootstrap_interval(summaries, **settings),
        "equalized_odds_difference": equalized_odds_with_bootstrap_interval(summaries, **settings),
        "predictive_parity_difference": predictive_parity_with_bootstrap_interval(summaries, **settings),
        "accuracy_difference": accuracy_with_bootstrap_interval(summaries, **settings),
    }
    for name, expected in legacy.items():
        if (expected.bootstrap_metadata or {}).get("interval_unavailable_reason"):
            continue  # The new path falls back to exact limits here instead.
        assert bootstrap[name] == expected

    exact = _gaps(audit(data, _config(exclude_low_support=False, gap_interval_method=EXACT), n_resamples=2))
    measures = {
        "demographic_parity_difference": (demographic_parity_difference, ("selection_rate",)),
        "equal_opportunity_difference": (equal_opportunity_difference, ("tpr",)),
        "equalized_odds_difference": (equalized_odds_difference, ("tpr", "fpr")),
        "predictive_parity_difference": (predictive_parity_difference, ("precision",)),
        "accuracy_difference": (accuracy_difference, ("accuracy",)),
    }
    for name, (measure, keys) in measures.items():
        assert exact[name] == gap_with_adjusted_exact_interval(measure(summaries), summaries, keys)
        assert exact[name].excluded_rates is None and exact[name].all_groups is None
    assert exact["equalized_odds_difference"].value == pytest.approx(0.5)
    assert not any(w.startswith("HEADLINE_EXCLUDES_LOW_SUPPORT") for w in
                   audit(data, _config(exclude_low_support=False), n_resamples=20).warnings)


def test_a_zero_rate_falls_back_to_exact_limits_instead_of_no_interval():
    data = pd.DataFrame({"group": ["A"] * 12 + ["B"] * 12, "decision": [0] * 12 + [1] * 6 + [0] * 6})
    result = audit(data, AuditConfig(["group"], prediction_column="decision", negative_label=0), n_resamples=50)
    parity, = result.disparities

    assert parity.value == pytest.approx(0.5)
    assert parity.interval.method == EXACT
    assert (parity.interval.lower, parity.interval.upper) == pytest.approx(
        _exact_gap_bounds([[(0, 12), (6, 12)]]), abs=1e-12)
    assert parity.bootstrap_metadata["exact_fallback_reason"] == "A rate is at the boundary (0 or 1)."
    assert "interval_unavailable_reason" not in parity.bootstrap_metadata
    assert any(w.startswith("EXACT_INTERVAL_FALLBACK: demographic_parity_difference.") for w in result.warnings)
    assert not any(w.startswith("BOOTSTRAP_UNAVAILABLE") for w in result.warnings)
    finding, = fairness_findings(result)
    assert "adjusted exact limits because a group rate was 0% or 100%" in finding.text


def test_review_verdict_uses_the_headline_without_low_support_rates():
    data = _student_like()
    kept = audit(data, _config(min_group_size=10, review_limit_pp=100), n_resamples=200)
    finding = next(item for item in fairness_findings(kept) if item.title == "Equalized odds")
    assert finding.status == "Within review limit"
    assert "Including every group, the gap is 50 percentage points" in finding.text

    # Counting the one-case rate makes the same comparison unreliable.
    everyone = audit(data, _config(min_group_size=10, review_limit_pp=100, exclude_low_support=False),
                     n_resamples=200)
    finding = next(item for item in fairness_findings(everyone) if item.title == "Equalized odds")
    assert finding.status == "Insufficient data"


def test_exports_show_both_gaps_and_the_left_out_rates(tmp_path):
    result = audit(_student_like(), _config(), n_resamples=100)
    document = json.loads(export_json(result, tmp_path / "audit.json").read_text(encoding="utf-8"))
    odds = next(item for item in document["disparities"] if item["metric"] == "equalized_odds_difference")
    assert odds["excluded_rates"] == [{"group_values": {"group": "A"}, "rate": "fpr", "denominator": 1}]
    assert odds["all_groups"]["value"] == pytest.approx(0.5)
    assert document["metadata"]["exclude_low_support"] is True

    pdf = export_pdf(result, tmp_path / "audit.pdf")
    text = " ".join(" ".join(page.extract_text().split()) for page in PdfReader(pdf).pages)
    assert "Rates left out of the overall gaps" in text
    assert "Every group, including low-support rates" in text
    assert "Low-support rates in overall gaps Left out" in text
    assert "equalized odds difference, every group" in audit_text(result).lower()


def test_cutoff_comparisons_keep_the_audit_setting():
    data = _student_like().assign(score=lambda frame: frame.decision.astype(float))
    for setting in (True, False):
        run = audit_csv(data.drop(columns="decision"), AuditConfig(
            ["group"], target_column="observed", negative_label=0, score_column="score",
            score_scale="probability", score_operator=">=", score_cutoff=.5, exclude_low_support=setting,
        ), n_resamples=20)
        alternative, = run.compare_cutoffs([.5], operator=">=").threshold_results
        odds = next(item for item in alternative.disparities if item.metric == "equalized_odds_difference")
        assert (odds.excluded_rates is not None) is setting


def test_the_setting_must_be_a_boolean():
    with pytest.raises(ValueError, match="exclude_low_support"):
        AuditConfig(["group"], prediction_column="decision", exclude_low_support="yes")
