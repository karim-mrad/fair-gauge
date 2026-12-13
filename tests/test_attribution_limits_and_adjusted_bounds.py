import json
from collections import Counter

import numpy as np
import pandas as pd
from pypdf import PdfReader
import pytest
from scipy.stats import binomtest
from sklearn.tree import DecisionTreeClassifier
from skops.io import dump

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.core.attribution import AttributionLimits, probability_effects
from fair_gauge.explainability import explain_case
from fair_gauge.fitted_explainability import FittedModelExplainer
from fair_gauge.gui.presentation import technical_text
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.workflows import audit_csv, import_and_audit, train_and_audit

ADJUSTED = "bonferroni_clopper_pearson"


def fitted_explanation(provider, row=1):
    return explain_case(provider.evaluation_rows.iloc[row].to_dict(), provider.metadata, model=provider)


@pytest.mark.parametrize(("width", "categories"), [(1, 0), (3, 3), (7, 2), (12, 0), (80, 3)])
def test_training_and_explanation_use_original_feature_dimensions(width, categories):
    rng = np.random.default_rng(180 + width)
    names = [f"feature_{i}" for i in range(width)]
    features = {name: "categorical" if i < categories else "numeric" for i, name in enumerate(names)}
    frame = pd.DataFrame(rng.normal(size=(48, width)), columns=names)
    for name in names[:categories]:
        frame[name] = rng.choice(["blue", "green", "red"], size=len(frame))
    frame["group"] = ["A", "B"] * 24
    frame["truth"] = [0, 1] * 24
    config = AuditConfig(["group"], target_column="truth", negative_label=0, feature_columns=names)
    limits = AttributionLimits(max_permutations=16)
    run = train_and_audit(frame, config, algorithm="Logistic Regression", feature_types=features,
                          n_resamples=12, cutoff=.5, explanation_limits=limits)
    row = run.rows.index[-1]
    explanation = run.explain(row)
    tech = explanation.technical_view["attribution"]
    assert {term["feature"] for term in tech["ranked_features"]} == set(names)
    assert list(run.result.metadata["feature_types"]) == names
    assert tech["computation"]["original_features"] == width
    assert tech["computation"]["fitted_features"] == width + 2 * categories
    assert tech["probability_error"] <= 1e-12
    assert tech["reconstructed_probability"] == pytest.approx(run.rows.loc[row, "y_score"], abs=1e-12)
    assert tech["exact_shapley"] is (width <= 7)
    if width > 7:
        assert tech["convergence"]["status"] == "unconverged"
        assert "Approximate" in explanation.text and "stopped before meeting" in explanation.text
        assert "heuristic" in technical_text(explanation)
    else:
        assert tech["computation"]["exact_subsets"] == 2**width
    assert "Causal or group fairness conclusions require separate evidence." in explanation.text
    json.dumps(explanation.technical_view, allow_nan=False)


def test_import_preserves_high_feature_bits_and_schema(tmp_path):
    features = pd.DataFrame(np.zeros((8, 72)), columns=[f"x{i}" for i in range(72)])
    features["x71"] = [0, 1] * 4
    model = DecisionTreeClassifier(random_state=2).fit(features, [0, 1] * 4)
    path = tmp_path / "wide.skops"
    dump(model, path)
    config = AuditConfig(["group"], target_column="observed", negative_label=0)
    frame = features.assign(group=["A", "B"] * 4, observed=[0, 1] * 4)
    run = import_and_audit(frame, config, path=path, feature_types={}, n_resamples=12,
                           trusted_types=("sklearn.tree._tree.Tree",), cutoff=.5,
                           explanation_limits=AttributionLimits(max_permutations=8))
    result = run.explain(2)
    attr = result.technical_view["attribution"]
    assert attr["ranked_features"][0]["feature"] == "x71"
    assert attr["ranked_features"][0]["contribution"] == .5
    assert attr["computation"]["original_features"] == 72
    assert attr["background"]["rows"] == 8
    assert attr["probability_error"] == 0
    with pytest.raises(ValueError, match="x71"):
        import_and_audit(frame.drop(columns=["x71"]), config, path=path, feature_types={},
                         trusted_types=("sklearn.tree._tree.Tree",))
    with pytest.raises(ValueError, match="order"):
        FittedModelExplainer(model, features[features.columns[::-1]], positive_label=1)


def score_fixture(width=4):
    return pd.DataFrame([[0.] * width, [1.] * width], columns=[f"x{i}" for i in range(width)])


def test_sampling_reuses_masks_and_confirms_stability():
    frame = score_fixture()
    visits = Counter()

    def score(hybrids):
        visits.update(map(tuple, hybrids.to_numpy()))
        return hybrids.to_numpy().sum(axis=1) / 4

    limits = AttributionLimits(max_exact_subsets=0)
    effects, budget, status = probability_effects(frame, score, baseline=0., probability=1.,
                                                   fitted_width=4, tree_work=0, limits=limits)
    np.testing.assert_allclose(effects, [.25] * 4, rtol=0, atol=1e-12)
    assert status["status"] == "converged" and status["permutations"] == 128
    assert status["max_heuristic_mc_half_width"] == 0
    assert budget["scored_rows"] == len(visits) == 16
    assert max(visits.values()) == 1


def test_exact_selection_accounts_for_fitted_width_and_predicted_work():
    frame = score_fixture()
    score = lambda h: h.to_numpy().mean(axis=1)
    limits = AttributionLimits(max_exact_work=512, max_permutations=8)
    _, exact, _ = probability_effects(frame, score, baseline=0., probability=1.,
                                      fitted_width=4, tree_work=0, limits=limits)
    _, approximate, diagnostic = probability_effects(frame, score, baseline=0., probability=1.,
                                                     fitted_width=80, tree_work=150, limits=limits)
    assert exact["exact_subsets"] == 16
    assert approximate["exact_subsets"] is None
    assert diagnostic["status"] == "unconverged"
    assert diagnostic["stop_reason"] == "permutation_limit"


def test_compute_limit_stops_between_complete_pairs_and_reconstructs():
    frame = score_fixture()
    limits = AttributionLimits(max_exact_work=0, max_score_evaluations=8)
    result, budget, diagnostic = probability_effects(
        frame, lambda h: h.to_numpy().mean(axis=1), baseline=0., probability=1.,
        fitted_width=4, tree_work=0, limits=limits,
    )
    assert budget["scored_rows"] == 8
    assert diagnostic["permutations"] == 2 and diagnostic["status"] == "unconverged"
    assert diagnostic["stop_reason"] == "score_evaluation_limit"
    assert result.sum() == 1


def test_multirow_background_counts_each_hybrid_against_the_budget():
    frame = pd.DataFrame([[0., 0.], [1., 0.], [1., 1.]], columns=["a", "b"])
    seen = []

    def score(hybrids):
        seen.append(len(hybrids))
        return hybrids.to_numpy().mean(axis=1)

    terms, budget, diagnostic = probability_effects(
        frame, score, baseline=.25, probability=1., fitted_width=2, tree_work=0,
        limits=AttributionLimits(max_score_evaluations=8),
    )
    assert budget["scored_rows"] == sum(seen) == 8
    assert budget["background_rows"] == 2 and diagnostic["status"] == "exact"
    np.testing.assert_allclose(terms, [.25, .5], rtol=0, atol=1e-12)


@pytest.mark.parametrize(("background_rows", "tree_work"), [(16, 40), (32, 0)])
def test_default_work_limit_allows_ten_feature_bank_explanations(background_rows, tree_work):
    inputs = score_fixture(width=10).iloc[[0] * background_rows + [1]]
    effects, budget, diagnostic = probability_effects(
        inputs, lambda hybrids: hybrids.to_numpy().mean(axis=1), baseline=0., probability=1.,
        fitted_width=29, tree_work=tree_work, limits=AttributionLimits(),
    )
    assert diagnostic["status"] == "exact"
    assert budget["exact_subsets"] == 1024
    assert budget["scored_rows"] == 1024 * background_rows
    np.testing.assert_allclose(effects, [.1] * 10, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("size", "reference_choice", "limits", "exact_work", "exact"), [
    (16, "audit", None, 1_500_000, True),
    (32, "audit", None, 3_000_000, True),
    (32, "group", None, 3_000_000, True),
    (32, "exact rows", None, 1_500_000, False),
    (32, "audit", AttributionLimits(max_exact_work=1_000_000, max_permutations=8), 1_000_000, False),
])
def test_large_background_work_limit_applies_to_full_seeded_samples(size, reference_choice, limits, exact_work, exact):
    names = [f"x{i}" for i in range(9)]
    frame = pd.DataFrame(np.random.default_rng(42).random((240, len(names))), columns=names)
    frame["category"] = [f"category-{i % 40}" for i in range(len(frame))]
    frame["group"] = ["B"] * 16 + ["A"] * (len(frame) - 16)
    frame["truth"] = frame["x0"].gt(.5).astype(int)
    config = AuditConfig(["group"], target_column="truth", feature_columns=[*names, "category"])
    run = train_and_audit(frame, config, algorithm="Decision Tree", feature_types={"category": "categorical"},
                          background_size=size, explanation_limits=limits, n_resamples=10)
    options = {
        "audit": {},
        "group": {"reference_group": {"group": "A"}},
        "exact rows": {"reference_rows": run.rows.index[:32].tolist()},
    }
    explanation = run.explain(run.rows.index[0], **options[reference_choice])
    attribution = explanation.technical_view["attribution"]
    budget = attribution["computation"]
    defaults = AttributionLimits()
    assert attribution["background"]["rows"] == size
    assert budget["limits"]["max_exact_work"] == exact_work
    assert budget["limits"]["max_working_bytes"] == defaults.max_working_bytes
    assert budget["limits"]["max_score_evaluations"] == defaults.max_score_evaluations
    assert budget["scored_rows"] <= defaults.max_score_evaluations
    assert attribution["exact_shapley"] is exact
    if not exact:
        assert "Sampling status" in technical_text(explanation)


def test_workspace_limit_preserves_verified_decision_trace():
    frame = score_fixture()
    estimator = DecisionTreeClassifier(random_state=5).fit(frame, [0, 1])
    provider = FittedModelExplainer(estimator, frame, positive_label=1, cutoff=.5,
                                    limits=AttributionLimits(max_working_bytes=128))
    explanation = fitted_explanation(provider)
    assert explanation.level == "decision_rule"
    assert explanation.feature_evidence_reason == "attribution_budget_limited"
    assert "workspace limit" in explanation.feature_evidence_message
    assert "attribution" not in explanation.technical_view


@pytest.mark.parametrize("kwargs", [
    {"max_score_evaluations": 1}, {"max_permutations": 3}, {"max_working_bytes": 0},
    {"max_exact_subsets": -1}, {"mc_half_width": float("nan")}, {"checkpoint_change": 0},
])
def test_invalid_attribution_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AttributionLimits(**kwargs)


def test_adjusted_boundary_bounds_match_independent_binomial_limits():
    frame = pd.DataFrame({"group": ["A"] * 5 + ["B"] * 11, "decision": [0] * 5 + [1] * 11})
    config = AuditConfig(["group"], prediction_column="decision", negative_label=0, gap_interval_method=ADJUSTED,
                         exclude_low_support=False)
    exact = audit(frame, config, n_resamples=10)
    gap, = exact.disparities
    a = binomtest(0, 5).proportion_ci(confidence_level=.975)
    b = binomtest(11, 11).proportion_ci(confidence_level=.975)
    assert gap.interval.method == ADJUSTED
    assert gap.value == 1
    assert gap.interval.lower == pytest.approx(max(0, b.low - a.high), abs=1e-12)
    assert gap.interval.upper == 1
    assert gap.bootstrap_metadata is None
    assert exact.metadata["gap_interval_method"] == ADJUSTED
    assert any("SMALL_GROUP" in w for w in exact.warnings)
    legacy = audit(frame, AuditConfig(["group"], prediction_column="decision", negative_label=0,
                                      exclude_low_support=False), n_resamples=10)
    # The bootstrap cannot run at a 0% or 100% rate, so the gap falls back to the exact limits.
    assert legacy.disparities[0].interval == gap.interval
    assert "boundary" in legacy.disparities[0].bootstrap_metadata["exact_fallback_reason"]
    assert legacy.metadata["gap_interval_method"] == "bootstrap"


def test_adjusted_equalized_odds_preserves_undefined_outcome_and_precision():
    frame = pd.DataFrame({"group": ["A", "A", "B", "B"], "observed": [0, 1, 0, 0],
                          "decision": [0, 1, 0, 0]})
    result = audit(frame, AuditConfig(["group"], target_column="observed", prediction_column="decision",
                                      negative_label=0, gap_interval_method=ADJUSTED,
                                      exclude_low_support=False), n_resamples=12)
    gaps = {item.metric: item for item in result.disparities}
    assert gaps["demographic_parity_difference"].interval.method == ADJUSTED
    for name in ("equal_opportunity_difference", "equalized_odds_difference", "predictive_parity_difference"):
        item = gaps[name]
        assert item.value is None and item.interval is None and item.undefined_reason
    assert any(w.startswith("WIDE_INTERVAL: demographic_parity_difference") for w in result.warnings)
    assert any(w.startswith("LOW_DENOMINATOR:") for w in result.warnings)


def test_adjusted_method_is_used_by_cutoffs_and_both_exports(tmp_path):
    frame = pd.DataFrame({"group": ["A", "A", "B", "B"], "observed": [0, 1, 0, 1],
                          "score": [.2, .9, .1, .6]})
    run = audit_csv(frame, AuditConfig(["group"], target_column="observed", negative_label=0, score_column="score",
                                     score_scale="probability", score_operator=">=", score_cutoff=.5,
                                     gap_interval_method=ADJUSTED, exclude_low_support=False), n_resamples=12)
    result = run.compare_cutoffs([.8], operator=">=")
    document = json.loads(export_json(result, tmp_path / "phase3.json").read_text(encoding="utf-8"))
    pdf = export_pdf(result, tmp_path / "phase3.pdf")
    text = " ".join(" ".join(page.extract_text().split()) for page in PdfReader(pdf).pages)
    assert "Overall gap intervals Adjusted exact binomial" in text
    assert "bonferroni clopper pearson" in text
    for scope in [document, *document["threshold_results"]]:
        interval = next(row["interval"] for row in scope["disparities"]
                        if row["metric"] == "demographic_parity_difference")
        assert interval["method"] == ADJUSTED
        assert f"[{interval['lower']:.4g}, {interval['upper']:.4g}]" in text
    assert "WIDE_INTERVAL" in text
