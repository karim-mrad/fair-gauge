"""Validate confidence intervals with independent formulas and known populations."""

from math import hypot, sqrt
from statistics import NormalDist

import numpy as np
from scipy.stats import binom, binomtest

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.core.uncertainty import (
    demographic_parity_with_bootstrap_interval, equalized_odds_with_bootstrap_interval,
    newcombe_interval, wilson_interval,
)
from fair_gauge.results import PerformanceSummary, RateEstimate

from experiments.metric_validation import arms, close, require

CONFIDENCE = 0.95
COVERAGE_TRIALS = 600
COVERAGE_DRAWS = 500
REFERENCE_DRAWS = 5000


def rate(success, total):
    return RateEstimate(success, total, success / total if total else None)


def wilson_reference(success, total, level):
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = success / total
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / scale
    return max(0.0, center - radius), min(1.0, center + radius)


def newcombe_reference(k1, n1, k2, n2, level):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_reference(k1, n1, level)
    l2, u2 = wilson_reference(k2, n2, level)
    return p1 - p2 - hypot(p1 - l1, u2 - p2), p1 - p2 + hypot(p2 - l2, u1 - p1)


def bounds(interval):
    require(interval is not None, "Expected a defined interval")
    return interval.lower, interval.upper


def formula_checks():
    errors = {"wilson": [], "newcombe": []}
    for level in (0.90, 0.95, 0.99):
        for total in (1, 5, 20, 100):
            for success in range(total + 1):
                actual = bounds(wilson_interval(rate(success, total), confidence_level=level))
                expected = wilson_reference(success, total, level)
                errors["wilson"].append(max(abs(a - b) for a, b in zip(actual, expected, strict=True)))
        for n1, n2 in ((7, 11), (20, 30), (37, 15)):
            for k1 in range(n1 + 1):
                for k2 in range(n2 + 1):
                    actual = bounds(newcombe_interval(rate(k1, n1), rate(k2, n2), confidence_level=level))
                    expected = newcombe_reference(k1, n1, k2, n2, level)
                    errors["newcombe"].append(max(abs(a - b) for a, b in zip(actual, expected, strict=True)))
    require(wilson_interval(rate(0, 0)) is None, "Wilson returned an interval for a missing rate")
    require(newcombe_interval(rate(0, 0), rate(1, 3)) is None, "Newcombe returned an interval for a missing rate")
    for method, deviations in errors.items():
        close(max(deviations), 0.0, f"{method} formula grid")
    return {key: {"intervals_checked": len(values), "maximum_endpoint_error": max(values)}
            for key, values in errors.items()}


def contains(interval, parameter):
    return interval[0] - 1e-12 <= parameter <= interval[1] + 1e-12


def exact_coverage():
    wilson = []
    for n in (20, 100, 200):
        limits = [bounds(wilson_interval(rate(k, n))) for k in range(n + 1)]
        for p in (0.15, 0.50, 0.95):
            coverage = sum(float(weight) for weight, interval in zip(
                binom.pmf(np.arange(n + 1), n, p), limits, strict=True,
            ) if contains(interval, p))
            wilson.append({"n": n, "p": p, "coverage": coverage})

    newcombe = []
    n1, n2 = 20, 30
    grid = [[bounds(newcombe_interval(rate(k1, n1), rate(k2, n2))) for k2 in range(n2 + 1)]
            for k1 in range(n1 + 1)]
    for p1, p2 in ((0.40, 0.60), (0.05, 0.15), (0.50, 0.50)):
        probabilities = np.outer(binom.pmf(np.arange(n1 + 1), n1, p1), binom.pmf(np.arange(n2 + 1), n2, p2))
        enters = np.array([[contains(interval, p1 - p2) for interval in row] for row in grid])
        newcombe.append({"n1": n1, "n2": n2, "p1": p1, "p2": p2,
                         "coverage": float(probabilities[enters].sum())})
    return {"wilson": wilson, "newcombe": newcombe}


def exact_common_margin(rates):
    # The maximum deviation CDF is the product of independent binomial CDFs.
    supports = [np.abs(np.arange(item.denominator + 1) / item.denominator - item.value) for item in rates]
    pmfs = [binom.pmf(np.arange(item.denominator + 1), item.denominator, item.value) for item in rates]
    for threshold in np.unique(np.concatenate(supports)):
        probability = np.prod([mass[deviation <= threshold + 1e-14].sum()
                               for deviation, mass in zip(supports, pmfs, strict=True)])
        if probability >= CONFIDENCE:
            return float(threshold)
    raise AssertionError("Exact bootstrap distribution failed to reach the desired quantile")


def projected_gap(rates, margin):
    bounds_for_rates = [(max(0, item.value - margin), min(1, item.value + margin)) for item in rates]
    lowest = max(0, max(left for left, _ in bounds_for_rates) - min(right for _, right in bounds_for_rates))
    highest = max(right - left for i, (left, _) in enumerate(bounds_for_rates)
                  for j, (_, right) in enumerate(bounds_for_rates) if i != j)
    return lowest, highest


def selection_groups(observed):
    return [PerformanceSummary(item.denominator, {"selection_rate": item}) for item in observed]


def error_groups(tprs, fprs):
    return [PerformanceSummary(tp.denominator + fp.denominator, {"tpr": tp, "fpr": fp})
            for tp, fp in zip(tprs, fprs, strict=True)]


def bootstrap_references():
    observed = [rate(44, 100), rate(81, 150), rate(124, 200)]
    tprs = [rate(80, 100), rate(60, 100)]
    fprs = [rate(20, 100), rate(40, 100)]
    gap = demographic_parity_with_bootstrap_interval(selection_groups(observed), n_resamples=REFERENCE_DRAWS, seed=42)
    odds = equalized_odds_with_bootstrap_interval(error_groups(tprs, fprs), n_resamples=REFERENCE_DRAWS, seed=42)
    margin = exact_common_margin(tprs + fprs)
    expected = {
        "selection_gap": projected_gap(observed, exact_common_margin(observed)),
        "equalized_odds": tuple(map(max, zip(projected_gap(tprs, margin), projected_gap(fprs, margin), strict=True))),
    }
    actual = {"selection_gap": bounds(gap.interval), "equalized_odds": bounds(odds.interval)}

    data = arms(tp_b=60)
    result = audit(
        data, AuditConfig(["arm"], score_column="score", score_cutoff=0.5, score_operator=">="),
        reference_group={"arm": "A"}, n_resamples=1600,
    )
    ratio = next(value for value in result.disparities if value.metric == "disparate_impact_ratio")
    actual["selection_ratio"] = bounds(ratio.interval)
    numerator, denominator = np.arange(201), np.arange(1, 201)
    values = (numerator[:, None] / denominator[None, :]).ravel()
    mass = np.outer(binom.pmf(numerator, 200, 0.4), binom.pmf(denominator, 200, 0.5)).ravel()
    order = np.argsort(values)
    cdf = np.cumsum(mass[order]) / mass.sum()
    expected["selection_ratio"] = tuple(map(float, values[order][np.searchsorted(cdf, [0.025, 0.975])]))

    report = {}
    for name in actual:
        error = max(abs(a - b) for a, b in zip(actual[name], expected[name], strict=True))
        # Sampling tolerances are wider than numerical tolerances for analytic formulas.
        tolerance = 0.05 if name == "selection_ratio" else 0.025
        require(error <= tolerance, f"{name} resampled interval differs from its exact distribution")
        report[name] = {"app_interval": actual[name], "exact_bootstrap_reference": expected[name],
                        "maximum_endpoint_error": error, "sampling_tolerance": tolerance}
    require(ratio.bootstrap_metadata["valid_resamples"] == 1600, "Ratio reference lost resamples")
    repeat = demographic_parity_with_bootstrap_interval(
        selection_groups(observed), n_resamples=REFERENCE_DRAWS, seed=42,
    )
    require(repeat == gap, "Fixed-seed bootstrap interval failed to reproduce")
    boundary = demographic_parity_with_bootstrap_interval(
        selection_groups([rate(0, 20), rate(7, 20)]), n_resamples=REFERENCE_DRAWS, seed=42,
    )
    require(boundary.interval is None and "boundary" in boundary.bootstrap_metadata["interval_unavailable_reason"],
            "Boundary case failed to record why the interval is unavailable")
    sparse = audit(
        arms(tp_a=1, fp_a=0, tp_b=4, fp_b=0),
        AuditConfig(["arm"], score_column="score", score_cutoff=0.5, score_operator=">="),
        reference_group={"arm": "A"}, n_resamples=1600,
    )
    rare_ratio = next(item for item in sparse.disparities if item.metric == "disparate_impact_ratio")
    metadata = rare_ratio.bootstrap_metadata
    require(rare_ratio.value == 4.0 and rare_ratio.interval is None
            and metadata["interval_unavailable_reason"] == "Some bootstrap draws had undefined results.",
            "Rare named ratio should retain the point estimate and withhold the interval")
    expected_share = (199 / 200)**200
    invalid_share = metadata["excluded_resamples"] / metadata["attempted_resamples"]
    require(abs(invalid_share - expected_share) <= 0.05, "Rare ratio undefined draws exceed sampling tolerance")
    report["rare_selection_ratio"] = {
        "point_estimate": rare_ratio.value,
        "interval": None,
        "invalid_draws": metadata["excluded_resamples"],
        "attempted_draws": metadata["attempted_resamples"],
        "exact_probability_undefined_draw": expected_share,
        "interval_unavailable_reason": metadata["interval_unavailable_reason"],
    }
    return report


def simulate_coverage(*, population_seed, selection_sizes, selection_probabilities, positive_sizes,
                      negative_sizes, tpr_probabilities, fpr_probabilities):
    rng = np.random.default_rng(population_seed)
    selection = rng.binomial(selection_sizes, selection_probabilities, size=(COVERAGE_TRIALS, len(selection_sizes)))
    true_positives = rng.binomial(positive_sizes, tpr_probabilities, size=(COVERAGE_TRIALS, len(positive_sizes)))
    false_positives = rng.binomial(negative_sizes, fpr_probabilities, size=(COVERAGE_TRIALS, len(negative_sizes)))
    recorded = {"selection_gap": [], "equalized_odds": []}
    for i, (sel, tp, fp) in enumerate(zip(selection, true_positives, false_positives, strict=True)):
        settings = {"n_resamples": COVERAGE_DRAWS, "seed": 920 + i}
        gap = demographic_parity_with_bootstrap_interval(
            selection_groups([rate(int(k), int(n)) for k, n in zip(sel, selection_sizes, strict=True)]), **settings,
        )
        odds = equalized_odds_with_bootstrap_interval(
            error_groups([rate(int(k), int(n)) for k, n in zip(tp, positive_sizes, strict=True)],
                         [rate(int(k), int(n)) for k, n in zip(fp, negative_sizes, strict=True)]), **settings,
        )
        all_interior = {"selection_gap": np.all((sel > 0) & (sel < selection_sizes)),
                        "equalized_odds": np.all((tp > 0) & (tp < positive_sizes))
                        and np.all((fp > 0) & (fp < negative_sizes))}
        for name, item in (("selection_gap", gap), ("equalized_odds", odds)):
            if item.interval is None:
                require(not all_interior[name] and "boundary" in item.bootstrap_metadata["interval_unavailable_reason"],
                        f"{name} withheld an interval for a reason other than a boundary cell")
            else:
                require(all_interior[name], f"{name} returned an interval for a boundary cell")
                recorded[name].append(bounds(item.interval))

    truth = {
        "selection_gap": float(np.ptp(selection_probabilities)),
        "equalized_odds": float(max(np.ptp(tpr_probabilities), np.ptp(fpr_probabilities))),
    }

    def interior_probability(sizes, probabilities):
        return float(np.prod([1 - p**n - (1 - p)**n for n, p in zip(sizes, probabilities, strict=True)]))

    expected_availability = {
        "selection_gap": interior_probability(selection_sizes, selection_probabilities),
        "equalized_odds": interior_probability(positive_sizes, tpr_probabilities)
        * interior_probability(negative_sizes, fpr_probabilities),
    }
    result = {}
    for name, intervals in recorded.items():
        covered = sum(contains(interval, truth[name]) for interval in intervals)
        require(intervals, f"{name} reported no usable intervals in the simulation")
        require(all(0 <= lower <= upper <= 1 for lower, upper in intervals), f"{name} interval range")
        mc = binomtest(covered, len(intervals)).proportion_ci()
        result[name] = {
            "true_gap": truth[name],
            "trials": COVERAGE_TRIALS,
            "bootstrap_draws": COVERAGE_DRAWS,
            "reported_intervals": len(intervals),
            "withheld_at_boundary": COVERAGE_TRIALS - len(intervals),
            "exact_probability_all_observed_rates_interior": expected_availability[name],
            "covered": covered,
            "coverage_given_interval": covered / len(intervals),
            "coverage_monte_carlo_95_interval": [mc.low, mc.high],
            "mean_width": float(np.mean([upper - lower for lower, upper in intervals])),
        }
    return result


def simulated_coverage():
    return {
        "interior": simulate_coverage(
            population_seed=806, selection_sizes=[80, 120, 160], selection_probabilities=[0.35, 0.50, 0.65],
            positive_sizes=[100, 100], negative_sizes=[120, 120], tpr_probabilities=[0.70, 0.55],
            fpr_probabilities=[0.25, 0.40],
        ),
        "sparse": simulate_coverage(
            population_seed=807, selection_sizes=[25, 35, 50], selection_probabilities=[0.02, 0.08, 0.16],
            positive_sizes=[25, 25], negative_sizes=[30, 30], tpr_probabilities=[0.93, 0.85],
            fpr_probabilities=[0.03, 0.10],
        ),
    }

def confidence_validation():
    return {"confidence_level": CONFIDENCE, "formula_checks": formula_checks(), "exact_coverage": exact_coverage(),
            "bootstrap_references": bootstrap_references(), "simulated_coverage": simulated_coverage()}
