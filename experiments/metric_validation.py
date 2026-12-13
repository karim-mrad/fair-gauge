"""Independent fairness checks and controlled disparity experiments."""

from collections import defaultdict
from functools import partial

from fairlearn import metrics as fl
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig

SEED = 42
RESAMPLES = 400


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def close(actual, expected, detail):
    if pd.isna(expected):
        require(actual is None, f"{detail} expected an undefined estimate, got {actual}")
    else:
        require(actual is not None and abs(actual - expected) <= 1e-12,
                f"{detail} expected {expected}, got {actual}")


def outcome_rate(function, observed_class):
    def measure(observed, predicted):
        if not np.any(np.asarray(observed) == observed_class):
            return np.nan
        return function(observed, predicted, pos_label=1)

    return measure


OUTCOME_METRICS = {
    "accuracy": accuracy_score,
    "precision": partial(precision_score, zero_division=np.nan),
    "tpr": outcome_rate(fl.true_positive_rate, 1),
    "fpr": outcome_rate(fl.false_positive_rate, 0),
    "fnr": outcome_rate(fl.false_negative_rate, 1),
}
GAPS = {
    "demographic_parity_difference": ("selection_rate",),
    "equal_opportunity_difference": ("tpr",),
    "equalized_odds_difference": ("tpr", "fpr"),
    "predictive_parity_difference": ("precision",),
    "accuracy_difference": ("accuracy",),
}
FAIRLEARN_GAPS = {
    "demographic_parity_difference": fl.demographic_parity_difference,
    "equal_opportunity_difference": fl.equal_opportunity_difference,
    "equalized_odds_difference": fl.equalized_odds_difference,
}


def check_group(summary, observed, predicted, reference_rates, *, with_outcomes, label):
    counts = {"selection_rate": (int(np.count_nonzero(predicted == 1)), len(predicted))}
    checks = 1
    require(summary.row_count == len(predicted), f"{label} row count differs")
    if with_outcomes:
        tn, fp, fn, tp = (int(value) for value in confusion_matrix(observed, predicted, labels=[0, 1]).ravel())
        actual = summary.confusion_counts
        require((actual.true_negatives, actual.false_positives, actual.false_negatives, actual.true_positives)
                == (tn, fp, fn, tp), f"{label} scikit-learn confusion cells differ")
        counts.update({
            "accuracy": (tp + tn, len(predicted)), "precision": (tp, tp + fp),
            "tpr": (tp, tp + fn), "fpr": (fp, fp + tn), "fnr": (fn, tp + fn),
        })
        checks += 4
    else:
        require(summary.confusion_counts is None, f"{label} targetless run returned confusion cells")
    require(summary.rates.keys() == counts.keys(), f"{label} rate names differ")

    undefined = 0
    for name, (numerator, denominator) in counts.items():
        actual = summary.rates[name]
        require((actual.numerator, actual.denominator) == (numerator, denominator),
                f"{label} {name} counts differ")
        close(actual.value, reference_rates[name], f"{label} Fairlearn {name}")
        checks += 3
        if denominator == 0:
            require(actual.undefined_reason and actual.interval is None, f"{label} {name} undefined contract")
            undefined += 1
    return checks, undefined


def check_metrics(label, result, predicted, group_columns, observed=None):
    """Compare supplied labels and groups with library results and explicit denominators."""
    predicted = np.asarray(predicted, dtype=int)
    with_outcomes = observed is not None
    observed = np.asarray(observed, dtype=int) if with_outcomes else np.zeros(len(predicted), dtype=int)
    metrics = {"selection_rate": fl.selection_rate}
    if with_outcomes:
        metrics |= OUTCOME_METRICS
    frame = fl.MetricFrame(
        metrics=metrics, y_true=observed, y_pred=predicted,
        sensitive_features=group_columns.reset_index(drop=True),
    )
    columns = list(group_columns)
    expected_groups = defaultdict(list)
    for i, key in enumerate(group_columns.itertuples(index=False, name=None)):
        expected_groups[key].append(i)
    actual_groups = {tuple(summary.group_values[column] for column in columns): summary
                     for summary in result.by_group}
    require(actual_groups.keys() == expected_groups.keys(), f"{label} observed intersections differ")
    checks, undefined = check_group(
        result.overall, observed, predicted, frame.overall, with_outcomes=with_outcomes, label=label,
    )
    measured = {}
    for key, indices in expected_groups.items():
        row_key = key[0] if len(columns) == 1 else key
        measured[key] = {name: frame.by_group.at[row_key, name] for name in metrics}
        group_checks, group_undefined = check_group(
            actual_groups[key], observed[indices], predicted[indices], measured[key],
            with_outcomes=with_outcomes, label=f"{label} {key}",
        )
        checks += group_checks
        undefined += group_undefined

    names = GAPS if with_outcomes else {"demographic_parity_difference": GAPS["demographic_parity_difference"]}
    # Fairlearn compares every group, so check the gap over every group. When low-support
    # rates are left out of a headline, that gap is recorded in all_groups.
    gaps = {item.metric: item.all_groups or item for item in result.disparities if item.reference_group is None}
    require(gaps.keys() == names.keys(), f"{label} disparity names differ")
    differences = frame.difference(method="between_groups")
    for name, rates in names.items():
        values = [measured[key][rate] for key in measured for rate in rates]
        defined = len(measured) >= 2 and not np.isnan(values).any()
        expected = max(differences[rate] for rate in rates) if defined else np.nan
        close(gaps[name].value, expected, f"{label} MetricFrame gap {name}")
        checks += 1
        if defined and name in FAIRLEARN_GAPS:
            library_value = FAIRLEARN_GAPS[name](observed, predicted, sensitive_features=group_columns)
            close(gaps[name].value, library_value, f"{label} Fairlearn named disparity {name}")
            checks += 1
        if not defined:
            require(gaps[name].undefined_reason and gaps[name].interval is None, f"{label} {name} undefined contract")
            undefined += 1

    reference = result.metadata["reference_group"]
    pairs = [item for item in result.disparities if item.reference_group is not None]
    if reference is not None:
        key = tuple(reference[name] for name in columns)
        ref = measured[key]
        observed_pairs = set()
        for pair in pairs:
            require(pair.reference_group == reference, f"{label} reference group changed")
            comparison = tuple(pair.comparison_group[name] for name in columns)
            current = measured[comparison]
            if pair.metric.endswith("_ratio"):
                # Every shared rate has a directed ratio; the selection-rate one is the disparate impact ratio.
                rate = "selection_rate" if pair.metric == "disparate_impact_ratio" else pair.metric.removesuffix("_ratio")
                expected = current[rate] / ref[rate] if ref[rate] > 0 else np.nan
            else:
                rate = pair.metric.removesuffix("_difference")
                expected = current[rate] - ref[rate]
            close(pair.value, expected, f"{label} named comparison {pair.metric} {comparison}")
            checks += 1
            if pd.isna(expected):
                require(pair.undefined_reason and pair.interval is None, f"{label} named comparison undefined contract")
                undefined += 1
            observed_pairs.add((comparison, pair.metric))
        expected_pairs = {
            (comparison, name)
            for comparison in measured if comparison != key
            for metric in metrics
            for name in (f"{metric}_difference",
                         "disparate_impact_ratio" if metric == "selection_rate" else f"{metric}_ratio")
        }
        require(observed_pairs == expected_pairs and len(pairs) == len(expected_pairs), f"{label} named comparison identities")
    else:
        require(not pairs, f"{label} returned a pair without a named reference")
    return {"rows": len(predicted), "groups": len(measured), "scalar_comparisons": checks,
            "undefined_contract_checks": undefined}


def arms(tp_a=80, fp_a=20, tp_b=80, fp_b=20):
    """Construct two balanced populations with controlled errors at cutoff 0.5."""
    return pd.DataFrame(
        [(arm, truth, 0.8 if predicted else 0.2)
         for arm, tp, fp in (("A", tp_a, fp_a), ("B", tp_b, fp_b))
         for truth, count in ((1, tp), (0, fp))
         for predicted in [1] * count + [0] * (100 - count)],
        columns=["arm", "truth", "score"],
    )


def synthetic_validation():
    # Expectations follow from the fixed confusion cells, independent of both libraries.
    scenarios = [
        ("symmetric", 80, 20, 0.0, 0.0, 0.0),
        ("missed_positive_ramp_10pp", 70, 20, 0.05, 0.1, 0.1),
        ("missed_positive_ramp_20pp", 60, 20, 0.1, 0.2, 0.2),
        ("missed_positive_ramp_30pp", 50, 20, 0.15, 0.3, 0.3),
        ("false_alarm_injection", 80, 40, 0.1, 0.0, 0.2),
        ("equal_selection_unequal_errors", 60, 40, 0.0, 0.2, 0.2),
    ]
    config = AuditConfig(
        ["arm"], target_column="truth", score_column="score", score_cutoff=0.5, score_operator=">=",
        score_scale="probability", random_state=SEED,
    )
    checked = []
    for label, tp, fp, dp, opportunity, odds in scenarios:
        data = arms(tp_b=tp, fp_b=fp)
        result = audit(data, config, reference_group={"arm": "A"}, n_resamples=RESAMPLES)
        reference = check_metrics(label, result, data.score.ge(0.5), data[["arm"]], data.truth)
        expected = dict(zip(
            ("demographic_parity_difference", "equal_opportunity_difference", "equalized_odds_difference"),
            (dp, opportunity, odds), strict=True,
        ))
        gaps = {item.metric: item.value for item in result.disparities if item.reference_group is None}
        for name, value in expected.items():
            close(gaps[name], value, f"{label} hand-calculated {name}")
        ratios = [item.value for item in result.disparities if item.metric == "disparate_impact_ratio"]
        require(len(ratios) == 1, "Expected one B over A named ratio")
        close(ratios[0], (tp + fp) / 100, f"{label} hand-calculated B over A ratio")
        checked.append({"scenario": label, "B_tp": tp, "B_fp": fp, "gaps": gaps,
                        "B_over_A_selection_ratio": ratios[0], **reference})

    sparse = pd.DataFrame(
        {
            "region": ["North", "North", "North", "South", "South", "South"],
            "channel": ["web", "web", "web", "phone", "phone", "web"],
            "district": ["East", "East", "East", "West", "West", "East"],
            "observed": ["yes", "no", "yes", "yes", "no", "no"],
            "decision": ["no", "no", "no", "yes", "no", "yes"],
        },
    )
    attributes = ["region", "channel", "district"]
    sparse_config = AuditConfig(attributes, target_column="observed", prediction_column="decision",
                                positive_label="yes", negative_label="no", min_group_size=2)
    reference_group = {"region": "North", "channel": "web", "district": "East"}
    result = audit(sparse, sparse_config, reference_group=reference_group, n_resamples=RESAMPLES)
    sparse_check = check_metrics(
        "three-way sparse intersection", result, sparse.decision.eq("yes"),
        sparse[attributes], sparse.observed.eq("yes"),
    )
    require(any("SMALL_GROUP" in message for message in result.warnings), "Expected a tiny-cell warning")
    targetless = audit(
        sparse.drop(columns="observed"),
        AuditConfig(attributes, prediction_column="decision", positive_label="yes", negative_label="no"),
        reference_group=reference_group, n_resamples=RESAMPLES,
    )
    targetless_check = check_metrics("targetless", targetless, sparse.decision.eq("yes"), sparse[attributes])
    return {"controlled_scenarios": checked, "sparse_intersection": sparse_check, "targetless": targetless_check}
