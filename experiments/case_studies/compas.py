"""Case study 3: moving a gap instead of closing it, on ProPublica's COMPAS records.

The COMPAS CSV is downloaded at run time from ProPublica's GitHub repository at a fixed commit and checked
against a SHA-256 hash. It is never stored in this repository.

Steps:
1. Apply ProPublica's standard filters (6,172 rows).
2. Train a logistic regression in FairGauge on a 70/30 split. Race and sex are not model inputs.
3. Adjust the decisions with Fairlearn's ThresholdOptimizer (equalized odds), fitted on the training rows of the
   race groups that have enough people. Smaller groups keep the original 0.5 cutoff.
4. Audit the original and the adjusted decisions with FairGauge and compare the equalized-odds gap among the
   supported groups and across all groups.
5. Record FairGauge's own headline gaps, which leave out rates on fewer than the minimum rate denominator
   (10 by default), the same gaps over every group, and the rates each headline leaves out.
"""

from fairlearn.postprocessing import ThresholdOptimizer
import numpy as np
import pandas as pd

from experiments.dataset_independence import dataset_path
from fair_gauge.config import AuditConfig
from fair_gauge.workflows import _prepare_features, audit_csv, train_and_audit

from . import SEED
from .public_data import worst_equalized_odds

TARGET = "two_year_recid"
GROUP = "race"
FEATURES = {
    "age": "numeric", "priors_count": "numeric", "juv_fel_count": "numeric", "juv_misd_count": "numeric",
    "juv_other_count": "numeric", "c_charge_degree": "categorical",
}
HELD_OUT = 0.3
CUTOFF = 0.5
MIN_OUTCOMES = 30  # A race group needs this many training rows of each outcome to be "supported".
RESAMPLES = 200
SCREENED_ROWS = 6172
HEADLINE_GAPS = ("equalized_odds_difference", "demographic_parity_difference")


def load_screened(data_dir, download):
    """Read the pinned COMPAS release and apply ProPublica's filters."""
    path = dataset_path("compas", data_dir, download)
    raw = pd.read_csv(path)
    keep = (raw.days_b_screening_arrest.between(-30, 30) & (raw.is_recid != -1)
            & (raw.c_charge_degree != "O") & raw.score_text.isin(["Low", "Medium", "High"]))
    data = raw.loc[keep, [*FEATURES, GROUP, "sex", TARGET]].reset_index(drop=True)
    if len(data) != SCREENED_ROWS:
        raise ValueError(f"Expected {SCREENED_ROWS} screened COMPAS rows, found {len(data)}.")
    return data


def _audit(rows, decisions, score=None):
    frame = rows[[GROUP, TARGET]].assign(decision=decisions)
    if score is not None:
        frame = frame.assign(score=score)
    config = AuditConfig([GROUP], target_column=TARGET, prediction_column="decision", positive_label=1,
                         negative_label=0, score_column="score" if score is not None else None,
                         score_scale="probability", random_state=SEED)
    return audit_csv(frame, config, n_resamples=RESAMPLES).result


def _gap(result, groups=None):
    """Equalized-odds gap (largest of the TPR and FPR gaps) over the given race groups."""
    selected = [group for group in result.by_group if groups is None or group.group_values[GROUP] in groups]
    gaps = []
    for key in ("tpr", "fpr"):
        values = [group.rates[key].value for group in selected if group.rates[key].value is not None]
        gaps.append(max(values) - min(values))
    return max(gaps)


def _groups(result):
    out = {}
    for group in result.by_group:
        out[group.group_values[GROUP]] = {
            "rows": group.row_count,
            **{key: {"numerator": group.rates[key].numerator, "denominator": group.rates[key].denominator,
                     "value": group.rates[key].value} for key in ("selection_rate", "tpr", "fpr")},
        }
    return out


def _headlines(result):
    """The overall gaps as the app reports them, with the gap over every group and the rates left out."""
    gaps = {item.metric: item for item in result.disparities
            if item.reference_group is None and item.metric in HEADLINE_GAPS}
    return {
        "headline_gaps": {name: gap.value for name, gap in gaps.items()},
        # None when a group's rate is undefined, as for Native American defendants with no reoffenders.
        "all_group_gaps": {name: (gap.all_groups or gap).value for name, gap in gaps.items()},
        "excluded_rates": {name: [{"group": rate.group_values, "rate": rate.rate, "denominator": rate.denominator}
                                  for rate in gap.excluded_rates or ()] for name, gap in gaps.items()},
    }


def _summary(result, supported):
    return {
        "accuracy": result.overall.rates["accuracy"].value,
        # Hand-computed gaps that skip undefined rates, as in the paper's case study.
        "equalized_odds_supported_groups": _gap(result, supported),
        "equalized_odds_all_groups": _gap(result),
        "worst_equalized_odds_all_groups": worst_equalized_odds(result),
        **_headlines(result),
        "groups": _groups(result),
    }


def run(out, *, data_dir, download):
    """Run case study 3 and return the full results, the checked values and the machine-specific values."""
    out.mkdir(parents=True, exist_ok=True)
    data = load_screened(data_dir, download)
    config = AuditConfig([GROUP], target_column=TARGET, feature_columns=list(FEATURES), positive_label=1,
                         negative_label=0, score_scale="probability", random_state=SEED)
    fitted = train_and_audit(data, config, algorithm="Logistic Regression", feature_types=FEATURES,
                             held_out_fraction=HELD_OUT, cutoff=CUTOFF, n_resamples=RESAMPLES)
    test = data.iloc[np.asarray(fitted.rows.index) - 1]
    train = data.drop(index=test.index)
    estimator = fitted.model._estimator

    counts = train.groupby(GROUP)[TARGET].agg(["sum", "count"])
    supported = sorted(group for group, row in counts.iterrows()
                       if row["sum"] >= MIN_OUTCOMES and row["count"] - row["sum"] >= MIN_OUTCOMES)
    optimizer = ThresholdOptimizer(estimator=estimator, constraints="equalized_odds", prefit=True,
                                   predict_method="predict_proba")
    fit_rows = train[train[GROUP].isin(supported)]
    optimizer.fit(_prepare_features(fit_rows, FEATURES), fit_rows[TARGET], sensitive_features=fit_rows[GROUP])

    score = fitted.rows.y_score.to_numpy()
    original = fitted.rows.y_pred.to_numpy().astype(int)
    adjusted = original.copy()
    mask = test[GROUP].isin(supported).to_numpy()
    adjusted[mask] = optimizer.predict(_prepare_features(test[mask], FEATURES),
                                       sensitive_features=test.loc[mask, GROUP], random_state=SEED)

    before = _audit(test, original, score)
    after = _audit(test, adjusted)
    demo = test.assign(model_score=score, original_decision=original, adjusted_decision=adjusted)
    demo.to_csv(out / "compas-decisions.csv", index=False)

    checked = {
        "seed": SEED, "screened_rows": len(data), "training_rows": len(train), "audited_rows": len(test),
        "supported_groups": supported, "min_outcomes_per_group": MIN_OUTCOMES,
        "min_metric_denominator": before.metadata["min_metric_denominator"],
        "decisions_changed": int((original != adjusted).sum()),
        "original": _summary(before, supported), "adjusted": _summary(after, supported),
    }
    return checked, checked, {}
