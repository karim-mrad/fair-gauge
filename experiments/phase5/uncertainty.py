"""Conditional paired resampling of predictions on the same outer cases."""

import numpy as np

from experiments.phase4.study import TARGET
from .design import RESAMPLES, SEED
from .evaluation import support


def _paired_draws(y, race, sex, before, after, repeats, seed):
    """Resample the joint predictions within observed race/sex/outcome cells."""
    rng = np.random.default_rng(seed)
    cells = sorted(set(zip(race, sex, y, strict=True)))
    result = np.empty((repeats + 1, len(cells), 2), dtype=int)
    counts_by_cell = []
    for index, (a, b, label) in enumerate(cells):
        mask = (a == race) & (b == sex) & (label == y)
        counts = np.bincount(2 * before[mask] + after[mask], minlength=4)
        size = int(mask.sum())
        draws = np.vstack((counts, rng.multinomial(size, counts / size, size=repeats)))
        result[:, index, 0] = draws[:, 2] + draws[:, 3]
        result[:, index, 1] = draws[:, 1] + draws[:, 3]
        counts_by_cell.append(size)
    return cells, result, np.asarray(counts_by_cell)


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0)


def _group_rates(cells, selected, count, grouping):
    tpr, fpr, selection, precision, accuracy = {}, {}, {}, {}, {}
    key_columns = {"race": (0,), "sex": (1,), "race_by_sex": (0, 1)}[grouping]
    labels = np.asarray([cell[2] for cell in cells])
    keys = [tuple(cell[i] for i in key_columns) for cell in cells]
    for key in sorted(set(keys)):
        mask = np.asarray([entry == key for entry in keys])
        positive, negative = mask & (labels == 1), mask & (labels == 0)
        tp, fp = selected[:, positive, :].sum(1), selected[:, negative, :].sum(1)
        n_y1, n_y0 = count[positive].sum(), count[negative].sum()
        tpr[key], fpr[key] = _ratio(tp, n_y1), _ratio(fp, n_y0)
        selection[key] = (tp + fp) / (n_y1 + n_y0)
        precision[key] = _ratio(tp, tp + fp)
        accuracy[key] = (n_y0 - fp + tp) / (n_y1 + n_y0)
    return {"tpr": tpr, "fpr": fpr, "selection_rate": selection, "precision": precision, "accuracy": accuracy}


def _spread(rate, allowed=None):
    entries = [array for key, array in rate.items() if allowed is None or key in allowed]
    return np.ptp(entries, axis=0) if len(entries) >= 2 else None


def _range_odds(tpr, fpr):
    return np.maximum(tpr, fpr) if tpr is not None and fpr is not None else None


def _change(values, alpha):
    if values is None or not np.isfinite(values[0]).all():
        return {"before": None, "after": None, "difference": None, "interval": None,
                "interval_reason": "The observed denominator or group gap is undefined."}
    baseline, candidate = values[0]
    delta = values[1:, 1] - values[1:, 0]
    valid = delta[np.isfinite(delta)]
    interval = np.quantile(valid, [alpha / 2, 1 - alpha / 2]).tolist() if len(valid) >= .95 * len(delta) else None
    return {
        "before": float(baseline), "after": float(candidate), "difference": float(candidate - baseline),
        "interval": interval, "valid_resamples": len(valid),
        "interval_reason": None if interval is not None else "More than 5% of resampled estimates were undefined.",
    }


def paired(data, before, after, *, repeats=RESAMPLES, primary_alpha=.05):
    before, after = np.asarray(before, int), np.asarray(after, int)
    baseline = data[TARGET].to_numpy()
    race, sex = data.race.to_numpy(), data.sex.to_numpy()
    cells, positive, counts = _paired_draws(baseline, race, sex, before, after, repeats, SEED + 710)
    y1 = np.asarray([cell[2] == 1 for cell in cells])
    correct = (positive[:, y1, :].sum(1) + counts[~y1].sum() - positive[:, ~y1, :].sum(1)) / len(data)
    measures = {}
    for grouping in ("race", "sex", "race_by_sex"):
        rates = _group_rates(cells, positive, counts, grouping)
        tpr, fpr = _spread(rates["tpr"]), _spread(rates["fpr"])
        measures[grouping] = {
            "demographic_parity_difference": _change(_spread(rates["selection_rate"]), .05),
            "equal_opportunity_difference": _change(tpr, .05),
            "equalized_odds_difference": _change(_range_odds(tpr, fpr), .05),
            "predictive_parity_difference": _change(_spread(rates["precision"]), .05),
            "accuracy_difference": _change(_spread(rates["accuracy"]), .05),
        }
        if grouping == "race":
            allowed = {(name,) for name in support(baseline, race)}
            eod = _range_odds(_spread(rates["tpr"], allowed), _spread(rates["fpr"], allowed))
            subgroup = [
                {"race": key[0], "eligible": key in allowed, "fpr": _change(rates["fpr"][key], .05),
                 "fnr": _change(1 - rates["tpr"][key], .05)}
                for key in rates["tpr"]
            ]
    return {
        "accuracy": _change(correct, .05), "accuracy_adjusted": _change(correct, primary_alpha),
        "supported_race_eod": _change(eod, .05), "supported_race_eod_adjusted": _change(eod, primary_alpha),
        "all_group_gap_differences": measures, "race_error_rate_differences": subgroup,
        "candidate_only_correct": int(((before != baseline) & (after == baseline)).sum()),
        "baseline_only_correct": int(((before == baseline) & (after != baseline)).sum()),
    }
