"""Run and independently verify the Step 21 dataset examples."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import astuple, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from skops.io import dump

from experiments.common import fetch
from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig
from fair_gauge.io.loader import load_csv
from fair_gauge.workflows import audit_csv, import_and_audit, train_and_audit


DATASETS = {
    "compas": (
        "compas-scores-two-years.csv",
        "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d",
        "https://raw.githubusercontent.com/propublica/compas-analysis/"
        "bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv",
    ),
    "bank": (
        "bank-full.csv",
        "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d",
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    ),
}
TABLE_HEADER = ("example", "group", "rows", "tp", "tn", "fp", "fn")
RESAMPLES = 200
SEED = 42
BANK_AGE_EDGES = [18, 30, 50, 100]
BANK_FEATURE_TYPES = {
    "balance": "numeric",
    "previous": "numeric",
    "job": "categorical",
    "education": "categorical",
    "housing": "categorical",
}
PUBLISHED_COMPAS = {
    "overall": (7214, 2035, 2681, 1282, 1216),
    "race=African-American": (3696, 1369, 990, 805, 532),
    "race=Caucasian": (2454, 505, 1139, 349, 461),
}


def check_equal(label, actual, expected):
    if actual != expected:
        raise AssertionError(f"{label} expected {expected!r}, got {actual!r}")


def dataset_path(name, data_dir, download):
    filename, digest, url = DATASETS[name]
    path = data_dir / filename
    if path.is_file():
        check_equal(f"{filename} SHA-256", sha256(path.read_bytes()).hexdigest(), digest)
        return path
    if not download:
        raise FileNotFoundError(f"{path} is missing. Run with --download or supply --data-dir.")
    contents = fetch(url)
    if name == "bank":
        with ZipFile(BytesIO(contents)) as outer, ZipFile(BytesIO(outer.read("bank.zip"))) as bank:
            contents = bank.read(filename)
    check_equal(f"{filename} SHA-256", sha256(contents).hexdigest(), digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path, columns, records, delimiter=","):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def check_summary(summary, counts, label):
    tp, tn, fp, fn = (counts[pair] for pair in ((1, 1), (0, 0), (0, 1), (1, 0)))
    rows = tp + tn + fp + fn
    check_equal(f"{label} row count", summary.row_count, rows)
    check_equal(f"{label} confusion matrix", astuple(summary.confusion_counts), (tp, tn, fp, fn))

    fractions = {
        "selection_rate": (tp + fp, rows),
        "accuracy": (tp + tn, rows),
        "precision": (tp, tp + fp),
        "tpr": (tp, tp + fn),
        "fpr": (fp, fp + tn),
        "fnr": (fn, tp + fn),
    }
    check_equal(f"{label} rate names", set(summary.rates), set(fractions))
    rates = {}
    for metric, (hits, total) in fractions.items():
        rate = summary.rates[metric]
        expected = hits / total if total else None
        check_equal(f"{label} {metric}", (rate.numerator, rate.denominator, rate.value),
                    (hits, total, expected))
        if not total and (not rate.undefined_reason or rate.interval is not None):
            raise AssertionError(f"{label} {metric} needs a reason and no interval for a zero denominator")
        rates[metric] = expected
    return (rows, tp, tn, fp, fn), rates


def spread(rates, key):
    values = [row[key] for row in rates]
    if len(values) < 2 or None in values:
        return None
    return max(values) - min(values)


def check_tables(name, result, columns, records):
    """Count (truth, decision) pairs without the audit's normalization or metric code."""
    overall = Counter()
    by_group = defaultdict(Counter)
    for group, truth, prediction in records:
        overall[truth, prediction] += 1
        by_group[group][truth, prediction] += 1

    actual_groups = {
        tuple(group.group_values[col] for col in columns): group for group in result.by_group
    }
    check_equal(f"{name} groups", set(actual_groups), set(by_group))
    totals, _ = check_summary(result.overall, overall, f"{name} overall")
    table = [(name, "overall", *totals)]
    rates = []
    for key, counts in sorted(by_group.items()):
        group_label = " | ".join(f"{column}={value}" for column, value in zip(columns, key))
        totals, group_rates = check_summary(actual_groups[key], counts, f"{name} {group_label}")
        table.append((name, group_label, *totals))
        rates.append(group_rates)

    tpr_gap, fpr_gap = spread(rates, "tpr"), spread(rates, "fpr")
    gaps = {
        "demographic_parity_difference": spread(rates, "selection_rate"),
        "equal_opportunity_difference": tpr_gap,
        "equalized_odds_difference": (
            None if tpr_gap is None or fpr_gap is None else max(tpr_gap, fpr_gap)
        ),
        "predictive_parity_difference": spread(rates, "precision"),
        "accuracy_difference": spread(rates, "accuracy"),
    }
    # These hand counts cover every group, so compare the gap that includes low-support rates.
    estimates = {item.metric: (item.all_groups or item).value
                 for item in result.disparities if item.reference_group is None}
    check_equal(f"{name} group gaps", estimates, gaps)
    return table


def compas_records(path, columns):
    # The release repeats decile_score and priors_count. Verify the copies of the
    # score used here before making a CSV with unique, relevant column names.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        positions = {name: header.index(name) for name in columns}
        scores = [i for i, label in enumerate(header) if label == "decile_score"]
        records = []
        for source_id, fields in enumerate(reader, start=1):
            check_equal(f"COMPAS row {source_id} field count", len(fields), len(header))
            check_equal(f"COMPAS row {source_id} distinct decile scores",
                        len({fields[i] for i in scores}), 1)
            records.append({name: fields[i] for name, i in positions.items()})
    return records


def example_compas(path, temp):
    audit_columns = ("race", "two_year_recid", "decile_score")
    full = compas_records(path, (*audit_columns, "days_b_screening_arrest", "is_recid",
                                "c_charge_degree", "score_text"))
    screened = [
        row for row in full
        if row["days_b_screening_arrest"] and -30 <= float(row["days_b_screening_arrest"]) <= 30
        and row["is_recid"] not in ("", "-1") and row["c_charge_degree"] not in ("", "O")
        and row["score_text"] in ("Low", "Medium", "High")
    ]
    check_equal("COMPAS released and screened row counts", (len(full), len(screened)), (7214, 6172))

    config = AuditConfig(["race"], target_column="two_year_recid", score_column="decile_score",
                         score_cutoff=5, score_operator=">=", random_state=SEED)
    tables = []
    for name, records in (("compas_screened", screened), ("compas_published", full)):
        projected = temp / f"{name}.csv"
        write_csv(projected, audit_columns, records)
        run = audit_csv(load_csv(projected), config, n_resamples=RESAMPLES)
        # Use ProPublica's published bands to calculate reference decisions.
        decisions = [int(row["score_text"] in ("Medium", "High")) for row in records]
        check_equal(f"{name} score and band decisions", run.rows["y_pred"].tolist(), decisions)
        reference = (
            ((row["race"],), int(row["two_year_recid"]), decision)
            for row, decision in zip(records, decisions, strict=True)
        )
        table = check_tables(name, run.result, ("race",), reference)
        if name == "compas_published":
            published = {row[1]: row[2:] for row in table if row[1] in PUBLISHED_COMPAS}
            check_equal("ProPublica's published confusion tables", published, PUBLISHED_COMPAS)
        tables.extend(table)
    return tables


def bank_age_band(row):
    age = int(row["age"])
    if age <= 30:
        return "[18, 30]"
    if age <= 50:
        return "(30, 50]"
    return "(50, 100]"


def bank_reference(records, decisions):
    return (
        ((bank_age_band(row),), int(row["y"] == "yes"), decision)
        for row, decision in zip(records, decisions, strict=True)
    )


def example_bank(path, temp):
    records = read_csv(path, delimiter=";")
    check_equal("Bank release row count", len(records), 45211)
    data = load_csv(path, delimiter=";")
    config = AuditConfig(["age"], target_column="y", positive_label="yes", negative_label="no",
                         sensitive_bins={"age": BANK_AGE_EDGES}, random_state=SEED)
    train_ids, test_ids = train_test_split(
        range(1, len(records) + 1), test_size=0.2, random_state=SEED,
        stratify=[row["y"] for row in records],
    )
    holdout = [records[i - 1] for i in sorted(test_ids)]

    cutoff = 0.2
    trained = train_and_audit(
        data, replace(config, feature_columns=list(BANK_FEATURE_TYPES)),
        algorithm="Logistic Regression", feature_types=BANK_FEATURE_TYPES,
        held_out_fraction=0.2, cutoff=cutoff, n_resamples=RESAMPLES,
    )
    check_equal("Bank holdout source rows", trained.rows.index.tolist(), sorted(test_ids))
    split = trained.result.metadata["training_split"]
    check_equal("Bank split sizes and stratification",
                (split["training_rows"], split["held_out_rows"], split["stratified"]),
                (len(train_ids), len(test_ids), True))
    decisions = [int(score >= cutoff) for score in trained.rows["y_score"]]
    check_equal("Bank trained decisions from saved scores", trained.rows["y_pred"].tolist(), decisions)
    trained_table = check_tables("bank_trained", trained.result, ("age",), bank_reference(holdout, decisions))

    # Supply illustrative labels through an actual semicolon-delimited CSV.
    decisions = [int(int(row["balance"]) >= 1000) for row in holdout]
    supplied_path = temp / "bank-supplied.csv"
    supplied_rows = (
        {**row, "demo_prediction": "yes" if decision else "no"}
        for row, decision in zip(holdout, decisions, strict=True)
    )
    write_csv(supplied_path, ("age", "y", "demo_prediction"), supplied_rows, delimiter=";")
    supplied = audit_csv(load_csv(supplied_path, delimiter=";"),
                         replace(config, prediction_column="demo_prediction"), n_resamples=RESAMPLES)
    check_equal("Bank supplied decisions", supplied.rows["y_pred"].tolist(), decisions)
    supplied_table = check_tables("bank_supplied", supplied.result, ("age",), bank_reference(holdout, decisions))
    return supplied_table + trained_table


def example_synthetic(temp):
    groups = ["region", "shift", "channel"]
    fixtures = [
        ("North", "day", "web", 1, 1),
        ("North", "day", "web", 1, 0),
        ("North", "day", "web", 0, 1),
        ("North", "day", "web", 0, 0),
        ("South", "day", "web", 1, 0),
        ("South", "day", "web", 0, 0),
        ("South", "night", "phone", 0, 1),
    ]
    data = pd.DataFrame(fixtures, columns=[*groups, "outcome", "decision"])
    config = AuditConfig(groups, target_column="outcome", prediction_column="decision",
                         min_group_size=2, min_metric_denominator=2, random_state=SEED)
    reference = {"region": "South", "shift": "day", "channel": "web"}
    result = audit(data, config, reference_group=reference, n_resamples=RESAMPLES)
    table = check_tables("synthetic_intersections", result, groups,
                         ((tuple(group), truth, decision) for *group, truth, decision in fixtures))
    check_equal("Synthetic TP/TN/FP/FN hand counts", table[0][2:], (7, 1, 2, 2, 2))
    ratios = [item for item in result.disparities if item.metric == "disparate_impact_ratio"]
    check_equal("Synthetic zero-reference ratios", [(item.value, item.undefined_reason) for item in ratios],
                [(None, "The reference group has a zero selection rate.")] * 2)
    signed = [item.value for item in result.disparities if item.metric == "selection_rate_difference"]
    check_equal("Synthetic signed selection differences", sorted(signed), [0.5, 1.0])
    if not any("SMALL_GROUP" in warning and "'phone'" in warning for warning in result.warnings):
        raise AssertionError("Synthetic one-row intersection did not raise a small-group warning")

    scores = AuditConfig(["region"], score_column="chance", score_cutoff=0.5, score_operator=">=",
                         score_scale="probability", random_state=SEED)
    for value, message in (("invalid", "Expected finite numbers"), ("1.25", "must be between 0 and 1")):
        try:
            audit_csv(pd.DataFrame({"region": ["North"], "chance": [value]}), scores, n_resamples=RESAMPLES)
        except ValueError as error:
            if message not in str(error):
                raise AssertionError(f"Unexpected validation response for {value!r}") from error
        else:
            raise AssertionError(f"Accepted invalid probability {value!r}")

    training = pd.DataFrame({"signal": [-3., -2., -1., 1., 2., 3.]})
    estimator = LogisticRegression(random_state=SEED).fit(training, [0, 0, 0, 1, 1, 1])
    artifact = temp / "synthetic.skops"
    dump(estimator, artifact)
    evaluation = pd.DataFrame({
        "signal": [-2.5, 0.5, -0.5, 2.5], "branch": ["A", "A", "B", "B"], "outcome": [0, 1, 1, 0],
    })
    fitted = import_and_audit(
        evaluation, AuditConfig(["branch"], target_column="outcome", random_state=SEED),
        path=artifact, expected_digest=sha256(artifact.read_bytes()).hexdigest(),
        feature_types={"signal": "numeric"}, n_resamples=RESAMPLES,
    )
    features = evaluation[["signal"]]
    predicted = estimator.predict(features).tolist()
    check_equal("Synthetic imported-model decisions", fitted.rows["y_pred"].tolist(), predicted)
    positive_class = estimator.classes_.tolist().index(1)
    np.testing.assert_allclose(fitted.rows["y_score"], estimator.predict_proba(features)[:, positive_class],
                               rtol=0, atol=1e-12)
    model_records = (
        ((branch,), truth, decision)
        for branch, truth, decision in zip(evaluation["branch"], evaluation["outcome"], predicted, strict=True)
    )
    return table + check_tables("synthetic_import", fitted.result, ("branch",), model_records)


def check_expected(rows):
    path = Path(__file__).with_name("dataset_independence_expected.csv")
    examples = {row[0] for row in rows}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        check_equal("Expected table header", tuple(next(reader)), TABLE_HEADER)
        expected = {(row[0], row[1]): tuple(map(int, row[2:])) for row in reader if row[0] in examples}
    actual = {(row[0], row[1]): row[2:] for row in rows}
    check_equal("Recorded table row names", set(actual), set(expected))
    for key, counts in actual.items():
        check_equal(f"Recorded {key[0]} {key[1]}", counts, expected[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=("all", "compas", "bank", "synthetic"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true", help="Download any missing public CSVs.")
    parser.add_argument("--check-expected", action="store_true", help="Match the recorded aggregate counts.")
    args = parser.parse_args()

    rows = []
    with TemporaryDirectory(prefix="fairness-audit-") as workdir:
        temp = Path(workdir)
        if args.example in ("all", "compas"):
            rows.extend(example_compas(dataset_path("compas", args.data_dir, args.download), temp))
        if args.example in ("all", "bank"):
            rows.extend(example_bank(dataset_path("bank", args.data_dir, args.download), temp))
        if args.example in ("all", "synthetic"):
            rows.extend(example_synthetic(temp))
    if args.check_expected:
        check_expected(rows)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(TABLE_HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
