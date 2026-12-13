"""Train fixed benchmark classifiers on two checksum-pinned public datasets."""

from dataclasses import asdict
from hashlib import sha256
from io import StringIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io.arff import loadarff
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from fair_gauge.config import AuditConfig
from fair_gauge.fitted_explainability import DEFAULT_BACKGROUND_SIZE, sample_background
from fair_gauge.workflows import CLASSIFIERS, train_and_audit

from experiments.common import fetch
from experiments.dataset_independence import BANK_AGE_EDGES, BANK_FEATURE_TYPES, DATASETS, dataset_path
from experiments.fidelity_validation import checked_explanations, positive_index, sampled_ids
from experiments.metric_validation import RESAMPLES, SEED, check_metrics, require

RICE_ZIP = "rice-cammeo-and-osmancik.zip"
RICE_SHA256 = "fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9"
RICE_URL = "https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip"
RICE_AREA_EDGES = [0, 12000, 15000, 100000]
TEST_FRACTION = 0.20
CUTOFF = 0.50


def load_rice(data_dir, download):
    path = data_dir / RICE_ZIP
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"{path} is missing. Run with --download or supply --data-dir.")
        contents = fetch(RICE_URL)
        require(sha256(contents).hexdigest() == RICE_SHA256, "UCI Rice download did not match its checksum")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    require(sha256(path.read_bytes()).hexdigest() == RICE_SHA256, "UCI Rice archive did not match its checksum")
    with ZipFile(path) as archive:
        text = archive.read("Rice_Cammeo_Osmancik.arff").decode("ascii")
    records, _ = loadarff(StringIO(text))
    data = pd.DataFrame(records)
    data["Class"] = data["Class"].str.decode("ascii")
    return data


def audit_summary(result, observed, predicted, probabilities):
    def summary(group):
        return {
            "rows": group.row_count,
            "confusion": asdict(group.confusion_counts),
            "rates": {name: asdict(value) for name, value in group.rates.items()},
        }

    return {
        "correct": int(np.count_nonzero(observed == predicted)),
        "accuracy": result.overall.rates["accuracy"].value,
        "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
        "roc_auc": float(roc_auc_score(observed, probabilities)),
        "overall": summary(result.overall),
        "groups": [{"group": group.group_values, **summary(group)} for group in result.by_group],
        "gaps": {item.metric: asdict(item) for item in result.disparities if item.reference_group is None},
        "warnings": result.warnings,
    }


def benchmark_dataset(name, data, *, target, positive, negative, group, edges, feature_types, checksum):
    config = AuditConfig(
        [group], target_column=target, positive_label=positive, negative_label=negative,
        feature_columns=list(feature_types), sensitive_bins={group: edges}, random_state=SEED,
    )
    positions = np.arange(1, len(data) + 1)
    original = data.set_axis(positions)
    train, test = train_test_split(positions, test_size=TEST_FRACTION, random_state=SEED, stratify=data[target])
    train.sort()
    test.sort()
    require(not np.intersect1d(train, test).size and len(train) + len(test) == len(original),
            f"{name} split was not a disjoint partition")
    majority = original.loc[train, target].value_counts().idxmax()
    raw_heldout = original.loc[test]
    observed = raw_heldout[target].eq(positive).to_numpy(dtype=int)
    group_labels = [f"{'[' if i == 0 else '('}{a}, {b}]" for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    raw_group = raw_heldout[group].to_numpy()
    require((raw_group >= edges[0]).all() and (raw_group <= edges[-1]).all(), f"{name} grouping range")
    members = np.searchsorted(edges[1:], raw_group, side="left")
    groups = pd.DataFrame({group: [group_labels[i] for i in members]})
    conversions = {key: float if kind == "numeric" else object for key, kind in feature_types.items()}
    cases = raw_heldout[list(feature_types)].astype(conversions)
    training_features = original.loc[train, list(feature_types)].astype(conversions)
    reference = sample_background(training_features, size=DEFAULT_BACKGROUND_SIZE, seed=SEED)

    runs = {}
    for algorithm in CLASSIFIERS:
        label = f"{name} {algorithm}"
        run = train_and_audit(
            data, config, algorithm=algorithm, feature_types=feature_types, held_out_fraction=TEST_FRACTION,
            cutoff=CUTOFF, n_resamples=RESAMPLES,
        )
        np.testing.assert_array_equal(run.rows.index.to_numpy(), test, err_msg=f"{label} held-out rows")
        np.testing.assert_array_equal(run.rows["y_true"].to_numpy(), observed, err_msg=f"{label} observed labels")
        np.testing.assert_array_equal(run.rows[group].to_numpy(), groups[group].to_numpy(), err_msg=f"{label} bins")
        pd.testing.assert_frame_equal(run.model._features, cases, check_index_type=False, check_names=False)
        pd.testing.assert_frame_equal(run.model._reference, reference, check_index_type=False, check_names=False)
        background = run.result.metadata["explanation_background"]
        require(background["source"] == "training_background" and background["seed"] == SEED
                and background["pool_rows"] == len(train) and background["source_row_ids"] == reference.index.tolist(),
                f"{label} background provenance differs from the training sample")
        estimator = run.model._estimator
        scores = estimator.predict_proba(cases)[:, positive_index(estimator, positive)]
        predicted = (scores >= CUTOFF).astype(int)
        np.testing.assert_allclose(run.rows["y_score"], scores, rtol=0, atol=1e-12, err_msg=f"{label} scores")
        np.testing.assert_array_equal(run.rows["y_pred"], predicted, err_msg=f"{label} predictions")
        require(run.result.metadata["training_split"]["stratified"], f"{label} fell back to an unstratified split")
        comparison = check_metrics(label, run.result, predicted, groups, observed)
        fidelity = checked_explanations(
            run.model, sampled_ids(run.rows.index), run.explain, positive_label=positive, compare_exact=True, label=label,
        )
        runs[algorithm] = {
            **audit_summary(run.result, observed, predicted, scores),
            "reference_metric_comparison": comparison,
            "explainability": fidelity,
        }

    return {
        "data_sha256": checksum,
        "input_rows": len(data),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "training_rows": len(train),
        "held_out_rows": len(test),
        "held_out_positions_sha256": sha256(",".join(map(str, test)).encode("ascii")).hexdigest(),
        "positive_label": positive,
        "observed_positive_rate": float(observed.mean()),
        "majority_class_from_training": majority,
        "majority_classifier_accuracy": float(raw_heldout[target].eq(majority).mean()),
        "features": list(feature_types),
        "group_column": group,
        "group_edges": edges,
        "classification_cutoff": CUTOFF,
        "models": runs,
    }


def public_benchmarks(data_dir, *, download):
    bank = pd.read_csv(dataset_path("bank", data_dir, download), sep=";")
    rice = load_rice(data_dir, download)
    require(len(bank) == 45211 and len(rice) == 3810, "Public benchmark row counts differ from the pinned releases")
    return {
        "UCI Bank Marketing": benchmark_dataset(
            "UCI Bank Marketing", bank, target="y", positive="yes", negative="no", group="age",
            edges=BANK_AGE_EDGES, feature_types=BANK_FEATURE_TYPES, checksum=DATASETS["bank"][1],
        ),
        "UCI Rice": benchmark_dataset(
            "UCI Rice", rice, target="Class", positive="Cammeo", negative="Osmancik", group="Area",
            edges=RICE_AREA_EDGES, feature_types={column: "numeric" for column in rice if column != "Class"},
            checksum=RICE_SHA256,
        ),
    }
