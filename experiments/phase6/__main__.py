"""Execute matched audits and explanation checks on two licensed UCI datasets."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
import numpy as np
from pypdf import PdfReader
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from skops.io import dump
from threadpoolctl import threadpool_limits

from examples.dataset_independence import check_tables
from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import fingerprint, save_json
from experiments.remaining import receipt, verify_prior
from fair_gauge.config import AuditConfig
from fair_gauge.core.attribution import AttributionLimits
from fair_gauge.io.model_loader import inspect_model
from fair_gauge.reporting.exporter import export_charts, export_json, export_pdf
from fair_gauge.workflows import _prepare_features, audit_csv, import_and_audit, train_and_audit

from .datasets import ARCHIVES, TARGET, load_dataset

SEED = 6091
RESAMPLES = 128
CUTS = (.35, .65)
ALGORITHMS = ("Logistic Regression", "Decision Tree", "Random Forest")
KNOWN_TYPES = {"numpy.dtype", "sklearn.tree._tree.Tree"}
LIMITS = AttributionLimits(max_permutations=32, max_score_evaluations=2048)


def _config(study):
    return AuditConfig(
        list(study.groups), target_column=TARGET, feature_columns=list(study.feature_types),
        positive_label=1, negative_label=0, score_scale="probability", random_state=SEED,
        min_group_size=30, min_metric_denominator=20, gap_interval_method="bonferroni_clopper_pearson",
    )


def _oracle(run, groups):
    rows = run.rows
    records = [(group, int(y), int(d)) for group, y, d in
               zip(rows[list(groups)].itertuples(index=False, name=None), rows.y_true, rows.y_pred, strict=True)]
    checked = check_tables("Phase 6", run.result, groups, records)
    reference = {
        "demographic_parity_difference": demographic_parity_difference(
            rows.y_true, rows.y_pred, sensitive_features=rows[list(groups)]),
        "equalized_odds_difference": equalized_odds_difference(
            rows.y_true, rows.y_pred, sensitive_features=rows[list(groups)], agg="worst_case"),
    }
    actual = {item.metric: item.value for item in run.result.disparities}
    for name, value in reference.items():
        if actual[name] is not None:
            np.testing.assert_allclose(actual[name], value, atol=1e-12, rtol=0)
        else:
            reference[name] = None
    return {"group_count_tables_checked": len(checked), "fairlearn": reference}


def _explain(run, sample=4):
    start = perf_counter()
    global_result = run.explain_model(max_cases=sample)
    elapsed = perf_counter() - start
    positions = np.linspace(0, len(run.rows) - 1, sample, dtype=int)
    local = []
    for position in positions:
        row = run.rows.index[position]
        case = run.explain(row)
        if case.level != "verified_feature_effects":
            raise ValueError(f"Fitted model evidence was unavailable at an audited row: {case.level}.")
        a = case.technical_view["attribution"]
        error = abs(a["reconstructed_probability"] - float(run.rows.loc[row, "y_score"]))
        if error > 1e-12:
            raise ValueError("A fitted explanation failed probability reconstruction.")
        local.append({"absolute_error": error, "status": a["convergence"]["status"]})
    return {
        "global_seconds": elapsed, "selected": global_result.selected_rows, "verified": global_result.explained_rows,
        "approximate": global_result.approximate_rows, "unconverged": global_result.unconverged_rows,
        "ranking": [feature.feature for feature in global_result.ranked_features],
        "maximum_local_reconstruction_error": max(row["absolute_error"] for row in local), "local_checked": len(local),
    }


def _summary(run):
    return {"rows": len(run.rows), "accuracy": run.result.overall.rates["accuracy"].value,
            "group_counts": [{"group": group.group_values, "rows": group.row_count} for group in run.result.by_group],
            "gaps": {item.metric: item.value for item in run.result.disparities},
            "warning_count": len(run.result.warnings),
            "predictions_sha256": fingerprint({"score": run.rows.y_score.tolist(), "decision": run.rows.y_pred.tolist()})}


def _save_and_inspect(path, estimator):
    if not path.exists():
        dump(estimator, path)
    fingerprint_value, types = inspect_model(path)
    if set(types) - KNOWN_TYPES:
        raise ValueError(f"Unexpected locally generated types need review: {sorted(set(types) - KNOWN_TYPES)}")
    return fingerprint_value, types


def _score_only(frame, config, score, decisions):
    supplied = frame.assign(supplied_probability=score, supplied_decision=decisions)
    scoring = replace(config, feature_columns=[], prediction_column="supplied_decision", score_column="supplied_probability")
    return audit_csv(supplied, scoring, n_resamples=RESAMPLES)


def _exports(out, run):
    result = run.compare_cutoffs(CUTS, operator=">=")
    paths = {"json": out / "example-audit.json", "pdf": out / "example-audit.pdf", "charts": out / "example-charts.zip"}
    for key, export in (("json", export_json), ("pdf", export_pdf), ("charts", export_charts)):
        export(result, paths[key])
    exported = read_json(paths["json"])
    if exported != json.loads(result.to_json()):
        raise ValueError("JSON export differs from the audited result.")
    for cutoff, threshold in zip(CUTS, exported["threshold_results"], strict=True):
        expected_selected = int((run.rows.y_score >= cutoff).sum())
        if threshold["overall"]["rates"]["selection_rate"]["numerator"] != expected_selected:
            raise ValueError("An exported threshold count did not match the evaluated score vector.")
    pdf = PdfReader(paths["pdf"])
    with ZipFile(paths["charts"]) as charts:
        if not charts.namelist() or any(charts.read(name)[:8] != b"\x89PNG\r\n\x1a\n" for name in charts.namelist()):
            raise ValueError("The chart export did not contain valid PNG signatures.")
        return {"pages": len(pdf.pages), "png_count": len(charts.namelist()), "cutoffs": list(CUTS),
                "sha256": {key: digest(value) for key, value in paths.items()}}


def run_study(out, study):
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config(study)
    frame = study.train.reset_index(drop=True)
    result, gradient = {}, None
    for algorithm in ALGORITHMS:
        start = perf_counter()
        fitted = train_and_audit(frame, cfg, algorithm=algorithm, feature_types=study.feature_types,
                                 cutoff=.5, n_resamples=RESAMPLES, explanation_limits=LIMITS)
        fit_seconds = perf_counter() - start
        heldout = frame.iloc[np.asarray(fitted.rows.index) - 1]
        test = study.official_test if study.official_test is not None else heldout
        estimator = fitted.model._estimator
        artifact = out / (algorithm.lower().replace(" ", "-") + ".skops")
        expected, types = _save_and_inspect(artifact, estimator)
        start = perf_counter()
        imported = import_and_audit(test, cfg, path=artifact, trusted_types=types, expected_digest=expected,
                                    feature_types=study.feature_types, cutoff=.5, n_resamples=RESAMPLES,
                                    explanation_limits=LIMITS)
        import_seconds = perf_counter() - start
        prediction_start = perf_counter()
        data_only = _score_only(test, cfg, imported.rows.y_score.to_numpy(), imported.rows.y_pred.to_numpy())
        prediction_seconds = perf_counter() - prediction_start
        matched = ("rows", "accuracy", "group_counts", "gaps", "predictions_sha256")
        imported_summary, supplied_summary = _summary(imported), _summary(data_only)
        if any(imported_summary[key] != supplied_summary[key] for key in matched):
            raise ValueError("Matched imported and prediction-only audit results differ.")
        case = data_only.explain(data_only.rows.index[0])
        if case.level == "verified_feature_effects" or data_only.explain_model().ranked_features:
            raise ValueError("A CSV without a model declared fitted feature effects.")
        np.testing.assert_array_equal(imported.rows.y_pred, data_only.rows.y_pred)
        np.testing.assert_allclose(imported.rows.y_score, data_only.rows.y_score, atol=1e-15, rtol=0)
        result[algorithm] = {
            "training_audit": _summary(fitted), "imported_and_supplied_audit": _summary(imported),
            "imported_artifact_sha256": expected, "reviewed_types": list(types),
            "training_explanations": _explain(fitted), "imported_explanations": _explain(imported),
            "oracle_comparison": _oracle(imported, study.groups),
            "wall_seconds": {"train_and_audit": fit_seconds, "import_and_audit": import_seconds,
                             "audit_existing_predictions": prediction_seconds},
            "prediction_only_case_level": case.level,
        }
        print(f"{study.name} · {algorithm} · matched {len(test):,} audit rows", flush=True)
        if algorithm == "Logistic Regression":
            result[algorithm]["example_exports"] = _exports(out, imported)
            inner_train = frame.drop(index=heldout.index)
            pipeline = Pipeline([*[(name, clone(step)) for name, step in estimator.steps[:-1]],
                                 ("gradient", GradientBoostingClassifier(random_state=SEED, n_estimators=30))])
            pipeline.fit(_prepare_features(inner_train, study.feature_types), inner_train[TARGET])
            p = pipeline.predict_proba(_prepare_features(test, study.feature_types))[:, 1]
            pack = out / "gradient-boosting.skops"
            expected, types = _save_and_inspect(pack, pipeline)
            rejections = {}
            for method in ("training", "import"):
                try:
                    if method == "training":
                        train_and_audit(frame, cfg, algorithm="Gradient Boosting", feature_types=study.feature_types)
                    else:
                        import_and_audit(test, cfg, path=pack, trusted_types=types, expected_digest=expected,
                                         feature_types=study.feature_types, cutoff=.5, n_resamples=RESAMPLES)
                except ValueError as error:
                    rejections[method] = str(error)
                else:
                    raise ValueError("The unsupported family unexpectedly entered a fitted workflow.")
            gradient_run = _score_only(test, cfg, p, (p >= .5).astype(int))
            gradient = {"prediction_only": _summary(gradient_run), "fitted_mode_messages": rejections,
                        "oracle_comparison": _oracle(gradient_run, study.groups)}
    return {"dataset": study.profile(), "supported_models": result, "gradient_boosting": gradient}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/phase6"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-archive", action="store_true", help="Also check the private Phase 4–5 local archives.")
    args = parser.parse_args(argv)
    out = args.output
    if not out.resolve().is_relative_to(Path("reports").resolve()):
        raise ValueError("Place research output in a workbench reports directory.")
    before = verify_prior() if args.verify_archive else None
    with threadpool_limits(limits=1):
        studies = {}
        for key in ARCHIVES:
            path = out / key / "study.json"
            if path.exists():
                studies[key] = read_json(path)
                continue
            study = load_dataset(key, args.data_dir, args.download)
            studies[key] = run_study(path.parent, study)
            save_json(path, studies[key])
    if before is not None and before != verify_prior():
        raise ValueError("Earlier evidence changed while running Phase 6.")
    save_json(out / "results.json", {"seed": SEED, "n_resamples": RESAMPLES, "studies": studies})
    receipt(out, sources=[Path("experiments/remaining.py"), *Path(__file__).parent.glob("*.py")],
            prior=before, command=["python", "-m", "experiments.phase6", "--data-dir", str(args.data_dir),
                                   "--output", str(out), *(["--download"] if args.download else []),
                                   *(["--verify-archive"] if args.verify_archive else [])])


if __name__ == "__main__":
    main()
