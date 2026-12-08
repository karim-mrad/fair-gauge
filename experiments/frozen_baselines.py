"""Replay both frozen COMPAS classifiers and evaluate the audit on their shared archive."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from fair_gauge.config import AuditConfig
from fair_gauge.explainability import Model1Explainer
from fair_gauge.io.loader import load_csv
from fair_gauge.workflows import audit_csv, import_and_audit

from experiments.benchmarks import audit_summary
from experiments.fidelity_validation import checked_explanations, positive_index, sampled_ids
from experiments.freeze_compas_baselines import SNAPSHOT, digest, read_json, verify
from experiments.metric_validation import RESAMPLES, SEED, check_metrics, close, require

BASELINE_MANIFEST = Path(__file__).with_name("compas_baselines.json")
COMPAS_RAW_SHA256 = "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d"
REVIEWED_TIMING_TYPES = (
    "numpy.dtype",
    "scipy._lib.array_api_compat.numpy._aliases.asarray",
    "scipy.interpolate._bsplines.BSpline",
)


def original_replay(research_root, snapshot, metadata, training_rows):
    from fairaudit_explainability.audit import load_audit_bundle
    from fairaudit_explainability.data import CHARGE_FEATURE, NUMERIC_FEATURES, load_compas
    from fairaudit_explainability.fairness import load_csv as load_compas_predictions
    from fairaudit_explainability.model2.pilot_files import frozen_model
    from fairaudit_explainability.workbench import ExperimentalAudit

    folder = snapshot / "original"
    raw = research_root / "data" / "raw" / "compas-scores-two-years.csv"
    require(digest(raw) == COMPAS_RAW_SHA256, "Original COMPAS source CSV differs from the archived source")
    dataset = load_compas(raw)
    predictor = frozen_model(folder / "predictor.joblib")
    require(predictor.provenance.dataset_sha256 == dataset.source.sha256 and predictor.threshold == metadata["cutoff"],
            "Original COMPAS predictor does not match this cohort or cutoff")
    csv_path = folder / "heldout_predictions.csv"
    archived = pd.read_csv(csv_path, float_precision="round_trip").set_index("case_id")
    split = pd.read_csv(folder / "split_manifest.csv").set_index("case_id")
    require(split.index.is_unique and set(split.index) == set(dataset.features.index)
            and set(split.index[split["partition"].eq("test")]) == set(archived.index)
            and int(split["partition"].eq("train").sum()) == training_rows
            and set(split["partition"]) == {"train", "test"}, "Original COMPAS partition membership changed")
    cases = dataset.features.loc[archived.index]
    observed = dataset.target.loc[archived.index].to_numpy(dtype=int)
    np.testing.assert_array_equal(observed, archived["two_year_recid"], err_msg="Original COMPAS archived labels")
    np.testing.assert_array_equal(dataset.audit_attributes.loc[archived.index], archived[["race", "sex"]],
                                  err_msg="Original COMPAS archived audit attributes")
    scores = predictor.pipeline.predict_proba(cases)[:, positive_index(predictor.pipeline, 1)]
    predicted = (scores >= metadata["cutoff"]).astype(int)
    np.testing.assert_allclose(scores, archived["probability"], rtol=0, atol=1e-12, err_msg="Original COMPAS scores")
    np.testing.assert_array_equal(predicted, archived["predicted_class"], err_msg="Original COMPAS predictions")
    require(archived["threshold"].eq(metadata["cutoff"]).all(), "Original COMPAS archived cutoff changed")

    run = audit_csv(
        archived.reset_index(), AuditConfig(
            ["race"], target_column="two_year_recid", positive_label=1, negative_label=0,
            score_column="probability", score_scale="probability", score_cutoff=metadata["cutoff"],
            score_operator=">=", random_state=SEED,
        ), n_resamples=RESAMPLES,
    )
    np.testing.assert_array_equal(run.rows["y_pred"], predicted, err_msg="Original COMPAS audit predictions")
    np.testing.assert_array_equal(run.rows["y_true"], observed, err_msg="Original COMPAS audit labels")
    reference_checks = check_metrics("COMPAS original", run.result, predicted, archived[["race"]], observed)
    result = audit_summary(run.result, observed, predicted, scores)

    bundle = load_audit_bundle(folder)
    experiment = ExperimentalAudit(load_compas_predictions(csv_path), bundle, dataset, predictor)
    model = Model1Explainer(experiment)
    run.result.metadata["model_provenance"] = model.provenance
    run.result.metadata["positive_meaning"] = "a recorded rearrest within two years"
    preprocess = predictor.pipeline.named_steps["preprocess"]
    coefficients = predictor.pipeline.named_steps["classifier"].coef_[0]
    intercept = predictor.pipeline.named_steps["classifier"].intercept_[0]
    reference = np.asarray(predictor.training_reference)

    effect_errors, reconstruction_errors, verified = [], [], 0
    for row_id in sampled_ids(run.rows.index):
        case_id = archived.index[row_id - 1]
        row = {**run.rows.loc[row_id].to_dict(), "case_id": case_id}
        explanation = run.result.explain_case(row, model1=model)
        require(explanation.level == "verified_feature_effects", "Original COMPAS case evidence did not replay")
        evidence = explanation.technical_view
        attribution = evidence["attribution"]
        require(attribution["units"] == "log_odds"
                and attribution["method"] == "reference_centered_logistic_regression", "Original COMPAS evidence method")
        require(evidence["prediction"]["threshold"] == metadata["cutoff"]
                and evidence["prediction"]["predicted_class"] == predicted[row_id - 1], "Original COMPAS decision rule")
        values = {term["feature"]: term["contribution"] for term in attribution["ranked_features"]}
        require(values.keys() == {*NUMERIC_FEATURES, CHARGE_FEATURE}, "Original COMPAS feature names")
        transformed = preprocess.transform(cases.loc[[case_id]])[0]
        # Compare the fitted linear score before and after replacing only the selected feature.
        names = [*NUMERIC_FEATURES, *([CHARGE_FEATURE] * (len(coefficients) - len(NUMERIC_FEATURES)))]
        baseline = float(np.dot(coefficients, reference) + intercept)
        close(attribution["baseline_log_odds"], baseline, "Original COMPAS reference log odds")
        for feature, contribution in values.items():
            replaced = np.where(np.asarray(names) == feature, transformed, reference)
            expected = float(np.dot(coefficients, replaced) + intercept - baseline)
            close(contribution, expected, "Original COMPAS feature replacement log odds")
            effect_errors.append(abs(contribution - expected))
        probability = float(expit(baseline + sum(values.values())))
        close(probability, scores[row_id - 1], "Original COMPAS reconstructed probability")
        close(attribution["reconstructed_probability"], probability, "Original COMPAS recorded reconstruction")
        close(evidence["prediction"]["probability"], scores[row_id - 1], "Original COMPAS evidence probability")
        reconstruction_errors.append(abs(probability - scores[row_id - 1]))
        verified += 1

    result.update({
        "reference_metric_comparison": reference_checks,
        "maximum_archived_score_error": float(np.max(np.abs(scores - archived["probability"]))),
        "explainability": {
            "cases": verified,
            "units": "log_odds",
            "feature_effects_compared": len(effect_errors),
            "maximum_absolute_log_odds_effect_error": max(effect_errors),
            "maximum_reconstruction_error": max(reconstruction_errors),
        },
    })
    return archived.join(cases), result


def timing_replay(snapshot, metadata, archived):
    folder = snapshot / "timing_and_custody"
    timing = load_csv(folder / "timing-evaluation.local.csv")
    attributes = ["race", "sex"]
    observed = timing["two_year_recid"].astype(int).to_numpy()
    np.testing.assert_array_equal(timing[attributes], archived[attributes], err_msg="COMPAS shared audit attributes")
    np.testing.assert_array_equal(observed, archived["two_year_recid"], err_msg="COMPAS shared observed outcomes")
    evidence_path = folder / "candidate-import-check.json"
    require(tuple(read_json(evidence_path)["approved_artifact_types"]) == REVIEWED_TIMING_TYPES,
            "Timing model trusted types diverge from prior review")
    path = folder / "compas-timing-candidate.skops"
    kinds = {feature: "categorical" if feature in ("c_charge_degree", "screening_custody") else "numeric"
             for feature in timing.columns if feature not in (*attributes, "two_year_recid")}
    run = import_and_audit(
        timing, AuditConfig(["race"], target_column="two_year_recid", positive_label=1, negative_label=0,
                            random_state=SEED),
        path=path, feature_types=kinds, trusted_types=REVIEWED_TIMING_TYPES,
        expected_digest=metadata["files_sha256"][f"timing_and_custody/{path.name}"],
        cutoff=metadata["cutoff"], n_resamples=RESAMPLES,
    )
    np.testing.assert_array_equal(run.rows.index, np.arange(1, len(archived) + 1), err_msg="Timing COMPAS audit rows")
    np.testing.assert_array_equal(run.rows["y_true"], observed, err_msg="Timing COMPAS audit labels")
    features = pd.DataFrame({
        key: pd.to_numeric(timing[key], errors="raise").astype(float) if kind == "numeric"
        else timing[key].replace("", np.nan).astype(object)
        for key, kind in kinds.items()
    }, columns=run.model._features.columns).set_axis(run.rows.index)
    pd.testing.assert_frame_equal(run.model._features, features)
    common = archived.columns.intersection(features.columns)
    require(len(common) == 6, "Timing COMPAS input schema does not contain the six original features")
    pd.testing.assert_frame_equal(
        features[common].reset_index(drop=True), archived[common].reset_index(drop=True),
        check_dtype=False, check_exact=True,
    )
    estimator = run.model._estimator
    scores = estimator.predict_proba(features)[:, positive_index(estimator, 1)]
    predicted = (scores >= metadata["cutoff"]).astype(int)
    np.testing.assert_allclose(run.rows["y_score"], scores, rtol=0, atol=1e-12, err_msg="Timing COMPAS scores")
    np.testing.assert_array_equal(run.rows["y_pred"], predicted, err_msg="Timing COMPAS predictions")
    result = audit_summary(run.result, observed, predicted, scores)
    result["reference_metric_comparison"] = check_metrics(
        "COMPAS timing and custody", run.result, predicted, timing[["race"]], observed,
    )
    result["explainability"] = checked_explanations(
        run.model, sampled_ids(run.rows.index), run.explain,
        positive_label=1, compare_exact=False, label="COMPAS timing and custody",
    )
    return result


def replay_baselines(research_root):
    snapshot = research_root / "artifacts" / SNAPSHOT
    manifest = read_json(BASELINE_MANIFEST)
    verify(snapshot, manifest)
    source = str((research_root / "src").resolve())
    sys.path.insert(0, source)
    try:
        original = manifest["baselines"]["original"]
        timing = manifest["baselines"]["timing_and_custody"]
        archived, original_result = original_replay(
            research_root, snapshot, original, manifest["training_rows"],
        )
        timing_result = timing_replay(snapshot, timing, archived)
        for name, result in (("original", original_result), ("timing_and_custody", timing_result)):
            saved = manifest["baselines"][name]
            require(result["correct"] == saved["test_correct"], f"{name} COMPAS archived correct count changed")
            close(result["accuracy"], saved["test_accuracy"], f"{name} COMPAS archived accuracy")
            result["classification_cutoff"] = saved["cutoff"]
        require(len(archived) == manifest["archived_test_rows"], "COMPAS test count changed")
    finally:
        sys.path.remove(source)
        verify(snapshot, manifest)
    return {
        "status": "replayed",
        "snapshot": SNAPSHOT,
        "files_verified_before_and_after": sum(len(entry["files_sha256"]) for entry in manifest["baselines"].values()),
        "source_csv_sha256": COMPAS_RAW_SHA256,
        "training_rows_archived": manifest["training_rows"],
        "archived_test_rows": len(archived),
        "baselines": {"original": original_result, "timing_and_custody": timing_result},
    }
