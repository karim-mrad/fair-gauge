"""Checkpointed nested evaluation and candidate selection."""

from io import StringIO
import logging
from time import perf_counter
import warnings

import joblib
import numpy as np

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import fingerprint, save_json
from experiments.phase4.study import MemorySample, TARGET

from .baseline import baseline_model_path, dump_model
from .data import assign_folds
from .decisions import DecisionModel, fit_policy
from .design import BENCHMARK, BUDGETS, BY_NAME, INNER_FOLDS, OUTER_FOLDS, POLICY_FOLDS, SEED, TRIALS
from .evaluation import evaluate, selection_metrics
from .mitigation import fit_score
from .models import base_score


def crossfit_scores(data, seed):
    assignment = assign_folds(data, POLICY_FOLDS, seed)
    probability = np.empty(len(data))
    for fold in range(POLICY_FOLDS):
        keep = assignment != fold
        probability[~keep] = base_score(data.iloc[keep]).probability(data.iloc[~keep])
    return probability


def choose_candidates(values):
    """Choose predeclared roles from matched inner-fold metrics only."""
    baseline = values[BENCHMARK.name]
    eligible = {
        name: result for name, result in values.items()
        if result.get("supported_race_eod") is not None and 0.05 <= result["positive_assignment_rate"] <= .95
    }

    def rank(name):
        result = eligible[name]
        return (result["supported_race_eod"], -result["accuracy"], -result["balanced_accuracy"], name)

    def constrained(budget, allowable):
        choices = [name for name, result in eligible.items() if allowable(BY_NAME[name])
                   and result["accuracy"] + 1e-12 >= baseline["accuracy"] - budget
                   and result["supported_race_eod"] < baseline["supported_race_eod"] - 1e-12]
        return min(choices, key=rank, default=BENCHMARK.name)

    roles = {
        "unmitigated": BENCHMARK.name,
        "best_fairness": min(eligible, key=rank, default=BENCHMARK.name),
        **{f"budget_{name}": constrained(budget, lambda trial: True) for name, budget in BUDGETS.items()},
        "interpretable": constrained(BUDGETS["C"], lambda trial: trial.method not in ("eg", "threshold", "group_tpr")),
        "global_threshold": constrained(BUDGETS["C"], lambda trial: trial.method in ("global", "logistic")
                                        and trial.stage in ("baseline", "postprocessing")),
    }
    roles["tradeoff"] = roles["budget_C"]
    return roles


def _read_benchmark(path):
    receipt = read_json(path.with_suffix(".json"))
    if digest(path) != receipt["sha256"]:
        raise ValueError("The baseline fold checkpoint changed.")
    return joblib.load(path), receipt


def _score_trial(trial, train, benchmark):
    if trial.stage in ("baseline", "postprocessing"):
        return benchmark, {}
    return fit_score(trial, train, benchmark)


def _read_fold_models(path, record):
    if record["model_sha256"] != digest(path):
        raise ValueError(f"The pipeline changed at {path.name}.")
    return joblib.load(path)


def block(directory, train, test, trials, seed, *, store_models=False, benchmark_path=None):
    """Fit configurations on train and store predictions for a disjoint comparison slice."""
    values = {}
    waiting = []
    membership = fingerprint({"train": train.index.tolist(), "validation": test.index.tolist()})
    for trial in trials:
        record_path = directory / f"{trial.name}.json"
        if record_path.is_file():
            record = read_json(record_path)
            if record["membership_sha256"] != membership:
                raise ValueError(f"Split membership changed at {record_path}.")
            if (trial.method == "grid" and record.get("error_type") == "TypeError"
                    and "ErrorRate.load_data()" in record.get("error", "") and "control_features" in record["error"]):
                archive = directory / "failed-attempts" / record_path.name
                if not archive.exists():
                    save_json(archive, record)
                waiting.append(trial)
            else:
                values[trial.name] = record
        else:
            waiting.append(trial)
    if not waiting:
        return values

    start = perf_counter()
    if benchmark_path is None:
        benchmark = base_score(train)
        benchmark_receipt = {"fit_seconds": perf_counter() - start}
    else:
        benchmark, benchmark_receipt = _read_benchmark(benchmark_path)
    policy_score, shared_policy_seconds = None, 0.0
    if any(trial.method in ("group_tpr", "threshold") for trial in waiting):
        start = perf_counter()
        policy_score = crossfit_scores(train, seed)
        shared_policy_seconds = perf_counter() - start

    logger = logging.getLogger("fairlearn")
    for trial in waiting:
        model_path = directory / f"{trial.name}.joblib"
        record_path = directory / f"{trial.name}.json"
        result = {"membership_sha256": membership, "method": trial.method, "stage": trial.stage}
        log = StringIO()
        handler = logging.StreamHandler(log)
        handler.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            with MemorySample() as memory, warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                start = perf_counter()
                model, fit_details = _score_trial(trial, train, benchmark)
                fit_time = perf_counter() - start
                if trial.stage in ("baseline", "postprocessing"):
                    fit_time = benchmark_receipt["fit_seconds"]
                start = perf_counter()
                policy = fit_policy(trial, model, train, policy_score)
                policy_time = perf_counter() - start
                model = DecisionModel(model, policy)
                start = perf_counter()
                score, decision, chance = model.predict(test)
                prediction_time = perf_counter() - start
            if store_models:
                dump_model(model_path, model)
                result.update(model_sha256=digest(model_path), artifact_bytes=model_path.stat().st_size)
            result.update(
                probability=score.tolist(), decision=decision.tolist(), action_probability=chance.tolist(),
                policy=policy.document(), fit_details=fit_details, ordered_features=model.score_model.features,
                score_semantics=("mean cost-sensitive logistic score" if trial.method == "eg"
                                 else "uncalibrated positive-class logistic score"),
                calibration="none", rows=len(test), warnings=sorted({str(item.message) for item in captured}),
                mitigation_log=log.getvalue().splitlines(),
                resources={"model_fit_seconds": fit_time, "policy_fit_seconds": policy_time,
                           "shared_policy_score_seconds": shared_policy_seconds if trial.method in ("threshold", "group_tpr") else 0.0,
                           "batch_predict_seconds": prediction_time, "peak_process_rss_bytes": memory.peak},
            )
        except Exception as error:
            print(f"{trial.name} failed at {directory.parent.name}/{directory.name}: {type(error).__name__}: {error}",
                  flush=True)
            result.update(error_type=type(error).__name__, error=str(error))
        finally:
            logger.removeHandler(handler)
            handler.close()
        save_json(record_path, result)
        values[trial.name] = result
    return values


def _combine(trials, blocks, data, assignment):
    combined = {}
    for name in trials:
        segments = [block_values[name] for block_values in blocks]
        if any("error" in segment for segment in segments):
            combined[name] = {"incomplete_folds": [i for i, segment in enumerate(segments) if "error" in segment]}
            continue
        combined[name] = {}
        for key in ("probability", "decision", "action_probability"):
            values = np.empty(len(data), dtype=int if key == "decision" else float)
            for fold, segment in enumerate(segments):
                values[assignment == fold] = segment[key]
            combined[name][key] = values
    return combined


def _inner(out, training, outer_fold, split, trials):
    ordered = split["inner"][str(outer_fold)]
    inner = np.asarray([ordered[case_id] for case_id in training.index])
    blocks = [
        block(out / "folds" / str(outer_fold) / "inner" / str(fold), training.iloc[inner != fold],
              training.iloc[inner == fold], trials, SEED + 1000 + 100 * outer_fold + fold)
        for fold in range(INNER_FOLDS)
    ]
    combinations = _combine([trial.name for trial in trials], blocks, training, inner)
    values = {
        name: (selection_metrics(training[TARGET], value["decision"], training.race) if "decision" in value else value)
        for name, value in combinations.items()
    }
    return values


def _record_lock(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"The inner selection changed at {path.name}.")
    else:
        save_json(path, value)


def _serialize_results(out, data, assignment, blocks, trials, locks):
    fixed = _combine([trial.name for trial in trials], blocks, data, assignment)
    for name, values in fixed.items():
        if "decision" not in values:
            continue
        save_json(out / "predictions" / f"{name}.json", {key: value.tolist() for key, value in values.items()})
    procedures = {}
    if locks:
        for role in locks[0]:
            segments = [{role: fold[lock[role]]} for fold, lock in zip(blocks, locks, strict=True)]
            values = _combine([role], segments, data, assignment)[role]
            procedures[role] = values
            if "decision" in values:
                save_json(out / "predictions" / f"role-{role}.json", {
                    **{key: value.tolist() for key, value in values.items()}, "applied_configurations": [lock[role] for lock in locks],
                })
    return fixed, procedures


def _fold_summary(records, assignment, data, values):
    fit = [record["resources"] for record in records]
    midpoint = np.array([item["batch_predict_seconds"] for item in fit])
    record_bytes = [record["artifact_bytes"] for record in records]
    peaks = [item["peak_process_rss_bytes"] for item in fit if item["peak_process_rss_bytes"] is not None]
    return {
        "resources": {
            "model_fit_seconds_total": sum(row["model_fit_seconds"] for row in fit),
            "policy_fit_seconds_total": sum(row["policy_fit_seconds"] for row in fit),
            "shared_policy_crossfit_seconds_total": sum(row["shared_policy_score_seconds"] for row in fit),
            "median_predict_ms_per_case": float(np.median(midpoint / np.bincount(assignment)) * 1000),
            "peak_process_rss_bytes": max(peaks, default=None), "median_pipeline_bytes": float(np.median(record_bytes)),
        },
        "fold_metrics": [selection_metrics(data.iloc[assignment == f][TARGET], values["decision"][assignment == f],
                                          data.iloc[assignment == f].race) for f in range(OUTER_FOLDS)],
        "score_semantics": sorted({record["score_semantics"] for record in records}),
        "policy_methods": sorted({record["policy"]["method"] for record in records}),
        "uses_race_at_prediction": any(record["policy"]["uses_race_at_prediction"] for record in records),
        "randomized_cases": int(((values["action_probability"] > 0) & (values["action_probability"] < 1)).sum()),
    }


def _evaluate_set(data, assignment, blocks, values, roles=None):
    result = {}
    for name, arrays in values.items():
        names = [name] * len(blocks) if roles is None else [lock[name] for lock in roles]
        records = [block_values[key] for block_values, key in zip(blocks, names, strict=True)]
        if "decision" not in arrays:
            result[name] = {"incomplete_folds": arrays["incomplete_folds"], "failures": [
                {"fold": i, "type": r["error_type"], "message": r["error"]} for i, r in enumerate(records) if "error" in r
            ]}
            continue
        result[name] = {
            **evaluate(data, arrays["probability"], arrays["decision"], arrays["action_probability"]),
            **_fold_summary(records, assignment, data, arrays), "configurations_by_fold": names,
        }
    return result


def execute(out, data, assignment, split, through):
    order = ("baseline", "preprocessing", "in_processing", "postprocessing")
    stage = "postprocessing" if through == "complete" else through.replace("-", "_")
    # Every configuration and selection criterion is fixed before its outer scoring.
    trials = [trial for trial in TRIALS if order.index(trial.stage) <= order.index(stage)]
    complete_menu = through in ("postprocessing", "complete")
    locked, blocks = [], []
    for fold in range(OUTER_FOLDS):
        train, test = data.iloc[assignment != fold], data.iloc[assignment == fold]
        print(f"Phase 5 {through}, outer fold {fold + 1}/{OUTER_FOLDS}", flush=True)
        path = out / "folds" / str(fold)
        inner = _inner(out, train, fold, split, trials)
        if complete_menu:
            roles = choose_candidates(inner)
            _record_lock(path / "selection.json", {"inner_metrics": inner, "roles": roles})
            locked.append(roles)
        blocks.append(block(path / "outer", train, test, trials, SEED + 1000 + 100 * fold + INNER_FOLDS,
                            store_models=True, benchmark_path=baseline_model_path(out, fold)))
    fixed, procedures = _serialize_results(out, data, assignment, blocks, trials, locked)
    fixed_reports = _evaluate_set(data, assignment, blocks, fixed)
    for i, name in enumerate(order[1:], 2):
        if order.index(name) <= order.index(stage):
            result = {trial.name: fixed_reports[trial.name] for trial in trials if trial.stage == name}
            save_json(out / f"0{i}-{name.replace('_', '-')}.json", result)
    if complete_menu:
        selected_reports = _evaluate_set(data, assignment, blocks, procedures, roles=locked)
        path = out / "05-accuracy-fairness.json"
        save_json(path, {"fixed": fixed_reports, "procedures": selected_reports, "outer_selections": locked})
    print(f"Recorded {sum('predictive' in value for value in fixed_reports.values())}/{len(fixed_reports)} fixed "
          f"configurations under {through}.", flush=True)
    if through == "complete":
        from .finalize import finish
        finish(out, data, assignment, split, fixed, procedures, fixed_reports, selected_reports, locked)
