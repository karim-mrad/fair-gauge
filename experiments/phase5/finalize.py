"""Freeze research policy instances and verify outer-fold predictions."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter

import joblib
import numpy as np

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import save_json
from experiments.phase4.study import MemorySample, TARGET

from .baseline import dump_model
from .decisions import DecisionModel, fit_policy
from .design import BUDGETS, BY_NAME, INNER_FOLDS, OUTER_FOLDS, SEED, TRIALS
from .explanations import local_score, sampled_positions, summarize_explanations
from .models import base_score
from .study import _inner, _read_fold_models, _record_lock, _score_trial, choose_candidates, crossfit_scores
from .uncertainty import paired


def _prediction_record(values):
    score, decision, chance = values
    return {"probability": score.tolist(), "decision": decision.tolist(), "action_probability": chance.tolist()}


def _verify_output(model, frame, recorded):
    score, decision, chance = model.predict(frame)
    np.testing.assert_allclose(score, recorded["probability"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(decision, recorded["decision"])
    np.testing.assert_allclose(chance, recorded["action_probability"], atol=1e-12, rtol=0)


def _freeze(out, data, split):
    # Apply the same inner selection rule on all eligible development records for future external validation.
    validation = _inner(out, data, OUTER_FOLDS, split, TRIALS)
    roles = choose_candidates(validation)
    _record_lock(out / "candidate-selection.json", {
        "scope": "Future external-evaluation instances fitted on all eligible discovery cases.",
        "comparability": "Outer-fold results estimate the selection procedure. A refitted instance can select a different method.",
        "selection_metrics": validation, "chosen": roles,
    })
    reference = base_score(data)
    p_train = None
    probe = data.iloc[:16]
    receipts = {}
    role_instances = set(roles.values())
    for name in sorted(role_instances | {"class_weights"}):
        path = out / "candidates" / name / "pipeline.joblib"
        receipt = path.with_name("freeze.json")
        if receipt.exists():
            proof = read_json(receipt)
            if proof["sha256"] != digest(path) or proof["configuration"]["name"] != name:
                raise ValueError(f"Candidate checkpoint changed at {name}.")
        else:
            trial = BY_NAME[name]
            if trial.method in ("threshold", "group_tpr") and p_train is None:
                p_train = crossfit_scores(data, SEED + 1000 + 100 * OUTER_FOLDS + INNER_FOLDS)
            with MemorySample() as memory:
                start = perf_counter()
                score, fit_details = _score_trial(trial, data, reference)
                policy = fit_policy(trial, score, data, p_train)
                model = DecisionModel(score, policy)
                fit_seconds = perf_counter() - start
            dump_model(path, model)
            features = model.score_model.features
            proof = {
                "configuration": asdict(trial), "sha256": digest(path), "bytes": path.stat().st_size,
                "training_scope": "eligible development only", "training_rows": len(data), "fit_details": fit_details,
                "ordered_features": features, "ordered_dtypes": [str(data[field].dtype) for field in features],
                "prediction_policy": model.policy.document(), "calibration": "none",
                "fit_seconds_excluding_shared_fits": fit_seconds, "peak_process_rss_bytes": memory.peak,
                "probe_case_ids": probe.index.tolist(), "probe": _prediction_record(model.predict(probe)),
            }
            save_json(receipt, proof)
        candidate = joblib.load(path)
        _verify_output(candidate, probe, proof["probe"])
        _verify_output(candidate, probe.iloc[::-1], {key: value[::-1] for key, value in proof["probe"].items()})
        receipts[name] = {"artifact_sha256": proof["sha256"], "probe_rows_reproduced": len(probe),
                          "uses_race_at_prediction": proof["prediction_policy"]["uses_race_at_prediction"],
                          "parameters": proof["prediction_policy"]}
    return {"by_role": roles, "instances": {name: receipts[name] for name in sorted(role_instances)}}


def _replay_outer(out, data, assignment):
    checked = 0
    for fold in range(OUTER_FOLDS):
        frame = data.iloc[assignment == fold]
        directory = out / "folds" / str(fold) / "outer"
        for path in sorted(directory.glob("*.joblib")):
            record = read_json(path.with_suffix(".json"))
            model = _read_fold_models(path, record)
            if {"race", "sex", TARGET, "decile_score"} & set(model.score_model.features):
                raise ValueError("A predictive feature has an excluded column.")
            _verify_output(model, frame, record)
            checked += 1
    return checked


def _budget_report(out, fixed_reports, selected):
    before = fixed_reports["baseline"]
    limits = {"baseline_accuracy": before["predictive"]["accuracy"], "baseline_gap": before["comparison"]["supported_race_eod"]}
    scenarios = {}
    for name, cap in BUDGETS.items():
        role = f"budget_{name}"
        floor = limits["baseline_accuracy"] - cap
        comparison = selected[role]
        point_gap = comparison["comparison"]["supported_race_eod"]
        choices = []
        for fold in range(OUTER_FOLDS):
            selection = read_json(out / "folds" / str(fold) / "selection.json")
            chosen = selection["roles"][role]
            baseline = selection["inner_metrics"]["baseline"]["accuracy"]
            learned = selection["inner_metrics"][chosen]
            choices.append({"fold": fold, "accuracy_floor": baseline - cap, "chosen": chosen,
                            "inner_accuracy": learned["accuracy"], "inner_gap": learned["supported_race_eod"]})
        descriptive = [key for key, report in fixed_reports.items() if "predictive" in report
                       and report["predictive"]["accuracy"] + 1e-12 >= floor
                       and .05 <= report["comparison"]["positive_assignment_rate"] <= .95
                       and report["comparison"]["supported_race_eod"] is not None
                       and report["comparison"]["supported_race_eod"] < limits["baseline_gap"] - 1e-12]
        descriptive.sort(key=lambda key: (fixed_reports[key]["comparison"]["supported_race_eod"],
                                          -fixed_reports[key]["predictive"]["accuracy"], key))
        scenarios[name] = {
            "maximum_accuracy_loss": cap, "descriptive_outer_accuracy_floor": floor,
            "pooled_nested_accuracy": comparison["predictive"]["accuracy"], "pooled_nested_supported_race_gap": point_gap,
            "nested_procedure_met_observed_accuracy_floor": comparison["predictive"]["accuracy"] + 1e-12 >= floor,
            "nested_relative_gap_reduction": 1 - point_gap / limits["baseline_gap"] if limits["baseline_gap"] else None,
            "outer_floor_applied_to_all_fixed_configurations_descriptively": descriptive,
            "outer_descriptive_note": "Observed comparison only. Candidate checkpoints use the frozen inner selection rule.",
            "inner_choices": choices,
        }
    return {**limits, "scenarios": scenarios}


def _uncertainty_analysis(data, fixed, procedures):
    names = {
        f"role-{role}": (fixed["baseline"], values) for role, values in procedures.items()
        if role not in ("unmitigated", "tradeoff") and "decision" in values
    }
    for name in ("class_weights", "log_history", "threshold_equalized_odds", "threshold_equal_opportunity"):
        if "decision" in fixed[name]:
            names[name] = (fixed["baseline"], fixed[name])
    if all("decision" in fixed[name] for name in ("guided_drop", "conventional_drop")):
        names["guided_vs_conventional_drop"] = (fixed["conventional_drop"], fixed["guided_drop"])
    family_tests = 2 * len(names)
    return {
        "method": "Paired percentile bootstrap conditional on observed race, sex and outcome cell counts. "
                  "Joint baseline/candidate predictions are resampled together within each cell.",
        "limitations": "Conditional on the fitted fold models and available case linkage. Includes neither training resampling "
                       "nor geographic transport. A small cell can yield misleadingly narrow paired intervals.",
        "primary_family_tests": family_tests, "adjusted_interval_level": 1 - .05 / family_tests,
        "comparisons": {name: paired(data, first["decision"], second["decision"], primary_alpha=.05 / family_tests)
                        for name, (first, second) in names.items()},
    }


def _explanation_comparison(out, data, outer, fixed, roles, selections):
    definitions = {"unmitigated": (["baseline"] * OUTER_FOLDS, fixed["baseline"])}
    definitions.update({name: ([lock[name] for lock in selections], values)
                        for name, values in roles.items() if name != "unmitigated" and "decision" in values})
    for name in ("class_weights", "guided_drop", "conventional_drop"):
        if "decision" in fixed[name]:
            definitions[name] = ([name] * OUTER_FOLDS, fixed[name])
    y = data[TARGET].to_numpy()
    reference_decisions = fixed["baseline"]["decision"]
    regular_sample = sampled_positions(len(data))
    reference_columns = read_json(out / "folds" / "0" / "outer" / "baseline.json")["ordered_features"]
    loaded, cached_scores = {}, {}
    result = {}

    def explain(position, names, prediction):
        fold = int(outer[position])
        name = names[fold]
        key = (fold, name)
        if key not in loaded:
            directory = out / "folds" / str(fold) / "outer"
            proof = read_json(directory / f"{name}.json")
            loaded[key] = _read_fold_models(directory / f"{name}.joblib", proof)
        model = loaded[key]
        row = data.iloc[[position]]
        p = float(prediction["probability"][position])
        score_key = "baseline" if BY_NAME[name].stage == "postprocessing" else name
        score_key = (score_key, position)
        if score_key not in cached_scores:
            reference = data.iloc[outer != fold].iloc[[0]]
            cached_scores[score_key] = local_score(model.score_model, reference, row, p)
        evidence = cached_scores[score_key]
        if abs(evidence["score"] - p) > 1e-12:
            raise ValueError("Reused score explanation differed from the recorded score.")
        return {
            **evidence, "fold": fold, "race": str(row.race.iat[0]), "recorded_outcome": int(y[position]),
            "decision": int(prediction["decision"][position]), "configuration": name,
            "decision_rule": model.rule_for(row, p, float(prediction["action_probability"][position])),
        }

    for name, (configurations, prediction) in definitions.items():
        d, p = prediction["decision"], prediction["probability"]
        changes = {
            "false_positives_corrected": (y == 0) & (d == 0) & (reference_decisions == 1),
            "false_positives_created": (y == 0) & (d == 1) & (reference_decisions == 0),
            "false_negatives_corrected": (y == 1) & (d == 1) & (reference_decisions == 0),
            "false_negatives_created": (y == 1) & (d == 0) & (reference_decisions == 1),
        }
        rows = [explain(pos, configurations, prediction) for pos in regular_sample]
        examples = {
            reason: [{"before": explain(int(pos), definitions["unmitigated"][0], fixed["baseline"]),
                      "after": explain(int(pos), configurations, prediction)} for pos in np.flatnonzero(mask)[:2]]
            for reason, mask in changes.items()
        }
        result[name] = {
            "global": summarize_explanations(rows, reference_columns),
            "sample": rows, "representative_decision_changes": examples,
            "error_changes": {key: int(mask.sum()) for key, mask in changes.items()},
            "high_confidence_errors_using_underlying_score": {
                "false_positives": int(((d == 1) & (y == 0) & (p >= .75)).sum()),
                "false_negatives": int(((d == 0) & (y == 1) & (p <= .25)).sum()),
            },
        }
    return {
        "scope": "Fixed random global sample, common fold-training reference row, score-probability units. "
                 "Additional changed-decision examples are reported separately and do not enter global averages.",
        "policy_scope": "Attribution explains only the underlying fitted scores. The rule record identifies group cutoffs, "
                        "assignment probabilities and the retained draw where applicable.",
        "results": result, "distinct_score_explanations": len(cached_scores),
    }


def finish(out, data, assignment, split, fixed, roles, fixed_reports, selected_reports, selections):
    for name, compute in (
        ("06-accuracy-loss-budgets", lambda: _budget_report(out, fixed_reports, selected_reports)),
        ("07-statistical-uncertainty", lambda: _uncertainty_analysis(data, fixed, roles)),
        ("08-explainability-comparison", lambda: _explanation_comparison(out, data, assignment, fixed, roles, selections)),
    ):
        path = out / f"{name}.json"
        if not path.exists():
            print(f"Building {name}", flush=True)
            save_json(path, compute())
    locked = _freeze(out, data, split)
    replay = _replay_outer(out, data, assignment)
    _record_lock(out / "locked-candidates.json", {**locked, "outer_pipeline_replays": replay})
    changes = {
        method: Counter(read_json(out / "folds" / str(fold) / "outer" / f"{method}.json")["fit_details"]["dropped"]
                        for fold in range(OUTER_FOLDS))
        for method in ("conventional_drop", "guided_drop")
        if "decision" in fixed[method]
    }
    save_json(out / "09-guided-comparison.json", {
        "same_budget": "Each method chooses one redundant timing/custody input from the same within-fold pool, "
                       "using one shared baseline fit and one logistic refit on the same development rows.",
        "comparison": read_json(out / "07-statistical-uncertainty.json")["comparisons"].get("guided_vs_conventional_drop"),
        "selected_features_by_method": {method: {str(name): count for name, count in values.items()}
                                        for method, values in changes.items()},
    })
    from .reporting import report
    report(out, fixed_reports, selected_reports)
