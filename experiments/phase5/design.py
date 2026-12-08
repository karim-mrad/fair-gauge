"""Prespecified Phase 5 design shared by the runner and reports."""

from dataclasses import asdict, dataclass

SEED = 52061
OUTER_FOLDS = 5
INNER_FOLDS = 4
POLICY_FOLDS = 3
BUDGETS = {"A": 0.0, "B": 0.005, "C": 0.010, "D": 0.020}
THRESHOLDS = tuple(round(0.30 + i * 0.02, 2) for i in range(21))
TPR_CUTS = tuple(round(0.20 + i * 0.02, 2) for i in range(31))
POSTPROCESSOR_GRID = 200
EG_ITERATIONS = 20
GRID_SIZE = 9
RESAMPLES = 2500
XAI_CASES = 64
XAI_PERMUTATIONS = 48


@dataclass(frozen=True)
class Trial:
    name: str
    stage: str
    recipe: str = "all24"
    method: str = "logistic"
    constraint: str | None = None
    parameter: float = 0.5


BENCHMARK = Trial("baseline", "baseline")
PREPROCESSING = (
    Trial("reweigh", "preprocessing", method="reweigh"),
    Trial("group_weights", "preprocessing", method="group_weights"),
    Trial("class_weights", "preprocessing", method="class_weights"),
    Trial("log_history", "preprocessing", recipe="log_history"),
    Trial("exclude_custody_status", "preprocessing", recipe="no_screening_custody"),
    Trial("conventional_drop", "preprocessing", method="conventional_drop"),
    Trial("guided_drop", "preprocessing", method="guided_drop"),
)
IN_PROCESSING = tuple(
    Trial(f"{method}_{constraint}", "in_processing", method=method, constraint=constraint, parameter=0.05)
    for method in ("eg", "grid") for constraint in ("dp", "opportunity", "odds")
) + (Trial("eg_odds_tight", "in_processing", method="eg", constraint="odds", parameter=0.02),)
POSTPROCESSING = (
    *(Trial(f"global_{cutoff:.2f}", "postprocessing", method="global", parameter=cutoff) for cutoff in THRESHOLDS
      if cutoff != 0.5),
    *(Trial(f"group_tpr_{target:.2f}", "postprocessing", method="group_tpr", parameter=target)
      for target in (0.40, 0.50, 0.60, 0.70)),
    Trial("threshold_equal_opportunity", "postprocessing", method="threshold", constraint="opportunity"),
    Trial("threshold_equalized_odds", "postprocessing", method="threshold", constraint="odds"),
)
TRIALS = (BENCHMARK, *PREPROCESSING, *IN_PROCESSING, *POSTPROCESSING)
BY_NAME = {trial.name: trial for trial in TRIALS}
ROLES = ("unmitigated", "best_fairness", "tradeoff", "budget_A", "budget_B", "budget_C", "budget_D",
         "interpretable", "global_threshold")


def settings():
    return {
        "seed": SEED, "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
        "postprocessing_score_crossfit_folds": POLICY_FOLDS,
        "split": "Stratified by recorded binary outcome. Outer seed=seed, inner seed=seed+100+outer_fold. "
                 "The all-development refit uses outer_fold=5. Threshold training scores use "
                 "seed+1000+100*outer_fold+inner_fold, with inner_fold=4 for outer refits.",
        "accuracy_loss_budgets": BUDGETS, "baseline_cutoff": 0.5,
        "min_group_size": 30, "min_outcome_denominator": 20,
        "selection": {
            "objective": "Minimize supported race equalized-odds gap. Tie-break with higher accuracy, "
                         "higher balanced accuracy, then fixed configuration name.",
            "budgets": "Apply accuracy floors against matched inner baseline. Require lower supported race gap "
                       "for a mitigation under a budget. Baseline is the fallback.",
            "tradeoff": "Same rule as the 1.00 pp loss budget.",
            "interpretable": "Only single logistic scores and uniform thresholds, with a 1.00 pp loss budget.",
            "global_threshold": "Only uniform thresholds, with a 1.00 pp loss budget.",
            "minimum_class_assignment_fraction": 0.05,
            "fixed_configurations": "Each prespecified configuration also evaluated out-of-fold for descriptive comparison.",
        },
        "crossfit_budget": {"upper_bound_score_fits": (OUTER_FOLDS + 1) * (INNER_FOLDS + 1) *
                             (1 + len(PREPROCESSING) + len(IN_PROCESSING) + POLICY_FOLDS),
                             "estimator_threads": 1, "eg_max_iterations": EG_ITERATIONS,
                             "grid_size": GRID_SIZE, "threshold_optimizer_grid_size": POSTPROCESSOR_GRID},
        "deterministic_tpr_cutoff_grid": list(TPR_CUTS),
        "randomized_decisions": "Frozen SHA-256 uniform draw per stable case ID and seed, shared for comparisons.",
        "bootstrap_replicates": RESAMPLES, "explanation_global_sample": XAI_CASES,
        "explanation_permutations_cap": XAI_PERMUTATIONS,
        "trials": [asdict(trial) for trial in TRIALS], "roles": list(ROLES),
    }
