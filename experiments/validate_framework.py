"""Run the validation study and write aggregate, reproducible evidence."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from experiments.benchmarks import public_benchmarks
from experiments.fidelity_validation import background_validation, fidelity_validation
from experiments.metric_validation import RESAMPLES, SEED, synthetic_validation
from experiments.statistical_validation import confidence_validation


def validate(data_dir, *, download=False, compare_shap=False):
    print("Checking fairness calculations and controlled bias scenarios", flush=True)
    synthetic = synthetic_validation()
    print("Checking confidence interval endpoints, coverage and sparse cells", flush=True)
    confidence = confidence_validation()
    print("Checking exact feature effects and explanation safeguards", flush=True)
    fidelity = fidelity_validation()
    print("Checking feature-ranking sensitivity to the explanation background", flush=True)
    sensitivity = background_validation(compare_shap=compare_shap)
    print("Training and auditing six public dataset benchmark classifiers", flush=True)
    benchmarks = public_benchmarks(data_dir, download=download)

    comparisons = [*synthetic["controlled_scenarios"], synthetic["sparse_intersection"], synthetic["targetless"]]
    comparisons.extend(model["reference_metric_comparison"]
                       for dataset in benchmarks.values() for model in dataset["models"].values())
    return {
        "schema_version": 1,
        "study": "FairGauge and Explainability experimental validation",
        "settings": {"split_seed": SEED, "audit_bootstrap_draws": RESAMPLES},
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in
               ("numpy", "pandas", "scipy", "scikit-learn", "fairlearn", "statsmodels", "joblib", "skops")},
        },
        "fairness_reference_totals": {
            "audits_compared": len(comparisons),
            "scalar_comparisons": sum(item["scalar_comparisons"] for item in comparisons),
            "undefined_contract_checks": sum(item["undefined_contract_checks"] for item in comparisons),
        },
        "synthetic_bias": synthetic,
        "confidence_intervals": confidence,
        "explainability_controls": fidelity,
        "background_sensitivity": sensitivity,
        "public_benchmarks": benchmarks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Directory of public dataset copies")
    parser.add_argument("--download", action="store_true", help="Fetch missing public datasets and verify their checksums")
    parser.add_argument("--compare-shap", action="store_true",
                        help="Cross-check the synthetic background experiment with optional SHAP")
    parser.add_argument("--output", type=Path, default=Path("reports/experimental-validation.json"),
                        help="Destination for aggregate results")
    args = parser.parse_args()
    result = validate(args.data_dir, download=args.download, compare_shap=args.compare_shap)
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8", newline="\n")
    checks = result["fairness_reference_totals"]
    print(f"{checks['audits_compared']} audit comparisons passed "
          f"({checks['scalar_comparisons']} scalar checks and {checks['undefined_contract_checks']} undefined cases)")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
