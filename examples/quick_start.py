"""Quick start: audit the synthetic equipment maintenance example with the Python API.

Run from the repository root:
    python examples/quick_start.py
"""

from pathlib import Path

from fair_gauge.config import AuditConfig
from fair_gauge.io.loader import load_csv
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.workflows import audit_csv

EXAMPLE = Path(__file__).with_name("equipment-maintenance.csv")


def main(output=Path("reports")):
    data = load_csv(EXAMPLE)
    config = AuditConfig(
        sensitive_columns=["depot"],
        target_column="technician_finding",
        positive_label="service",
        negative_label="clear",
        score_column="maintenance_score",
        score_scale="probability",
        score_operator=">=",
        score_cutoff=0.60,
    )
    run = audit_csv(data, config)
    result = run.compare_cutoffs([0.80], operator=">=")

    output.mkdir(exist_ok=True)
    export_pdf(result, output / "equipment-audit.pdf")
    export_json(result, output / "equipment-audit.json")

    baseline = result.overall.rates["selection_rate"].numerator
    alternative = result.threshold_results[0].overall.rates["selection_rate"].numerator
    print(f"Cutoff 0.60 flags {baseline} of {result.overall.row_count} machines; cutoff 0.80 flags {alternative}.")
    for group in result.by_group:
        rate = group.rates["selection_rate"]
        print(f"  {group.group_values['depot']}: selection rate {rate.value:.1%} "
              f"(95% CI {rate.interval.lower:.1%} to {rate.interval.upper:.1%})")
    print(f"Reports written to {output.resolve()}")


if __name__ == "__main__":
    main()
