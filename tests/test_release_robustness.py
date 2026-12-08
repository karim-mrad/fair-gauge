"""Release regressions for report rollback and missingness combined with cutoff equality."""

import pandas as pd
import pytest

from fair_gauge.audit import audit
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.reporting import exporter
from fair_gauge.workflows import audit_csv


def test_pdf_renderer_failure_keeps_prior_report_and_removes_partial_temp(tmp_path, monkeypatch):
    destination = tmp_path / "study.pdf"
    destination.write_bytes(b"previous report")
    result = audit(pd.DataFrame({"group": ["a", "b"], "chosen": [0, 1]}),
                   AuditConfig(["group"], prediction_column="chosen", negative_label=0), n_resamples=12)

    def fail_after_write(_result, stream, *, model_summary=None):
        stream.write(b"partial report")
        raise OSError("simulated render failure")

    monkeypatch.setattr(exporter, "_build_pdf", fail_after_write)
    with pytest.raises(OSError, match="simulated render failure"):
        exporter.export_pdf(result, destination)
    assert destination.read_bytes() == b"previous report"
    assert sorted(tmp_path.iterdir()) == [destination]


def test_cutoff_comparison_keeps_excluded_intersection_out_of_all_rules():
    frame = pd.DataFrame({
        "site": ["low", "mid", None, "last"],
        "branch": ["main", "main", "main", "satellite"],
        "truth": [0, 1, 1, 0],
        "p": [.3, .5, .8, .5],
    })
    config = AuditConfig(["site", "branch"], target_column="truth", score_column="p", score_scale="probability",
                         score_cutoff=.5, score_operator=">=", negative_label=0,
                         missing_data=MissingDataPolicy(missing_required="exclude"))
    run = audit_csv(frame, config, n_resamples=12)
    compare = run.compare_cutoffs([.5], operator=">")
    assert run.rows.index.tolist() == [1, 2, 4]
    assert compare.overall.rates["selection_rate"].numerator == 2
    strict = compare.threshold_results[0]
    assert strict.overall.row_count == 3 and strict.overall.rates["selection_rate"].numerator == 0
    assert len(strict.by_group) == 3
    assert next(rate for rate in strict.disparities if rate.metric == "equalized_odds_difference").value is None
