"""Exercise version discovery and the worker boundary used by desktop model imports."""

import os
from pathlib import Path
import sys

import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression
from skops.io import dump

from fair_gauge import workflows
from fair_gauge.config import AuditConfig, MissingDataPolicy
from fair_gauge.gui import engine_adapter
from fair_gauge.io.model_loader import inspect_model_details
from fair_gauge.model_runtime import ModelWorker, runtime_for


@pytest.mark.parametrize("variable", ["FAIR_GAUGE_MODEL_RUNTIMES", "FAIRNESS_AUDIT_MODEL_RUNTIMES"])
def test_model_inspection_finds_saved_version_and_missing_runtime(tmp_path, monkeypatch, variable):
    model = LogisticRegression().fit(pd.DataFrame({"amount": [1, 2]}), [0, 1])
    path = tmp_path / "fitted.skops"
    dump(model, path)
    assert inspect_model_details(path).sklearn_version == sklearn.__version__
    monkeypatch.delenv("FAIR_GAUGE_MODEL_RUNTIMES", raising=False)
    monkeypatch.setenv(variable, str(tmp_path))
    assert runtime_for(sklearn.__version__) is None
    with pytest.raises(ValueError, match=r"saved with scikit-learn 0\.1\.2"):
        runtime_for("0.1.2")

    environment = tmp_path / ".venv-model-0.1.2"
    interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    assert runtime_for("0.1.2") == interpreter


def test_desktop_can_score_and_explain_through_a_local_worker(tmp_path, monkeypatch):
    data_path = tmp_path / "evaluation.csv"
    data_path.write_text("region,outcome,amount\nA,0,1\n,1,2\nB,1,9\n", encoding="utf-8")
    model = LogisticRegression().fit(pd.DataFrame({"amount": [1, 2, 8, 9]}), [0, 0, 1, 1])
    path = tmp_path / "fitted.skops"
    dump(model, path)
    inspection = inspect_model_details(path)
    artifact = engine_adapter.ModelArtifact(path, inspection.digest, inspection.extra_types, inspection.sklearn_version)
    settings = engine_adapter.ModelSettings({}, .5, artifact=artifact)
    config = AuditConfig(
        ["region"], target_column="outcome", positive_label="1", negative_label="0",
        missing_data=MissingDataPolicy(missing_required="exclude"),
    )
    dataset = engine_adapter.open_and_profile(data_path)
    direct = engine_adapter.run_model_engine(dataset, config, settings)
    monkeypatch.setattr(workflows, "runtime_for", lambda _version: Path(sys.executable))
    started = []
    remote = engine_adapter.run_model_engine(dataset, config, settings, on_worker_start=started.append)
    worker = remote.audit.model
    try:
        assert isinstance(worker, ModelWorker)
        assert started == [worker]
        assert worker._process.pid != os.getpid()
        pd.testing.assert_frame_equal(remote.rows, direct.rows)
        assert remote.baseline.overall == direct.baseline.overall
        assert remote.baseline.disparities == direct.baseline.disparities
        provenance = remote.baseline.metadata["model_provenance"]
        assert provenance["artifact_sha256"] == inspection.digest
        assert provenance["scikit_learn_version"] == inspection.sklearn_version
        assert remote.rows.index.tolist() == [1, 3]
        case = remote.explain(3)
        assert case.technical_view["verification"] == "fitted_model_replayed"
        assert case.technical_view["decision_trace"]["rule_matches_prediction"]
        for options in ({"reference_rows": [1, 3]}, {"reference_group": {"region": "A"}}):
            actual = remote.explain(3, **options).technical_view["attribution"]
            expected = direct.explain(3, **options).technical_view["attribution"]
            assert actual["background"] == expected["background"]
            assert actual["baseline_probability"] == expected["baseline_probability"]
            assert actual["ranked_features"] == expected["ranked_features"]
        assert remote.audit.explain_model().explained_rows == 2
        with pytest.raises(ValueError, match="outside this audit"):
            remote.explain(2)
        report = remote.save_case(tmp_path / "case.json", 3, case)
        assert inspection.digest in report.read_text(encoding="utf-8")
    finally:
        remote.audit.close()
    assert worker._process.poll() is not None
