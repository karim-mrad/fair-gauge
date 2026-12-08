"""Smoke-test the installed wheel with the synthetic demo and blocked networking."""

import argparse
from dataclasses import replace
from importlib.metadata import distribution
import importlib.util
import json
from pathlib import Path
import platform
import runpy
import socket
import sys
from unittest.mock import patch
from zipfile import ZipFile


def check(example, out):
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use an isolated virtual environment for the installed-wheel check.")
    spec = importlib.util.find_spec("fair_gauge")
    dist = distribution("fair-gauge")
    package = Path(dist.locate_file("fair_gauge")).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()) or not any(
        Path(part).resolve() == package for part in spec.submodule_search_locations
    ):
        raise RuntimeError("The smoke check must exercise the installed wheel.")

    denied = []
    def deny(*args, **kwargs):
        denied.append(True)
        raise RuntimeError("Network call during the offline audit smoke test.")

    with (patch.object(socket.socket, "connect", deny),
          patch.object(socket.socket, "connect_ex", deny),
          patch.object(socket.socket, "sendto", deny),
          patch.object(socket, "getaddrinfo", deny),
          patch.object(socket, "create_connection", deny)):
        import tkinter
        from pypdf import PdfReader
        from skops.io import dump
        from fair_gauge.config import AuditConfig
        from fair_gauge.io.loader import load_csv
        from fair_gauge.io.model_loader import inspect_model
        from fair_gauge.reporting.exporter import export_charts, export_json, export_pdf
        from fair_gauge.workflows import audit_csv, import_and_audit, train_and_audit

        frame = load_csv(example)
        cfg = AuditConfig(
            ["depot"], target_column="technician_finding", score_column="maintenance_score",
            positive_label="service", negative_label="clear", score_scale="probability",
            score_cutoff=.60, score_operator=">=",
        )
        assigned = audit_csv(frame, cfg, n_resamples=20)
        if len(assigned.rows) != 12 or assigned.explain_model().ranked_features:
            raise ValueError("The score-only demo did not preserve rows and evidence limits.")
        cutoffs = assigned.compare_cutoffs([.35, .75], operator=">=")
        destination = out / "audit"
        destination.mkdir(parents=True, exist_ok=True)
        export_pdf(cutoffs, destination / "equipment.pdf")
        export_json(cutoffs, destination / "equipment.json")
        export_charts(cutoffs, destination / "equipment-charts.zip")
        payload = json.loads((destination / "equipment.json").read_text(encoding="utf-8"))
        if payload["overall"]["row_count"] != len(frame) or len(payload["threshold_results"]) != 2:
            raise ValueError("The installed exports did not reflect the audit and cutoffs.")

        trained_cfg = replace(cfg, score_column=None, score_cutoff=None, score_operator=None,
                              feature_columns=["maintenance_score"])
        trained = train_and_audit(frame, trained_cfg, algorithm="Logistic Regression",
                                 feature_types={"maintenance_score": "numeric"}, cutoff=.5, n_resamples=20)
        artifact = destination / "synthetic-demo.skops"
        dump(trained.model._estimator, artifact)
        expected, kinds = inspect_model(artifact)
        if set(kinds) - {"numpy.dtype"}:
            raise ValueError("Unexpected types inside the synthetic demo artifact.")
        imported = import_and_audit(frame, trained_cfg, path=artifact, expected_digest=expected, trusted_types=kinds,
                                    feature_types={"maintenance_score": "numeric"}, cutoff=.5, n_resamples=20)
        explanation = imported.explain(imported.rows.index[0])
        if explanation.level != "verified_feature_effects" or imported.explain_model(max_cases=3).explained_rows != 3:
            raise ValueError("The installed explanation paths failed fitted-model replay.")

        launches = []
        def check_window(window, *args, **kwargs):
            window.update_idletasks()
            window.update()
            launches.append({"title": window.title(), "native_tk_window": bool(window.winfo_exists())})
        with patch.object(tkinter.Tk, "mainloop", check_window):
            runpy.run_module("fair_gauge.gui.app", run_name="__main__")
        if not launches or not launches[0]["native_tk_window"] or denied:
            raise RuntimeError("The native launcher or blocked-network audit did not complete.")

        with ZipFile(destination / "equipment-charts.zip") as charts:
            return {
                "installed_version": dist.version, "python": platform.python_version(),
                "platform": platform.platform(), "wheel_site_packages": str(package),
                "launch": launches[0], "network_calls_attempted": len(denied),
                "csv_rows": len(assigned.rows), "training_holdout_rows": len(trained.rows),
                "trusted_import_rows": len(imported.rows), "checked_explanation_level": explanation.level,
                "reviewed_local_model_types": list(kinds),
                "pdf_pages": len(PdfReader(destination / "equipment.pdf").pages), "png_charts": len(charts.namelist()),
                "selected_cutoffs": [.35, .75],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.example, args.output)
    (args.output / "installed-smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
