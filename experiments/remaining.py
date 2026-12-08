"""Retained-evidence checks and receipts for the final research phases."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import subprocess

from experiments.freeze_compas_baselines import digest, read_json
from experiments.phase2.common import save_json
from experiments.phase5.data import verify_integrity


def verify_prior(root=Path("../pds project"), reports=Path("reports")):
    phase4, phase5 = reports / "phase4-development-v1", reports / "phase5-development-v1"
    proof = verify_integrity(root, phase4)
    manifest = read_json(phase5 / "reproducibility-manifest.json")
    for name, record in manifest["outputs"].items():
        if digest(phase5 / name) != record["sha256"]:
            raise ValueError(f"Phase 5 output differs at {name}.")
    for name, expected in manifest["sources"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Phase 5 source differs at {name}.")
    return {
        **proof, "phase5_verified_outputs": len(manifest["outputs"]),
        "phase5_manifest_sha256": digest(phase5 / "reproducibility-manifest.json"),
    }


def software_versions():
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "fairlearn", "skops", "matplotlib", "statsmodels",
                    "reportlab", "pypdf", "threadpoolctl", "joblib", "fair-gauge"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def receipt(out, *, sources, prior, command):
    cwd = Path.cwd()
    save_json(out / "reproducibility-manifest.json", {
        "schema_version": 1, "code_commit_at_execution": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], encoding="utf-8").strip(),
        "environment": software_versions(), "command": command,
        "earlier_artifacts_verified": prior,
        "sources": {file.resolve().relative_to(cwd).as_posix(): digest(file) for file in sorted(sources)},
        "outputs": {file.relative_to(out).as_posix(): {"bytes": file.stat().st_size, "sha256": digest(file)}
                    for file in sorted(out.rglob("*")) if file.is_file() and file.name != "reproducibility-manifest.json"},
    })
