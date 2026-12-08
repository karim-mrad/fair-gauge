"""Reproducible inputs, artifact writers, and integrity checks for the Phase 2 study."""

from collections.abc import Iterator
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import TextIOWrapper
import json
import os
from pathlib import Path
import platform
from subprocess import check_output
from tempfile import NamedTemporaryFile

import pandas as pd

from examples.dataset_independence import BANK_AGE_EDGES, BANK_FEATURE_TYPES, DATASETS, dataset_path
from experiments.benchmarks import RICE_AREA_EDGES, RICE_SHA256, load_rice
from experiments.freeze_compas_baselines import SNAPSHOT, digest, read_json, verify
from experiments.frozen_baselines import BASELINE_MANIFEST, COMPAS_RAW_SHA256, REVIEWED_TIMING_TYPES
from experiments.metric_validation import RESAMPLES, SEED, require
from fair_gauge.config import AuditConfig
from fair_gauge.io.loader import load_csv
from fair_gauge.workflows import import_and_audit

PROJECT = Path(__file__).resolve().parents[2]
BUDGETS = (32, 64, 128, 256, 512, 1024)
CUTOFF = 0.50
RESULTS = PROJECT / "experiments" / "results" / "phase2"


@dataclass(frozen=True)
class StudyDataset:
    name: str
    data: pd.DataFrame
    target: str
    positive: object
    negative: object
    features: dict[str, str]
    group_columns: tuple[str, ...]
    input_sha256: str
    benchmark_type: str
    group_bins: dict[str, list[int]] = field(default_factory=dict)
    preparation: dict = field(default_factory=dict)

    def config(self, seed):
        return AuditConfig(
            list(self.group_columns), target_column=self.target, positive_label=self.positive,
            negative_label=self.negative, feature_columns=list(self.features),
            sensitive_bins=self.group_bins, random_state=seed,
        )


def original_public_inputs(data_dir, download):
    bank = pd.read_csv(dataset_path("bank", data_dir, download), sep=";")
    rice = load_rice(data_dir, download)
    yield StudyDataset(
        "Bank Marketing", bank, "y", "yes", "no", BANK_FEATURE_TYPES, ("age",), DATASETS["bank"][1],
        "social grouping in a marketing dataset", {"age": BANK_AGE_EDGES},
        {"source_rows": len(bank), "source_file": "bank-full.csv"},
    )
    yield StudyDataset(
        "Rice", rice, "Class", "Cammeo", "Osmancik", {col: "numeric" for col in rice if col != "Class"},
        ("Area",), RICE_SHA256, "technical subgroup portability", {"Area": RICE_AREA_EDGES},
        {"source_rows": len(rice), "source_file": "rice-cammeo-and-osmancik.zip"},
    )


@contextmanager
def verified_snapshot(research_root):
    snapshot = research_root / "artifacts" / SNAPSHOT
    manifest = read_json(BASELINE_MANIFEST)
    source = research_root / "data" / "raw" / "compas-scores-two-years.csv"
    verify(snapshot, manifest)
    require(digest(source) == COMPAS_RAW_SHA256, "Pinned COMPAS source differs from the recorded source")
    try:
        yield snapshot, manifest
    finally:
        verify(snapshot, manifest)
        require(digest(source) == COMPAS_RAW_SHA256, "Pinned COMPAS source changed during replay")


def timing_run(snapshot, manifest):
    folder = snapshot / "timing_and_custody"
    specification = manifest["baselines"]["timing_and_custody"]
    data = load_csv(folder / "timing-evaluation.local.csv")
    path = folder / "compas-timing-candidate.skops"
    features = {col: "categorical" if col in {"c_charge_degree", "screening_custody"} else "numeric"
                for col in data if col not in {"race", "sex", "two_year_recid"}}
    run = import_and_audit(
        data, AuditConfig(["race", "sex"], target_column="two_year_recid", negative_label=0, random_state=SEED),
        path=path, trusted_types=REVIEWED_TIMING_TYPES, feature_types=features,
        expected_digest=specification["files_sha256"][f"timing_and_custody/{path.name}"],
        cutoff=specification["cutoff"], n_resamples=RESAMPLES,
    )
    require(len(run.rows) == manifest["archived_test_rows"]
            and int(run.rows["y_true"].eq(run.rows["y_pred"]).sum()) == specification["test_correct"],
            "Timing and custody model did not reproduce its archived correct count")
    return run


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
        pending = Path(stream.name)
        stream.write(contents)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def csv_table(path, columns) -> Iterator[csv.DictWriter]:
    """Write a complete table with a deterministic gzip header when compressed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as buffer:
        pending = Path(buffer.name)
    try:
        if path.suffix == ".gz":
            with pending.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as data:
                with TextIOWrapper(data, encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
                    writer.writeheader()
                    yield writer
        else:
            with pending.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                yield writer
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def input_versions():
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_processors": os.cpu_count(),
    }
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "fairlearn", "statsmodels", "joblib", "skops",
                 "aif360", "aequitas", "pypdf", "psutil", "matplotlib"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def release_identity():
    files = sorted(PROJECT.glob("src/**/*.py")) + sorted(PROJECT.glob("tests/**/*.py")) + [PROJECT / "pyproject.toml"]
    wheel_hashes = {file.name: digest(file) for file in sorted((PROJECT / "dist").glob("*.whl"))}
    return {
        "git_head": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
        "application_and_test_tree_sha256": fingerprint({file.relative_to(PROJECT).as_posix(): digest(file) for file in files}),
        "local_wheel_hashes": wheel_hashes,
    }
