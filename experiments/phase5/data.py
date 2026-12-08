"""Reconstruct only the eligible Phase 4 discovery records from pinned sources."""

import hashlib
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.freeze_compas_baselines import SNAPSHOT, digest, read_json
from experiments.phase4.data import (
    AUDIT, CATEGORICAL, _read_development, _temporal_development, development_membership, verify_baselines,
)
from experiments.phase4.study import TARGET

from .design import SEED


def verify_integrity(research, phase4):
    archive = verify_baselines(research)
    manifest = read_json(phase4 / "reproducibility-manifest.json")
    for relative, recorded in manifest["outputs"].items():
        if digest(phase4 / relative) != recorded["sha256"]:
            raise ValueError(f"Phase 4 output differs from its manifest at {relative}.")
    for relative, expected in manifest["research_source_sha256"].items():
        if digest(Path(relative)) != expected:
            raise ValueError(f"Phase 4 source differs from its manifest at {relative}.")
    return {
        "frozen_baselines": archive,
        "phase4_manifest_sha256": digest(phase4 / "reproducibility-manifest.json"),
        "phase4_verified_outputs": len(manifest["outputs"]),
        "phase4_verified_sources": len(manifest["research_source_sha256"]),
    }


def load_eligible(research, phase4, verified):
    split = read_json(phase4 / "split.json")
    eligible = set(split["search_folds"])
    excluded = set(split["development_confirmation"])
    manifest = verified["frozen_baselines"]
    snapshot = research / "artifacts" / SNAPSHOT
    development, archived = development_membership(snapshot, manifest["training_rows"])
    if eligible & excluded or eligible | excluded != set(development) or archived != manifest["archived_test_rows"]:
        raise ValueError("Phase 4 membership did not partition the frozen development split.")
    source = research / "data" / "raw" / "compas-scores-two-years.csv"
    database = research / "data" / "raw" / "propublica-compas-history.db"
    folder = manifest["baselines"]["timing_and_custody"]["source_directory"]
    builder = research / "artifacts" / folder / "build-timing-from-propublica.py"
    phase4_data = read_json(phase4 / "protocol.json")["data"]
    source_hashes = {name: digest(path) for name, path in (
        ("source_csv_sha256", source), ("historical_database_sha256", database), ("timing_builder_sha256", builder),
    )}
    if any(phase4_data[name] != value for name, value in source_hashes.items()):
        raise ValueError("The eligible raw inputs differ from Phase 4.")
    build = runpy.run_path(str(builder), run_name="phase5_timing_helpers")
    records, inputs, repeated = _read_development(source, source_hashes["source_csv_sha256"], eligible, build["day"])
    temporal, counts = _temporal_development(database, records, build)
    data = inputs.join(temporal, validate="one_to_one").sort_index()
    data.index.name = "case_id"
    data[list(CATEGORICAL)] = data[list(CATEGORICAL)].astype(object).where(data[list(CATEGORICAL)].notna(), np.nan)
    if set(data.index) != eligible or set(data[TARGET]) != {0, 1} or data[list(AUDIT)].isna().any().any():
        raise ValueError("Phase 5 requires aligned eligible labels, groups and inputs.")
    return data, {
        **source_hashes, "phase4_split_sha256": digest(phase4 / "split.json"),
        "eligible_rows": len(data), "excluded_previously_evaluated_rows": len(excluded),
        "archived_rows_excluded": archived, "repeated_exact_person_keys": repeated,
        "verified_history_counts": counts, "temporal_rule": phase4_data["temporal_rule"],
        "prediction_time_limit": phase4_data["prediction_time_limit"],
    }


def assign_folds(data, count, seed=SEED):
    result = np.empty(len(data), dtype=int)
    for number, (_, validation) in enumerate(StratifiedKFold(count, shuffle=True, random_state=seed)
                                              .split(np.zeros(len(data)), data[TARGET])):
        result[validation] = number
    return result


def git_state():
    def git(*args):
        return subprocess.check_output(["git", *args], encoding="utf-8").strip()
    return {
        "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "worktrees": git("worktree", "list").splitlines(), "status": git("status", "--short").splitlines(),
        "tracked_diff_sha256": hashlib.sha256(git("diff", "--binary").encode()).hexdigest(),
    }
