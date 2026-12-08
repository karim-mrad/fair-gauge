"""Read the frozen development membership and reconstruct time-checked inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import date
from hashlib import sha256
from pathlib import Path
import runpy
import sqlite3

import numpy as np
import pandas as pd

from experiments.freeze_compas_baselines import SNAPSHOT, digest, read_json, verify


BASE = ("age_at_screening", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count", "c_charge_degree")
AUDIT = ("race", "sex", "two_year_recid")
CATEGORICAL = ("c_charge_degree", "screening_custody")


def verify_baselines(research_root: Path) -> dict:
    """Check immutable copies and the bytes of the source experiments."""
    manifest = read_json(Path(__file__).parents[1] / "compas_baselines.json")
    snapshot = research_root / "artifacts" / SNAPSHOT
    verify(snapshot, manifest)
    for model in manifest["baselines"].values():
        original = research_root / "artifacts" / model["source_directory"]
        for relative, fingerprint in model["files_sha256"].items():
            path = original / Path(relative).name
            if digest(path) != fingerprint:
                raise ValueError(f"The source experiment changed at {path.name}.")
    return manifest


def development_membership(snapshot: Path, expected: int) -> tuple[list[str], int]:
    with (snapshot / "original" / "split_manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["partition"] for row in rows)
    if (len({row["case_id"] for row in rows}) != len(rows)
            or set(counts) != {"train", "test"} or counts["train"] != expected):
        raise ValueError("The frozen development membership was inconsistent.")
    return [row["case_id"] for row in rows if row["partition"] == "train"], counts["test"]


def _read_development(source: Path, file_hash: str, allowed: set[str], day) -> tuple[dict, pd.DataFrame, int]:
    records, values, people = {}, {}, set()
    repeated_keys = 0
    with source.open(newline="", encoding="utf-8-sig") as stream:
        table = csv.reader(stream)
        header = next(table)
        index = {name: header.index(name) for name in
                 ("id", "dob", "first", "last", "compas_screening_date", "c_offense_date",
                  "c_arrest_date", "decile_score", *BASE[1:], *AUDIT)}
        all_priors = [column for column, name in enumerate(header) if name == "priors_count"]
        for row in table:
            source_id = row[index["id"]]
            case_id = "case-" + sha256(f"{file_hash}:{source_id}".encode()).hexdigest()[:20]
            if case_id not in allowed:
                continue
            if case_id in values or len({row[column] for column in all_priors}) != 1:
                raise ValueError("A selected case had a duplicate ID or inconsistent prior counts.")
            fields = {name: row[column] for name, column in index.items()}
            birth = date.fromisoformat(fields["dob"][:10])
            screen = date.fromisoformat(fields["compas_screening_date"][:10])
            identity = (fields["first"].casefold().strip(), fields["last"].casefold().strip(), birth)
            repeated_keys += identity in people
            people.add(identity)
            values[case_id] = {
                "age_at_screening": screen.year - birth.year -
                ((screen.month, screen.day) < (birth.month, birth.day)),
                **{name: int(fields[name]) for name in BASE[1:5]},
                "c_charge_degree": fields["c_charge_degree"],
                "race": fields["race"],
                "sex": fields["sex"],
                "two_year_recid": int(fields["two_year_recid"]),
            }
            cutoff = min([day(fields["compas_screening_date"])] +
                         [day(fields[name]) for name in ("c_offense_date", "c_arrest_date") if fields[name]])
            records[int(source_id)] = (case_id, day(fields["compas_screening_date"]), cutoff, int(fields["decile_score"]))
    if set(values) != allowed or len(records) != len(allowed):
        raise ValueError("Some development assessments could not be aligned to the source.")
    if repeated_keys:
        raise ValueError("Repeated development identities require a person-grouped split.")
    return records, pd.DataFrame.from_dict(values, orient="index"), repeated_keys


def _temporal_development(db: Path, records: dict, build: dict) -> tuple[pd.DataFrame, dict]:
    day = build["day"]
    custody = defaultdict(set)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        observed = {
            person: (day(screen), int(score))
            for person, screen, score in connection.execute(
                "SELECT id, compas_screening_date, decile_score FROM people"
            ) if person in records
        }
        if observed != {person: (record[1], record[3]) for person, record in records.items()}:
            raise ValueError("Historical records disagreed with their archived screening identity.")
        for person, screen, score, value in connection.execute(
            "SELECT person_id, screening_date, decile_score, custody_status FROM compas "
            "WHERE type_of_assessment='Risk of Recidivism'"
        ):
            if person in records and screen and score is not None and value:
                if (day(screen), int(score)) == observed[person]:
                    custody[person].add(value)
        arrests, charges, jail, prison = build["read_past_events"](connection, records)

    temporal = {}
    totals = Counter()
    for person, (case, _, cutoff, _) in records.items():
        point_history = (arrests[person], charges[person])
        stays = (jail[person], prison[person])
        if any(timestamp >= cutoff for events in point_history for timestamp in events):
            raise ValueError("A retained arrest or offense crossed the pre-index date.")
        if any(not start <= end < cutoff for spans in stays for start, end in spans):
            raise ValueError("A retained custody spell was incomplete at the cutoff.")
        totals.update({
            "arrest_days": len(point_history[0]), "filed_charge_days": len(point_history[1]),
            "completed_jail_spans": len(stays[0]), "completed_prison_spans": len(stays[1]),
            "unambiguous_screening_custody": int(len(custody[person]) == 1),
        })
        temporal[case] = {
            **build["history"](*point_history, *stays, cutoff),
            "screening_custody": next(iter(custody[person])) if len(custody[person]) == 1 else None,
        }
    return pd.DataFrame.from_dict(temporal, orient="index"), dict(totals)


def load_development(research_root: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    artifacts = research_root / "artifacts"
    snapshot = artifacts / SNAPSHOT
    ids, archived_rows = development_membership(snapshot, manifest["training_rows"])
    if archived_rows != manifest["archived_test_rows"]:
        raise ValueError("The archived holdout size differs from its manifest.")
    source = research_root / "data" / "raw" / "compas-scores-two-years.csv"
    db = research_root / "data" / "raw" / "propublica-compas-history.db"
    source_hash, db_hash = digest(source), digest(db)
    original_metadata = read_json(snapshot / "original" / "model_metadata.json")
    temporal_source = read_json(snapshot / "timing_and_custody" / "timing-db-source-summary.json")
    if source_hash != original_metadata["dataset"]["sha256"] or db_hash != temporal_source["database_sha256"]:
        raise ValueError("The source CSV or historical database differs from the frozen provenance.")

    timing_folder = artifacts / manifest["baselines"]["timing_and_custody"]["source_directory"]
    builder = timing_folder / "build-timing-from-propublica.py"
    build = runpy.run_path(str(builder), run_name="phase4_timing_helpers")
    records, rows, repeat_ids = _read_development(source, source_hash, set(ids), build["day"])
    temporal, events = _temporal_development(db, records, build)
    previous_path = timing_folder / "timing-db-features.local.csv"
    # Compare only development features to the previous build. The CSV has no outcomes.
    with previous_path.open(newline="", encoding="utf-8-sig") as stream:
        previous = pd.DataFrame(row for row in csv.DictReader(stream) if row["case_id"] in rows.index)
    previous = previous.set_index("case_id").reindex(ids)
    for column in temporal.columns:
        latest = temporal.loc[ids, column]
        if column == "screening_custody":
            equal = latest.fillna("").eq(previous[column]).all()
        else:
            equal = np.allclose(latest.to_numpy(float), pd.to_numeric(previous[column], errors="coerce"),
                                equal_nan=True, rtol=0, atol=1e-10)
        if not equal:
            raise ValueError(f"The development temporal recreation disagreed for {column}.")
    data = rows.join(temporal, validate="one_to_one").loc[ids]
    data.index.name = "case_id"
    data[list(CATEGORICAL)] = data[list(CATEGORICAL)].astype(object).where(data[list(CATEGORICAL)].notna(), np.nan)
    if set(data["two_year_recid"]) != {0, 1} or data[list(AUDIT)].isna().any().any():
        raise ValueError("Selected development labels and audit groups must be complete.")
    evidence = {
        "source_csv_sha256": source_hash, "historical_database_sha256": db_hash,
        "timing_builder_sha256": digest(builder), "timing_feature_csv_sha256": digest(previous_path),
        "split_manifest_sha256": digest(snapshot / "original" / "split_manifest.csv"),
        "development_rows": len(data), "archived_rows_excluded": archived_rows,
        "repeated_exact_name_birth_keys": repeat_ids, "verified_history_counts": events,
        "temporal_columns": list(temporal.columns), "temporal_reconstruction": "all_development_values_match",
        "temporal_rule": temporal_source["date_rule"],
        "prediction_time_limit": "Screening custody is date-linked to the assessment. Intraday ordering is unavailable.",
    }
    return data, evidence
