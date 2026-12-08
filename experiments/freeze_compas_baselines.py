"""Freeze existing COMPAS experiments into a read-only local snapshot."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import stat
from tempfile import TemporaryDirectory

SNAPSHOT = "compas-baselines-v1"
ORIGINAL_FILES = (
    "predictor.joblib", "evaluation.json", "model_metadata.json",
    "split_manifest.csv", "heldout_predictions.csv", "evidence.json",
)
TIMING_FILES = (
    "compas-timing-candidate.skops", "timing-evaluation.local.csv",
    "accuracy-summary.json", "candidate-import-check.json", "timing-db-source-summary.json",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(snapshot, manifest):
    manifest_path = snapshot / "manifest.json"
    if read_json(manifest_path) != manifest:
        raise ValueError("The local snapshot manifest differs from the recorded manifest.")
    if manifest_path.stat().st_mode & stat.S_IWRITE:
        raise ValueError("The local snapshot manifest is writable.")
    for model in manifest["baselines"].values():
        for relative, expected in model["files_sha256"].items():
            path = snapshot / relative
            if digest(path) != expected:
                raise ValueError(f"Frozen baseline digest changed for {relative}")
            if path.stat().st_mode & stat.S_IWRITE:
                raise ValueError(f"Frozen baseline file is writable at {relative}")


def freeze(research_root):
    artifacts = research_root / "artifacts"
    snapshot = artifacts / SNAPSHOT
    if snapshot.exists():
        manifest = read_json(snapshot / "manifest.json")
        verify(snapshot, manifest)
        return manifest

    original = artifacts / "compas-phase1"
    timing = artifacts / "compas-timing-cfc2ee15"
    evidence = read_json(timing / "candidate-import-check.json")
    original_evaluation = read_json(original / "evaluation.json")
    timing_evaluation = read_json(timing / "accuracy-summary.json")["timing_candidate_archived_test"]
    if digest(timing / TIMING_FILES[0]) != evidence["artifact_sha256"]:
        raise ValueError("Timing candidate differs from the previously verified artifact")
    if digest(timing / TIMING_FILES[1]) != evidence["evaluation_csv_sha256"]:
        raise ValueError("Timing evaluation rows differ from the previously verified file")
    with (original / "heldout_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    correct = sum(row["two_year_recid"] == row["predicted_class"] for row in rows)
    if len(rows) != 1235 or correct != 843 or original_evaluation["metrics"]["accuracy"] != correct / len(rows):
        raise ValueError("Original baseline evaluation differs from its archived record")
    if timing_evaluation["correct"] != evidence["correct"] or evidence["correct"] != 865:
        raise ValueError("Timing candidate evaluation differs from its verified result")

    manifest = {
        "schema_version": 1,
        "snapshot": SNAPSHOT,
        "cohort": "Screened ProPublica Broward COMPAS records",
        "target": "two_year_recid",
        "training_rows": 4937,
        "archived_test_rows": 1235,
        "baselines": {
            "original": {"source_directory": "compas-phase1", "test_correct": correct,
                         "test_accuracy": correct / len(rows), "cutoff": original_evaluation["threshold"]},
            "timing_and_custody": {"source_directory": "compas-timing-cfc2ee15", "test_correct": evidence["correct"],
                                   "test_accuracy": evidence["accuracy"], "cutoff": evidence["cutoff"]},
        },
    }

    with TemporaryDirectory(prefix=".compas-freeze-", dir=artifacts) as staging:
        staged = Path(staging) / SNAPSHOT
        staged.mkdir()
        for name, source, names in (
            ("original", original, ORIGINAL_FILES), ("timing_and_custody", timing, TIMING_FILES),
        ):
            target = staged / name
            target.mkdir()
            hashes = {}
            for filename in names:
                before = digest(source / filename)
                copied = target / filename
                copyfile(source / filename, copied)
                if digest(copied) != before or digest(source / filename) != before:
                    raise ValueError(f"Baseline source changed during copy for {filename}")
                hashes[f"{name}/{filename}"] = before
            manifest["baselines"][name]["files_sha256"] = hashes
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        for path in staged.rglob("*"):
            if path.is_file():
                path.chmod(stat.S_IREAD)
        verify(staged, manifest)
        staged.rename(snapshot)
    verify(snapshot, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    manifest = freeze(args.research_root)
    if args.manifest_output:
        result = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        output = args.manifest_output
        if output.exists() and output.read_text(encoding="utf-8") != result:
            raise ValueError(f"Recorded baseline manifest differs at {output}")
        output.write_text(result, encoding="utf-8", newline="\n")
    for name, model in manifest["baselines"].items():
        print(f"{name} {model['test_correct']}/{manifest['archived_test_rows']} "
              f"({model['test_accuracy']:.2%}), {len(model['files_sha256'])} files verified")


if __name__ == "__main__":
    main()
