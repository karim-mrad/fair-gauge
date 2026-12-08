"""Rerun the paper's case studies and compare the results with the recorded values.

Examples:
    python -m experiments.case_studies --download
    python -m experiments.case_studies --study equipment
"""

import argparse
from importlib import import_module
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

from experiments.common import read_json, receipt, save_json, software_versions

from . import SEED

STUDIES = {
    "equipment": ("equipment", "Case study 1: equipment maintenance (synthetic, ships with the repo)"),
    "public": ("public_data", "Case study 2: UCI Adult and Student Performance (downloaded)"),
    "compas": ("compas", "Case study 3: ProPublica COMPAS (downloaded)"),
}
EXPECTED = Path(__file__).with_name("expected")
TOLERANCE = 1e-9


def compare(actual, expected, path="", problems=None):
    """List every difference between two JSON values. Numbers match within a small tolerance."""
    problems = [] if problems is None else problems
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                problems.append(f"{path}/{key}: missing from this run")
            elif key not in expected:
                problems.append(f"{path}/{key}: not in the recorded results")
            else:
                compare(actual[key], expected[key], f"{path}/{key}", problems)
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            problems.append(f"{path}: {len(actual)} items, recorded {len(expected)}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f"{path}[{index}]", problems)
    elif (isinstance(expected, float) or isinstance(actual, float)) and not isinstance(expected, bool) \
            and isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not isclose(actual, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE):
            problems.append(f"{path}: {actual!r}, recorded {expected!r}")
    elif actual != expected:
        problems.append(f"{path}: {actual!r}, recorded {expected!r}")
    return problems


def _plain(value):
    """Round-trip through JSON so tuples, numpy numbers and keys compare like the recorded file."""
    import json
    return json.loads(json.dumps(value, default=lambda item: item.item() if hasattr(item, "item") else str(item)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", choices=("all", *STUDIES), default="all")
    parser.add_argument("--output", type=Path, default=Path("reports/case-studies"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"),
                        help="Where downloaded datasets are kept (default: data/raw).")
    parser.add_argument("--download", action="store_true", help="Download missing public datasets.")
    parser.add_argument("--overwrite", action="store_true", help="Replace results already in the output folder.")
    parser.add_argument("--record", action="store_true",
                        help="Save this run as the new recorded results (for maintainers).")
    args = parser.parse_args(argv)

    keys = list(STUDIES) if args.study == "all" else [args.study]
    for key in keys:
        folder = args.output / key
        if folder.exists() and any(folder.iterdir()) and not args.overwrite:
            parser.error(f"{folder} already has results. Choose another --output or add --overwrite.")

    failed = []
    for key in keys:
        module, title = STUDIES[key]
        print(f"\n{title}", flush=True)
        folder = args.output / key
        start = perf_counter()
        study = import_module(f"{__package__}.{module}")
        full, checked, info = study.run(folder, data_dir=args.data_dir, download=args.download)
        seconds = perf_counter() - start
        checked = _plain(checked)
        save_json(folder / "results.json", _plain({
            "seed": SEED, "results": full, "checked": checked,
            "machine_specific": {**_plain(info), "total_seconds": seconds},
            "environment": software_versions(),
        }))
        expected_path = EXPECTED / f"{key}.json"
        if args.record:
            save_json(expected_path, checked)
            print(f"  Recorded {expected_path}")
        elif not expected_path.exists():
            print(f"  No recorded results at {expected_path}; nothing to compare.")
        else:
            problems = compare(checked, read_json(expected_path))
            save_json(folder / "comparison.json", {"matches": not problems, "differences": problems})
            if problems:
                failed.append(key)
                print(f"  DIFFERENT from the recorded results ({len(problems)} values):")
                for line in problems[:20]:
                    print(f"    {line}")
            else:
                print("  Matches the recorded results.")
        receipt(folder, sources=sorted(Path(__file__).parent.glob("*.py")), command=["python", "-m", __package__,
                *(argv if argv is not None else sys.argv[1:])])
        print(f"  Finished in {seconds:.1f} s. Output: {folder}", flush=True)
    if failed:
        sys.exit(f"\nResults differ for: {', '.join(failed)}. See comparison.json in each folder.")


if __name__ == "__main__":
    main()
