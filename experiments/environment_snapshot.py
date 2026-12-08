"""Save a snapshot of the Python environment, so others can see what a result was produced with.

Run from the repository root:
    python -m experiments.environment_snapshot
    python -m experiments.environment_snapshot --output reports/environment

It writes two files:
    environment.json   Python, operating system, processor, Git commit and main package versions
    pip-freeze.txt     every installed package with its exact version (output of pip freeze)
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys

from experiments.common import git_commit, save_json, software_versions


def snapshot(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (output / "pip-freeze.txt").write_text(freeze.stdout, encoding="utf-8", newline="\n")
    save_json(output / "environment.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git_commit(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        **software_versions(),
    })
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("reports/environment"))
    args = parser.parse_args(argv)
    folder = snapshot(args.output)
    print(f"Wrote {folder / 'environment.json'} and {folder / 'pip-freeze.txt'}")


if __name__ == "__main__":
    main()
