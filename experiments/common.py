"""Shared helpers for the experiment and case-study scripts."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

PACKAGES = (
    "fair-gauge", "numpy", "pandas", "scipy", "scikit-learn", "fairlearn", "statsmodels", "skops",
    "matplotlib", "reportlab", "joblib", "threadpoolctl", "pypdf",
)


def digest(path):
    """Return the SHA-256 of a file."""
    return sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    """Return the SHA-256 of a JSON value written in a fixed key order."""
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def save_json(path, value):
    """Write JSON through a temporary file so a failed write keeps the old file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
        pending = Path(stream.name)
        stream.write(contents)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def software_versions():
    """Record Python, the operating system and the versions of the main packages."""
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def fetch(url, timeout=60):
    """Download a URL with certificate checks on.

    Some Windows certificate stores hold an expired certificate that makes Python reject valid sites. If that
    happens, retry with the certifi bundle when it is installed. Callers still check the SHA-256 of the result.
    """
    import ssl
    from urllib.error import URLError
    from urllib.request import urlopen

    try:
        with urlopen(url, timeout=timeout) as response:
            return response.read()
    except URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        try:
            import certifi
        except ImportError:
            raise RuntimeError(
                f"Python could not verify the certificate of {url} ({error.reason.verify_message}). "
                "Run 'pip install certifi' and try again, or download the file yourself into the data folder."
            ) from error
        with urlopen(url, timeout=timeout, context=ssl.create_default_context(cafile=certifi.where())) as response:
            return response.read()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], encoding="utf-8",
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def receipt(out, *, sources, command):
    """Write a manifest with the code commit, environment, command, sources and output hashes."""
    out = Path(out)
    cwd = Path.cwd()
    save_json(out / "reproducibility-manifest.json", {
        "schema_version": 1, "code_commit_at_execution": git_commit(),
        "environment": software_versions(), "command": command,
        "sources": {(file.resolve().relative_to(cwd) if file.resolve().is_relative_to(cwd) else file.resolve())
                    .as_posix(): digest(file) for file in sorted(sources)},
        "outputs": {file.relative_to(out).as_posix(): {"bytes": file.stat().st_size, "sha256": digest(file)}
                    for file in sorted(out.rglob("*"))
                    if file.is_file() and file.name != "reproducibility-manifest.json"},
    })
