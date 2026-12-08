"""Read and write the desktop workspace settings and its local CSV reference."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SESSION_FORMAT = "fair-gauge-session"
_LEGACY_SESSION_FORMAT = "offline-fairness-audit-session"
SESSION_VERSION = 1
SESSION_EXTENSION = ".fair-gauge-session.json"
SESSION_FILE_TYPES = (
    ("FairGauge sessions", (f"*{SESSION_EXTENSION}", "*.fairness-session.json")),
    ("JSON files", "*.json"),
)


@dataclass(frozen=True)
class Session:
    csv_path: Path
    settings: dict[str, str]
    step: int
    advanced: bool
    validated: bool
    results: dict | None


def save_session(path: Path, session: Session) -> None:
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a name ending in .json for the session file.")
    csv_path = session.csv_path.resolve()
    if path.resolve() == csv_path:
        raise ValueError("Choose a separate location for the session file.")
    try:
        reference = os.path.relpath(csv_path, path.resolve().parent)
    except ValueError:  # Windows paths on different drives have no relative path.
        reference = str(csv_path)
    document = {
        "format": SESSION_FORMAT,
        "version": SESSION_VERSION,
        "csv": reference,
        "settings": session.settings,
        "step": session.step,
        "advanced": session.advanced,
        "validated": session.validated,
        "results": session.results,
    }
    content = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_session(path: Path) -> Session:
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, RecursionError, ValueError) as error:
        raise ValueError("Choose a readable FairGauge session JSON file.") from error
    if not isinstance(document, dict) or document.get("format") not in (SESSION_FORMAT, _LEGACY_SESSION_FORMAT):
        raise ValueError("Choose a saved FairGauge session file.")
    if type(document.get("version")) is not int or document["version"] != SESSION_VERSION:
        raise ValueError("This session version is unsupported by this app.")

    reference, settings, step = (document.get(key) for key in ("csv", "settings", "step"))
    advanced, validated, results = (document.get(key) for key in ("advanced", "validated", "results"))
    if (not isinstance(reference, str) or not reference.strip() or "\0" in reference
            or not isinstance(settings, dict) or any(not isinstance(value, str) for value in settings.values())
            or type(step) is not int or not 0 <= step <= 3
            or type(advanced) is not bool or type(validated) is not bool
            or (results is not None and not isinstance(results, dict))):
        raise ValueError("The session is missing required settings or contains invalid values.")
    return Session(path.resolve().parent / reference, settings, step, advanced, validated, results)
