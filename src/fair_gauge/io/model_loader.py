"""Inspect and load an explicitly trusted local scikit-learn artifact."""

from collections.abc import Collection
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import warnings
from zipfile import BadZipFile, ZipFile

from sklearn.exceptions import InconsistentVersionWarning
from skops import io


@dataclass(frozen=True)
class ModelInspection:
    digest: str
    extra_types: tuple[str, ...]
    sklearn_version: str | None


def _read_artifact(path: str | Path) -> tuple[bytes, tuple[str, ...]]:
    artifact = Path(path)
    if artifact.suffix.lower() != ".skops":
        raise ValueError("Import a .skops model file from a trusted source.")
    try:
        data = artifact.read_bytes()
        types = tuple(sorted(io.get_untrusted_types(data=data)))
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        raise ValueError(f"Could not inspect {artifact.name}. {error}") from error
    return data, types


def inspect_model(path: str | Path) -> tuple[str, tuple[str, ...]]:
    """Return the file digest and the extra types that need review."""
    data, types = _read_artifact(path)
    return sha256(data).hexdigest(), types


def inspect_model_details(path: str | Path, *, expected_digest: str | None = None) -> ModelInspection:
    """Read the versions stored in the skops schema without reconstructing the model."""
    data, types = _read_artifact(path)
    digest = sha256(data).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("The model file changed. Select it again before running the audit.")
    with ZipFile(BytesIO(data)) as archive:
        schema = json.loads(archive.read("schema.json"))
    versions = set()
    pending = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            version = node.get("_sklearn_version")
            if isinstance(version, dict) and version.get("__loader__") == "JsonNode":
                value = json.loads(version["content"])
                if isinstance(value, str):
                    versions.add(value)
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    if len(versions) > 1:
        raise ValueError(f"The model records different scikit-learn versions: {', '.join(sorted(versions))}.")
    return ModelInspection(digest, types, next(iter(versions), None))


def load_trusted_model(
    path: str | Path, *, trusted_types: Collection[str] = (), expected_digest: str | None = None,
):
    """Load an artifact after checking its digest and the individually approved types."""
    if isinstance(trusted_types, (str, bytes)) or any(not isinstance(name, str) for name in trusted_types):
        raise ValueError("Pass a collection of individually reviewed skops type names.")
    data, types = _read_artifact(path)
    digest = sha256(data).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("The model file changed. Select it again before running the audit.")
    review_required = sorted(set(types).difference(trusted_types))
    if review_required:
        raise ValueError(f"Review these .skops types before importing. {', '.join(review_required)}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            estimator = io.loads(data, trusted=list(types))
    except InconsistentVersionWarning as error:
        raise ValueError(
            "Use the same scikit-learn version that saved the model. "
            f"The model was saved with {error.original_sklearn_version} and this runtime uses "
            f"{error.current_sklearn_version}."
        ) from error
    return estimator, digest
