"""Use a separate local interpreter for models saved with another scikit-learn version."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from weakref import finalize

import pandas as pd
import sklearn

from .core.attribution import AttributionLimits
from .explainability import CaseExplanation, DecisionTrace, _LocalBackground
from .io.validation import _native


def runtime_for(saved_version: str | None) -> Path | None:
    """Return the registered interpreter, or use the current process when it matches."""
    if saved_version is None or saved_version == sklearn.__version__:
        return None
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+|\.post[0-9]+|\.dev[0-9]+)?", saved_version):
        raise ValueError(f"The model records an unsupported scikit-learn version: {saved_version!r}.")
    runtime_root = os.environ.get("FAIR_GAUGE_MODEL_RUNTIMES")
    if runtime_root is None:
        # A packaged FairGauge.exe looks next to itself. A one-file build runs from a temporary folder.
        default = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(sys.prefix).parent
        runtime_root = os.environ.get("FAIRNESS_AUDIT_MODEL_RUNTIMES", default)
    root = Path(runtime_root)
    environment = root / f".venv-model-{saved_version}"
    interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        raise ValueError(
            f"This model was saved with scikit-learn {saved_version}. Install its model runtime at "
            f"{environment.absolute()}, then select the model again. This app uses scikit-learn {sklearn.__version__}."
        )
    # Preserve the virtual environment path even when its Python is a symlink.
    return interpreter.absolute()


def _stop(process: subprocess.Popen) -> None:
    with suppress(OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.kill()
        process.wait(timeout=2)
    for pipe in (process.stdin, process.stdout):
        with suppress(OSError):
            pipe.close()


class ModelWorker:
    """Keep one fitted provider in its original runtime for the lifetime of an audit."""

    def __init__(
        self, python: Path, version: str, path: Path, digest: str, trusted_types: tuple[str, ...],
        *, on_start: Callable[[ModelWorker], None] | None = None,
    ):
        source = str(Path(__file__).resolve().parents[1])
        command = [
            str(python), "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); from fair_gauge.model_worker import serve; serve()",
            source,
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise ValueError(f"Could not start the scikit-learn {version} model runtime at {python}.") from error
        self._cleanup = finalize(self, _stop, self._process)
        self._lock = Lock()
        self._version = version
        try:
            if on_start is not None:
                on_start(self)
            schema = self._request(
                "load", version=version, path=str(Path(path).absolute()), digest=digest, trusted_types=trusted_types,
            )
        except BaseException:
            self.close()
            raise
        self.feature_names_in_ = schema["features"]
        self.classes_ = schema["classes"]

    def close(self) -> None:
        """Stop the worker and release its pipes."""
        self._cleanup()

    def _request(self, action: str, **values):
        with self._lock:
            try:
                self._process.stdin.write(json.dumps({"action": action, **values}, allow_nan=False) + "\n")
                self._process.stdin.flush()
                line = self._process.stdout.readline()
                reply = json.loads(line)
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"The scikit-learn {self._version} model runtime did not finish. "
                    "Check that its dependencies are installed, then retry the audit."
                ) from error
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply["result"]

    def score(
        self, features: pd.DataFrame, kinds: dict[str, str], *,
        positive_label: object, cutoff: float | None, limits: AttributionLimits | None,
        background_size: int, background_seed: int,
    ) -> None:
        values = features.astype(object).where(features.notna(), None)
        reply = self._request(
            "score", columns=list(features.columns), case_ids=[_native(case) for case in features.index],
            rows=values.to_numpy().tolist(), kinds=kinds, positive_label=_native(positive_label), cutoff=cutoff,
            limits=None if limits is None else asdict(limits),
            background_size=background_size, background_seed=background_seed,
        )
        self.evaluation_rows = pd.DataFrame(reply["rows"], index=features.index)
        self.metadata = reply["metadata"]

    def _explain(
        self, prediction: DecisionTrace, *, case_id: object, source: dict | None,
        background: _LocalBackground | None = None,
    ) -> CaseExplanation:
        trace = asdict(prediction)
        trace["positive_label"] = _native(trace["positive_label"])
        reply = self._request(
            "explain", prediction=trace, case_id=_native(case_id), source=source,
            background=None if background is None else asdict(background),
        )
        if reply["decision_trace"] is not None:
            reply["decision_trace"] = DecisionTrace(**reply["decision_trace"])
        return CaseExplanation(**reply)
