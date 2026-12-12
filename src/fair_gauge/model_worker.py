"""Score and replay fitted models inside the selected runtime."""

from contextlib import redirect_stdout
from dataclasses import asdict
import json
import sys


def serve() -> None:
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        import numpy as np
        import pandas as pd
        import sklearn

        from .core.attribution import AttributionLimits
        from .explainability import DecisionTrace, _LocalBackground
        from .fitted_explainability import FittedModelExplainer
        from .io.model_loader import load_trusted_model
        from .io.validation import _native

        estimator = provider = None
        digest = None
        for line in sys.stdin:
            try:
                request = json.loads(line)
                action = request["action"]
                if action == "load":
                    if sklearn.__version__ != request["version"]:
                        raise ValueError(
                            f"The model needs scikit-learn {request['version']}, but its registered "
                            f"runtime has {sklearn.__version__}."
                        )
                    estimator, digest = load_trusted_model(
                        request["path"], trusted_types=request["trusted_types"], expected_digest=request["digest"],
                    )
                    result = {
                        "features": list(getattr(estimator, "feature_names_in_", ())),
                        "classes": [_native(label) for label in getattr(estimator, "classes_", ())],
                    }
                elif action == "score" and estimator is not None:
                    features = pd.DataFrame(request["rows"], columns=request["columns"], index=request["case_ids"])
                    for name, kind in request["kinds"].items():
                        column = features[name]
                        features[name] = (column.astype(float) if kind == "numeric" else
                                          column.astype(object).where(column.notna(), np.nan))
                    limits = request["limits"]
                    provider = FittedModelExplainer(
                        estimator, features, positive_label=request["positive_label"], cutoff=request["cutoff"],
                        limits=None if limits is None else AttributionLimits(**limits), _artifact_sha256=digest,
                        background_size=request["background_size"], background_seed=request["background_seed"],
                    )
                    result = {"rows": provider.evaluation_rows.to_dict("list"), "metadata": provider.metadata}
                elif action == "explain" and provider is not None:
                    background = request.get("background")
                    explanation = provider._explain(
                        DecisionTrace(**request["prediction"]), case_id=request["case_id"], source=request["source"],
                        background=None if background is None else _LocalBackground(
                            tuple(background["row_ids"]), background["group"],
                        ),
                    )
                    result = asdict(explanation)
                else:
                    raise ValueError("The model runtime received an action before its required setup.")
                response = json.dumps({"result": result}, allow_nan=False)
            except Exception as error:
                response = json.dumps({"error": str(error) or type(error).__name__})
            print(response, file=output, flush=True)
