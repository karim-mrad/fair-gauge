"""Check model file rejection before trusting and scoring its predictions."""

import warnings

import pandas as pd
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from skops import io

from fair_gauge.io.model_loader import inspect_model, load_trusted_model


@pytest.mark.parametrize("create_file", [False, True], ids=["missing", "corrupt"])
def test_model_inspection_names_the_unreadable_artifact(tmp_path, create_file):
    path = tmp_path / "unreadable.skops"
    if create_file:
        path.write_bytes(b"this is not a skops archive")
    with pytest.raises(ValueError, match=r"Could not inspect unreadable\.skops"):
        inspect_model(path)


@pytest.mark.parametrize("types", ["sklearn.tree._tree.Tree", (5,)])
def test_model_loading_requires_an_explicit_list_of_type_names(tmp_path, types):
    with pytest.raises(ValueError, match="individually reviewed skops type names"):
        load_trusted_model(tmp_path / "model.skops", trusted_types=types)


def test_version_mismatch_becomes_an_actionable_import_error(tmp_path, monkeypatch):
    path = tmp_path / "model.skops"
    model = LogisticRegression().fit(pd.DataFrame({"amount": [0.1, 0.9]}), [0, 1])
    io.dump(model, path)

    def load_other_version(data, *, trusted):
        warnings.warn(InconsistentVersionWarning(
            estimator_name="LogisticRegression", current_sklearn_version="new", original_sklearn_version="old",
        ))

    monkeypatch.setattr(io, "loads", load_other_version)
    with pytest.raises(ValueError, match="same scikit-learn version that saved the model"):
        load_trusted_model(path)
