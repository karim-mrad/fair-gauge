# FairGauge

Audit binary classification decisions from a CSV, a model trained on your data, or a fitted model you import. The desktop app runs locally and exports PDF, JSON, and charts.

## Install on Windows

Use Python 3.11 or later with Tcl/Tk. Run these PowerShell commands from a checkout of the project. Installation downloads dependencies unless they are already available locally. You can disconnect for the audit once installation is complete.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
```

Use the version of Python you installed in the first command, such as `py -3.11`. Install development dependencies to run the tests. The desktop checks require an available display.

```powershell
.\.venv\Scripts\python.exe -m pip install ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Run the desktop

```powershell
.\.venv\Scripts\python.exe -m fair_gauge.gui.app
```

Open a CSV, choose a prediction source, and map the observed outcome (if available) and sensitive columns.

- **Use existing predictions** accepts a prediction column, a score column with an explicit cutoff rule, or both.
- **Train a model** fits a Logistic Regression, Decision Tree or Random Forest. Choose model inputs in **Features…** and set the held-out percentage. **Auto** infers each selected feature type from the training rows.
- **Import a trained model** scores the evaluation CSV with a trusted local `.skops` file. The app uses the model's fitted column names and order. Use **Features…** to correct numeric or categorical input types when needed.

Select **Run Audit** to see results. In **Case explanations**, choose a retained source row and select **Explain prediction**. For a verified fitted prediction, **Plain language** summarizes up to three feature effects, their directions, and how many percentage points they contribute relative to the reference. **Technical evidence** shows the full ranking and calculation details. Source row numbers start at 1 after the CSV header. Training cases are drawn from the holdout.

Open **Model explanation → Explain model** in the results of a trained or imported model to see which features had the largest effects across audit cases. The technical table ranks mean absolute case contributions and the plain-language view describes up to the three largest effects. Both show how many audit rows were selected and verified. Prediction-only CSVs show the available prediction summary and explain which model evidence is needed for a feature ranking.

Select **Disparities → Explain fairness metrics** for plain-language descriptions of the group rates, counts, gaps, and confidence intervals. Under **Review & run → Confidence and reliability → Show advanced settings**, you can enter a **Fairness review limit** in percentage points. The summary uses the confidence interval and minimum counts to report whether a gap exceeds the limit, falls within it, or remains inconclusive.

For runs with scores, open **Results → Compare cutoffs**. Enter values such as `0.4, 0.7`, choose the positive side of the cutoff, and select **Compare**. The table shows the main audit alongside the alternatives. Each alternative uses the original run's available scores and reports its row counts, overall and group rates, disparities, and warnings.

Open **Results → Export** to save a PDF report, the full audit as JSON, or a ZIP of PNG charts. Exports use the current audit and the latest successful cutoff comparison. The PDF includes a plain-language fairness summary for the selected group breakdown and the available global model explanation. The PDF lists exclusions by reason, and the JSON gives the source row IDs. Observed outcomes enable the confusion matrix. Multiple sensitive attributes produce intersection charts.

![Column mapping for the synthetic equipment audit](docs/desktop-setup.png)

![Group results for the synthetic equipment audit](docs/desktop-results.png)

## Run the example in Python

From the checkout, audit the included equipment maintenance CSV and export the same metrics as the desktop demo.

```python
from pathlib import Path

from fair_gauge.config import AuditConfig
from fair_gauge.io.loader import load_csv
from fair_gauge.reporting.exporter import export_json, export_pdf
from fair_gauge.workflows import audit_csv

data = load_csv("examples/equipment-maintenance.csv")
config = AuditConfig(
    sensitive_columns=["depot"],
    target_column="technician_finding",
    positive_label="service",
    negative_label="clear",
    score_column="maintenance_score",
    score_scale="probability",
    score_operator=">=",
    score_cutoff=0.60,
)
run = audit_csv(data, config)
result = run.compare_cutoffs([0.80], operator=">=")
output = Path("reports")
output.mkdir(exist_ok=True)
export_pdf(result, output / "equipment-audit.pdf")
export_json(result, output / "equipment-audit.json")
```

The baseline predicts service on 6 of 12 rows. The alternative predicts service on 3. Follow the same example in the desktop and compare both exports with the recorded values. [Desktop demo and release verification](docs/phase8-release-candidate.md)

## Read and reproduce an audit

The release guide covers installation, model trust, offline execution, and the verified Windows environment. [Release candidate guide](docs/phase8-release-candidate.md)

### Open models saved with different scikit-learn versions

Keep launching the desktop with the same Python environment. A trusted `.skops` model saved with
the desktop's scikit-learn version runs in that environment. When the selected file records a different
version, the app looks next to the desktop environment for `.venv-model-<version>`. It uses that
Python interpreter for model scoring and fitted explanations. The model picker displays the saved version
and tells you where to install a missing runtime.

For example, if the app uses `.venv`, provision a scikit-learn 1.8.0 runtime once:

```powershell
.\.venv\Scripts\python.exe -m venv .venv-model-1.8.0
.\.venv-model-1.8.0\Scripts\python.exe -m pip install "scikit-learn==1.8.0" "skops==0.16.0" pandas
.\.venv-model-1.8.0\Scripts\python.exe -m pip check
```

Launch the desktop with `.venv\Scripts\python.exe` and select the model. Production or offline setups
can install the matching dependency lock from a local wheelhouse using pip's `--no-index --find-links`.
Use the dependency versions that saved the model where available. Set `FAIR_GAUGE_MODEL_RUNTIMES`
to a directory containing the versioned environments if they are installed elsewhere.

## Validate with independent datasets

The examples check COMPAS, UCI Bank Marketing, and generated cases against independently calculated results. The cross-dataset study adds UCI Adult and Student Performance. [Scientific validation and reproduction](docs/phase6-scientific-validation.md)

The research study replays both frozen COMPAS baselines and checks metric agreement, injected bias, interval coverage, and explanation fidelity across datasets and classifiers. [Evidence matrix](docs/phase6-scientific-validation.md)

Phase 2 evaluated attribution budgets, sparse gap intervals, subgroup sensitivity, repeated public benchmarks, and export consistency. [Local evidence inventory](docs/local-research-inventory.md)

The development release integrates the tested attribution and uncertainty methods. [Methodology review](docs/phase7-final-validation.md)

## Explain a case from any audit input option

Call `AuditResult.explain_case(row)` with a normalized evaluation row. Use `explanation.text` for the plain-language view and `explanation.technical_view` for the technical view. The technical view includes the recorded class, score scale, available score, applied cutoff, and whether the rule reproduces the class. It also includes feature attribution when the fitted model can replay the case. Use `feature_evidence_message` to tell the auditor why feature effects are unavailable.

### Use existing predictions

Pass the normalized row and metadata from the CSV validator. The validator records the actual comparison and cutoff for scores-only input. For supplied labels, the explanation describes the recorded class and any available score. It gives the cutoff only when the audit metadata records the rule that produced that class.

```python
from fair_gauge.config import AuditConfig
from fair_gauge.core.performance import summarize_performance
from fair_gauge.io.loader import load_csv
from fair_gauge.io.validation import validate_dataset
from fair_gauge.results import AuditResult

config = AuditConfig(
    sensitive_columns=["district"], positive_label="approved", negative_label="denied",
    score_column="probability", score_scale="probability", score_operator=">=", score_cutoff=0.5,
)
validated = validate_dataset(load_csv("predictions.csv"), config)
rows = validated.evaluation_rows
result = AuditResult(summarize_performance(rows), validated.metadata, warnings=validated.warnings)

explanation = result.explain_case(rows.iloc[0].to_dict())
print(explanation.text)
print(explanation.technical_view)
```

This example takes a CSV with `district` and `probability` columns. For a labels-only CSV, supply its column as `prediction_column`. Generic scores retain their original scale. A predictions file by itself supports a decision trace. Feature contributions need matching, replayable evidence for that run.

### Train a model or import a fitted model

Use the same case API after scoring a held-out evaluation table with a supported fitted model. `FittedModelExplainer` supports scikit-learn binary Logistic Regression, Decision Tree, and Random Forest, including fitted pipelines for those classifiers. The evaluation features must use the names and order known to the model, with unique case IDs as the DataFrame index.

```python
from fair_gauge.fitted_explainability import FittedModelExplainer

# Use the fitted pipeline and held-out features from the training workflow.
provider = FittedModelExplainer(
    fitted_pipeline, evaluation_features, positive_label="approved",
    reference=training_features.iloc[[0]], cutoff=0.5,
)

# For the import workflow, use a trusted .skops model with the same feature schema.
provider = FittedModelExplainer.from_skops(
    "model.skops", evaluation_features, positive_label="approved", cutoff=0.5,
)
```

Use either provider's `evaluation_rows`. Join the normalized observed labels and group columns by the same evaluation index for the fairness audit. Carry forward its `metadata`, including `model_provenance` and `score_rule`, and retain the `case_id`. The optional `cutoff` is applied to the positive-class probability when the provider scores the table. Omit it to use the fitted classifier's own labels without attributing a cutoff.

```python
rows = provider.evaluation_rows
result = AuditResult(summarize_performance(rows), provider.metadata)
row = rows.iloc[0].to_dict()
explanation = result.explain_case(row, model=provider)
print(explanation.text)
print(explanation.technical_view)
```

Use an artifact from a trusted source and the scikit-learn version used to save it. If `skops.io.get_untrusted_types(file=...)` reports extra types, review them individually and pass only the approved names as `trusted_types`. The tested skops version reports `sklearn.tree._tree.Tree` for standard decision trees and forests. Keep the evidence provider attached to its own scored run. Changed models, unknown case IDs, and mismatched prediction metadata produce a decision trace and a reason instead of feature effects.

Fitted-model explanations use signed single-reference Shapley effects on the positive-class probability scale. The development build chooses exact subsets using model shape and computational limits. Larger cases use batched reverse-paired orders with a convergence diagnostic. The sum is checked against the fitted probability. Both views identify the reference, method and calculation status. Technical evidence records the budget and runtime.

Configure per-case limits by passing an `AttributionLimits` instance from `fair_gauge.core.attribution` as `explanation_limits` to `train_and_audit` or `import_and_audit`. Direct `FittedModelExplainer` calls use `limits`. Select `gap_interval_method="bonferroni_clopper_pearson"` in `AuditConfig` for adjusted exact overall-gap bounds. [Attribution and interval evidence](docs/phase6-scientific-validation.md)

### Show verified feature contributions for Model 1

The optional `Model1Explainer` uses the existing `fairaudit_explainability` package for the original experimental logistic regression. Install the current source checkout of that package into the audit environment. Use its recorded Python 3.14 dependencies for replay of the frozen predictor. For a sibling checkout named `pds project`, the Windows commands are

```powershell
$explainabilityProject = (Resolve-Path -LiteralPath '..\pds project').ProviderPath
.\.venv\Scripts\python.exe -m pip install -r (Join-Path $explainabilityProject 'requirements-experiment.txt') -e $explainabilityProject
```

You can also install the current explainability wheel. Use the same dependency versions and supply the verified Model 1 files separately.

Load the original held-out predictions and preserve their `case_id`, predicted class, probability, and applied cutoff. Set `model_provenance` only when the audit uses that original prediction run. The provider verifies the pinned local files and compares the case and prediction with the run before it returns any feature effects.

```python
from pathlib import Path

from fair_gauge.config import AuditConfig
from fair_gauge.core.performance import summarize_performance
from fair_gauge.explainability import Model1Explainer
from fair_gauge.io.loader import load_csv
from fair_gauge.io.validation import validate_dataset
from fair_gauge.results import AuditResult

project = Path("../pds project")
model1 = Model1Explainer.from_project(project)
source = model1.provenance
table = load_csv(project / "artifacts/compas-phase1/heldout_predictions.csv")
validated = validate_dataset(table, AuditConfig(
    sensitive_columns=["race", "sex"], target_column="two_year_recid",
    positive_label=1, negative_label=0, score_column="probability", score_scale="probability",
    score_operator=">=", score_cutoff=source["threshold"],
))
rows = validated.evaluation_rows.assign(case_id=validated.cleaned_data["case_id"])
result = AuditResult(overall=summarize_performance(rows), metadata=validated.metadata | {
    "positive_meaning": "recorded rearrest within two years",
    "model_provenance": source,
})
explanation = result.explain_case(rows.iloc[0].to_dict(), model1=model1)
```

Model 1's verified technical view contains the transformed training-mean baseline, ranked signed log-odds contributions, the reconstructed fitted score, and model provenance. Use `Model1Explainer.from_project(project, ollama_model="qwen2.5:1.5b")` to request checked local wording. If Ollama fails, the deterministic wording and independently verified feature contributions remain available. Run optional inference and fitted-model replay off the GUI thread. The case provider reads the pinned model and source data locally.

### Explain the model across audit cases

`AuditRun.explain_model()` uses up to 64 evaluation rows. For larger audits it samples without replacement using the audit seed. Pass `max_cases` to change the sample size in Python. The ranking averages the absolute verified contribution for each feature relative to the same reference. It reports coverage and the number of approximate or unconverged attribution calculations. For trained and imported models the display uses probability percentage points. [Global SHAP ranking method](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/bar.html#global-bar-plot)

To try it with the bundled equipment maintenance example, open `examples/equipment-maintenance.csv` and choose **Train a model**. Map `technician_finding` as the outcome, `service` as positive, `clear` as negative, and `depot` as the group. Select Logistic Regression, use `maintenance_score` as a numeric feature, and set the held-out share to 25%. Run the audit and open **Model explanation**.

```powershell
python -m pytest -q tests/test_explainability.py tests/test_fitted_explainability.py
```
