# FairGauge

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24984709.svg)](https://doi.org/10.5281/zenodo.24984709)

FairGauge is an offline desktop tool for auditing the fairness of binary
classification models. It loads a CSV, takes predictions from it, from a model
trained on it, or from a fitted model you import, and reports group rates, gaps,
confidence intervals, and feature explanations in one GUI.

The app is designed for coursework, model reviews, and research workflows where
users want to see the counts and uncertainty behind each fairness number rather
than a single score. Everything runs locally. Once installed, audits and exports
need no network connection.

## Requirements

- Python 3.11 or later
- Windows or Linux with a working Python/Tk installation
- A display for the desktop app and its GUI tests

The dependency ranges in `pyproject.toml` cover the versions the test suite has
passed with. The [Windows executable](#windows-executable) needs no Python
installation.

## Installation

From a checkout of the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install .
python -m fair_gauge
```

`python -m fair_gauge` opens the desktop app. To install from PyPI instead, run
`pip install fair-gauge`. Release wheels are also attached to each
[GitHub release](https://github.com/karim-mrad/fair-gauge/releases).

### Windows executable

From version 1.2.1, each GitHub release also has
`FairGauge-<version>-windows-x64.exe`. It is the desktop app in a single file
and needs no Python installation. Download it from the
[latest release](https://github.com/karim-mrad/fair-gauge/releases/latest) and
double-click it. It takes about ten seconds to open, because it unpacks itself
to a temporary folder first.

The file is not code-signed, so Windows SmartScreen may warn you the first time.
Compare its checksum with the `.sha256` file attached to the same release, then
choose **More info**, **Run anyway**:

```powershell
Get-FileHash .\FairGauge-1.2.1-windows-x64.exe -Algorithm SHA256
```

To import models saved with another scikit-learn version, create their runtimes
in the folder that holds the executable (see [Importing Models](#importing-models)).
To build the executable yourself, see `packaging/FairGauge.spec`.

Install the development extras to run the tests. You can then verify the
environment with:

```powershell
pip install ".[dev]"
python -m pip check
pytest
```

## Main Workflow

The [user guide](docs/user-guide.md) explains each step in more detail.

1. Open a `.csv` file. If the header has blank or duplicate column names,
   FairGauge offers to repair it and save a cleaned copy.
2. Choose a prediction source (see below).
3. Map the observed outcome (if available), the positive and negative labels,
   and up to three sensitive columns. Numeric sensitive columns such as age can
   be split into groups with bin edges.
4. In **Review & Run**, check the missing-data handling, the confidence level,
   and the minimum group and rate counts, then select **Run audit**.
5. Explore the results in **Overview**, **Groups & Intersections**,
   **Disparities**, **Thresholds**, and **Model Explanation**.
6. Explain single predictions with **Explain an Audited Row** in
   **Groups & Intersections**.
7. Export the audit with **Export PDF**, **Export JSON**, or **Export charts**
   at the bottom of the results page.

Use **Session → Save session…** to store the CSV location and your choices, and
**Open session…** to pick up where you left off.

![Column mapping for the synthetic equipment audit](docs/desktop-setup.png)

![Group results for the synthetic equipment audit](docs/desktop-results.png)

## Prediction Sources

- **Labels + scores**, **Labels only**, and **Scores only** use the predictions
  already in the CSV: a prediction column, a score column with an explicit
  cutoff rule, or both.
- **Train a model** fits a Logistic Regression, Decision Tree, or Random Forest.
  Choose model inputs in **Features…** and set the held-out percentage. **Auto**
  infers each selected feature type from the training rows. The audit runs on the
  held-out rows.
- **Import a fitted model** scores the CSV with a trusted local `.skops` file.
  The app uses the model's fitted column names and order. Use **Features…** to
  correct numeric or categorical input types when needed.

## Results and Explanations

**Disparities → Explain fairness metrics** describes the group rates, counts,
gaps, and confidence intervals in plain language. Under **Review & Run →
Confidence and Reliability → Show advanced settings**, you can set a **Fairness
Review Limit (Percentage Points)**. The summary then uses the confidence
interval and minimum counts to report whether a gap exceeds the limit, falls
within it, or remains inconclusive.

Each overall gap is the highest group rate minus the lowest. Rates on fewer
cases than the metric-denominator threshold (10 by default) are left out of it,
because a rate on one case can only be 0% or 100%. The gap over every group is
shown next to it, with adjusted exact intervals, and the left-out rates are
listed. To include every rate, choose **Include in headline gaps** under
**Rates Below the Denominator Threshold** in the advanced settings.

Comparisons with a **Reference Group** are pairwise. Each other group gets its
rate minus the reference group's rate, with a Newcombe interval, and its rate
divided by the reference group's rate, with a bootstrap interval. The disparate
impact ratio is that ratio for the selection rate. It gives one value per
comparison group rather than a single summary number, and it is undefined when
the reference group's selection rate is zero. FairGauge does not choose the most
favoured group as the reference. The desktop starts with the first group in the
table, which is the first one to appear in the CSV, so choose the reference
group on purpose. In Python, pass `reference_group` to `fair_gauge.audit.audit`.

In **Groups & Intersections**, find **Explain an Audited Row**. Choose a source
row and select **Explain this row**. Source row numbers start at 1 after the CSV
header.

- **Plain Language** summarizes up to three feature effects, their directions,
  and how many percentage points they add or remove relative to the background.
- **Technical Evidence** shows the full ranking, the reference rows, and the
  calculation details. **Save case JSON** records which reference rows were used.

Prediction-only CSVs get a decision trace with the recorded class, the available
score, and the cutoff when the audit applied one. Feature effects need a trained
or imported model.

The default reference is a reproducible sample of up to 16 rows. For an in-app
fit, it is drawn from training rows. For an imported model, it is drawn from the
retained audit rows. Model setup offers other sample sizes and an alternate
seed. In the case view, **Local Explanation Background** lets auditors reuse the
audit background, sample from an audited group, or enter exact audited row numbers.

**Model Explanation → Explain model** ranks the features with the largest effects
across up to 64 audit rows, sampled with the audit seed. It reports how many rows
were selected and verified. **Compare group effects** uses the same background
for both selected groups and shows how differences in average signed effects
account for the gap in their mean predicted probabilities.

Fitted-model explanations use signed Shapley effects on the positive-class
probability scale. The baseline is the mean predicted probability of the
background rows. FairGauge evaluates all feature subsets when the computation
budget permits and otherwise samples feature orders with a convergence check.
It checks that the baseline plus the effects reconstructs the model probability.
The larger sample preset allows up to 3 million exact-work units for a full
32-row draw, within the scoring-row and workspace limits.

## Comparing Cutoffs

For runs with scores, open the **Thresholds** tab. Choose the comparison
operator, such as `>=`, enter a cutoff, and select **Apply cutoff**. The tab shows
the selection rates, overall metrics, and group rates at that cutoff next to the
main audit, with pairwise disparities and reliability notes. The main audit is
not changed. To compare several cutoffs at once, use `run.compare_cutoffs` in the
Python API.

## Importing Models

Only import `.skops` files from a trusted source. If
`skops.io.get_untrusted_types(file=...)` reports extra types, review them one by
one and pass only the approved names as `trusted_types`. The tested skops version
reports `sklearn.tree._tree.Tree` for standard decision trees and forests.

A model saved with the desktop's scikit-learn version runs in the same
environment. When the file records a different version, the app looks next to
the desktop environment for `.venv-model-<version>` and uses that interpreter for
scoring and explanations. The Windows executable looks in the folder that holds
`FairGauge.exe`. The model picker shows the saved version and where to
install a missing runtime. For example, for scikit-learn 1.8.0:

```powershell
python -m venv .venv-model-1.8.0
.\.venv-model-1.8.0\Scripts\python.exe -m pip install "scikit-learn==1.8.0" "skops==0.16.0" pandas
```

Set `FAIR_GAUGE_MODEL_RUNTIMES` to a directory with the versioned environments if
they are installed elsewhere. The older name `FAIRNESS_AUDIT_MODEL_RUNTIMES` is
still read when the new one is not set.

FairGauge starts that environment's Python as a separate process in isolated
mode (`-I`). The process loads FairGauge's own code from the desktop
installation and exchanges JSON messages with the app over its standard input
and output. It does not use the network. Before it loads the model, it checks
that its scikit-learn version matches the version saved in the file. It also
checks that the file's SHA-256 still matches the one you approved and that the
file holds only the types you trusted. The process stops when its audit is
replaced or the app closes.

This runs whichever `python` is in that folder, with your user account's
permissions. Anyone who can write to the folder can therefore run code when
you open a model. Give the runtime folder the same protection as the
environment FairGauge itself is installed in, and create runtimes only with
packages from sources you trust.

## Python API

Audit the included equipment maintenance example and export the same results as
the desktop:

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

The baseline predicts service on 6 of 12 rows and the 0.80 alternative on 3.

`train_and_audit` and `import_and_audit` in `fair_gauge.workflows` cover the
other two prediction sources. Call `explain_model()` on a run for the global
ranking, and `AuditResult.explain_case(row)` for one case. `explanation.text`
holds the plain-language view and `explanation.technical_view` the technical one.

For fitted scikit-learn Logistic Regression, Decision Tree, and Random Forest
models, including pipelines, build the evidence provider directly:

```python
from fair_gauge.fitted_explainability import FittedModelExplainer

provider = FittedModelExplainer.from_skops(
    "model.skops", evaluation_features, positive_label="approved", cutoff=0.5,
)
explanation = result.explain_case(row, model=provider)
```

Pass an `AttributionLimits` instance from `fair_gauge.core.attribution` as
`explanation_limits` to limit the per-case calculation. Set
`gap_interval_method="bonferroni_clopper_pearson"` in `AuditConfig` for adjusted
exact gap intervals instead of the default bootstrap. The bootstrap switches to
these limits by itself when a group rate is 0% or 100%.

Overall gaps leave out rates with fewer cases than `min_metric_denominator`.
Each gap in `result.disparities` lists them in `excluded_rates` and holds the
gap over every group in `all_groups`. Set `exclude_low_support=False` in
`AuditConfig` to include every rate in the gaps.

## Reproducibility

`AuditConfig.random_state` (default 42) seeds the training split, the model, the
bootstrap intervals, and the rows sampled for the model explanation. Each audit
records its settings, seed, data details, operating system, and the versions of
Python and the main packages, and the JSON export and PDF report include them.
Audits run in the desktop app also record the input CSV's filename and SHA-256,
so you can check that a report came from a given file.

To save a full snapshot of your environment (package versions and
`pip freeze`) next to your results, run:

```powershell
python -m experiments.environment_snapshot
```

It writes `reports/environment/environment.json` and
`reports/environment/pip-freeze.txt`.

### Reproduce the case studies

The paper's three case studies rerun with one command from a clone of the
repository, after `pip install ".[dev]"`. Every study uses seed 42.

```powershell
python -m experiments.case_studies --download
```

Use `--study equipment`, `--study public` or `--study compas` to run one study.
`--download` fetches the public datasets the first time and keeps them in
`data/raw`. Each file is checked against a fixed SHA-256 hash, and none of them is
stored in the repository (see [examples/README.md](examples/README.md) for
sources and licences). The COMPAS data is used under ProPublica's terms of use,
which do not allow it to be shared, so keep the downloaded file and
`compas-decisions.csv` to yourself.

| Study | Data | Runtime |
|---|---|---|
| 1. Equipment maintenance | Synthetic CSV in `examples/` | about 4 s |
| 2. Adult and Student Performance | UCI, downloaded | about 35 s |
| 3. COMPAS | ProPublica, downloaded | under 1 s |

Runtimes were measured on a Windows 11 PC with Python 3.11, not counting
downloads. Results go to `reports/case-studies/<study>/`. Each folder holds
`results.json`, the figures and reports, a `reproducibility-manifest.json` with
package versions and file hashes, and `comparison.json`, which compares the run
with the recorded results in `experiments/case_studies/expected/`. The script
stops if the output folder already has results, unless you add `--overwrite`.

If Python reports an expired certificate while downloading, run
`pip install certifi` and try again.

### Validation checks

`experiments/validate_framework.py` checks FairGauge's numbers against
independent calculations: fairness metrics against Fairlearn and hand counts,
confidence intervals against their textbook formulas, and feature explanations
against exact calculations. It also trains and audits models on two public UCI
datasets (Bank Marketing and Rice, both CC BY 4.0):

```powershell
python -m experiments.validate_framework --download
```

It writes `reports/experimental-validation.json`, including how the leading
features changed between seeded random backgrounds and weighted k-means
representatives in the synthetic background experiment.

To cross-check the synthetic probability-scale effects against SHAP's exact
enumeration with the same sampled background, install the optional SHAP
package and run the comparison. SHAP 0.51.0 is the newest release that still
supports Python 3.11.

```powershell
python -m pip install shap==0.51.0
python -m experiments.validate_framework --download --compare-shap
```

For how FairGauge compares with other fairness and explanation tools, see
[Comparable tools](docs/software-tool-comparison.md).

## Output Formats

- PDF audit report with a plain-language summary and exclusions by reason
- JSON audit with every estimate, count, setting, and source row ID
- ZIP of PNG charts, including intersection charts for several sensitive columns
- JSON case explanation
- JSON session file
- CSV cleaned copy after a header repair

Exports use the current audit and the latest cutoff applied in **Thresholds**.
Observed outcomes enable the confusion matrix.

## Robustness

FairGauge validates its inputs and reports clear errors or warnings for:

- malformed or empty CSVs and blank or duplicate headers
- missing or mismatched columns
- missing values, which either stop the audit or exclude rows with a recorded reason
- outcomes with a single class
- scores outside the declared scale
- small groups and zero denominators, shown as warnings and undefined rates
- rates on too few cases, left out of the overall gaps and listed with the gap
  over every group
- untrusted, unsupported, or changed model files
- scikit-learn version mismatches
- failed exports, which keep the earlier file in place

## Tests

Run the automated test suite with:

```powershell
pytest
```

The suite covers loading and validation, missing data, fairness metrics,
intersections, confidence intervals, thresholds, model loading and runtimes,
case and model explanations, reports, sessions, and the desktop. GitHub Actions
runs it on Ubuntu and Windows with a 70% coverage gate on the core modules.

## License and Citation

FairGauge is released under the [MIT license](LICENSE). To cite it, use
[CITATION.cff](CITATION.cff). Every release is archived on Zenodo, and
[doi:10.5281/zenodo.24984709](https://doi.org/10.5281/zenodo.24984709) always
points to the latest version.
