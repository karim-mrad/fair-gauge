# Phase 8 Windows release candidate

The Windows validation run below used version 1.1.0.dev0 before the FairGauge rename. It was built from the audited source and installed into a fresh Windows 11 x64 Python 3.14.0 virtual environment. The offline pip install used --no-index and 37 cached, version-pinned dependency wheels. Pip reported no broken requirements. The first offline build attempt lacked cached build prerequisites. The isolated build obtained those prerequisites separately. Runtime installation and audit verification used the local wheel, with production sources outside the import path.

The last read-only remote-main check returned b9cfd61, also the locally recorded shared base. The release checkpoint preserves the native desktop and its Model explanation extension. The experiments remain outside the installed Python package.

## Architecture

~~~mermaid
flowchart LR
    C[CSV predictions or scores] --> V[Schema and audit mapping]
    T[Train a supported classifier] --> V
    I[Review trusted SKOPS artifact] --> V
    V --> A[Aligned audit rows and positive-class semantics]
    A --> M[Group estimates and uncertainty]
    A --> X[Decision trace or fitted score evidence]
    M --> D[Desktop and report exports]
    X --> D
~~~

CSV parsing, missing-value policy and validation are in the input layer. The workflow layer creates the audit and the fitted case provider. Core modules calculate confusion counts, rates, group gaps, intervals and contributions. The desktop handles mapping, loading, background work and navigation. Reporting serializes the same result object. The research runners and local manifests are separate from GUI and production code.

## Install and run

For a source installation from a reviewed checkout, use the repository README. Its declared minimum is Python 3.11 with Tcl/Tk. This candidate check used Python 3.14 on Windows. Other interpreter and operating-system combinations remain unverified for this wheel.

To replay the recorded offline installation, use the local wheel and wheelhouse from reports/phase8-release-v1. Run from the repository root in PowerShell.

~~~powershell
py -3.14 -m venv .venv-release-check
$release = 'reports/phase8-release-v1'
$wheel = Get-ChildItem -LiteralPath "$release/wheel" -Filter '*.whl' -File | Select-Object -First 1
.\.venv-release-check\Scripts\python.exe -m pip install --no-index --find-links "$release/wheelhouse" -r requirements/windows-314-validation.txt $wheel.FullName
.\.venv-release-check\Scripts\python.exe -m pip check
.\.venv-release-check\Scripts\python.exe -m fair_gauge.gui.app
~~~

Open the synthetic examples/equipment-maintenance.csv. Choose supplied scores, set technician_finding as the observed outcome and depot as the group, and use service and clear as the positive and negative labels. Use maintenance_score as the probability and the inclusive 0.60 rule. Inspect the retained audit counts, case rule trace, threshold comparisons and reports. In trained and trusted-import runs, use the Model explanation tab to request aggregate verified contributions. Train only from appropriate inputs and a known outcome. Import only reviewed, compatible binary scikit-learn models from sources you trust.

The suite ran with the installed Tcl/Tk files. A display is needed for native desktop tests. The full source suite had an intermittent Tcl initialization skip. The skipped score-only and stale-completion test passed in the clean installed desktop run.

## Verification

| Check | Observed result |
| --- | --- |
| Installed version and module launcher | 1.1.0.dev0 loaded from the isolated environment and opened a native Tk window |
| Source regression suite | 326 passed and one desktop test skipped on Tcl initialization |
| Installed desktop suite | Eight passed, including the skipped source-suite test |
| Offline audit, training and trusted import | 12 supplied audit rows, three training holdout rows, 12 imported audit rows and verified case/global model evidence |
| Output smoke | Seven PDF pages, three PNG charts and two alternate cutoff results with matching JSON audit membership |
| Dependency consistency | No broken requirements found |
| Historical evidence | Both frozen baselines and Phase 4–7 retained artifacts checked against their manifests |

The installed smoke check guarded Python network calls during audit, export and native startup. It observed zero attempted calls. That test covered the default package without the optional standalone explainability service. Optional Ollama wording belongs to the separate Model 1 replay path, uses loopback in the reviewed implementation, and did not run in this package test.

## Security, privacy and release scope

- Model import accepts .skops and checks the file checksum and separately reviewed type names. A scikit-learn version mismatch is reported. A hash detects file changes and does not authenticate the author. Use artifacts from a known source. [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
- The CSV parser checks the header, delimiter, record lengths, encodings and local path. Required fields, missing data, score bounds and class definitions are validated during mapping. Transcripts and tracebacks may contain filenames. Very large workbooks or CSVs require available memory.
- Exports use a temporary file in the destination directory and replace the target after a successful write. The rollback test preserves the earlier PDF after a simulated partial output. Reports can include small-group counts, source row IDs, scores, and case evidence. Review exported content before sharing.
- Saved sessions can reference local input paths and audit settings. The release bundle contains the synthetic equipment example. Historical datasets, model files, private reports and machine configuration stay in their local research locations.
- Installation verification and dependency consistency are separate from a dependency vulnerability assessment. The Windows build configuration, wheel digests and tested environment are retained for review.
- The installed code is a local release candidate. A public software license and distribution approval are pending. An independent compatible cohort is still needed to evaluate the frozen COMPAS predictors externally.
