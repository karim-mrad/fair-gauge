# Windows installation and release verification

## Install FairGauge 1.1.0 on Windows

Download the wheel and open PowerShell in the download folder. Use Python 3.11 or newer with Tcl/Tk. Pip can download dependencies during installation. The desktop audit and exports run offline after setup. [GitHub release](https://github.com/karim-mrad/fair-gauge/releases/tag/v1.1.0) · [Release wheel](https://github.com/karim-mrad/fair-gauge/releases/download/v1.1.0/fair_gauge-1.1.0-py3-none-any.whl)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\fair_gauge-1.1.0-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m fair_gauge.gui.app
```

Open the [equipment maintenance sample](../examples/equipment-maintenance.csv). Select **Scores only**. Set `technician_finding` as the observed outcome, `depot` as the group, and `service` and `clear` as the positive and negative labels. Use `maintenance_score` as the probability and an inclusive cutoff of 0.60. Continue through case explanations, threshold comparisons, and report exports. [Project quick start](../README.md)

## FairGauge 1.1.0 verification

| Check | Observed result |
| --- | --- |
| Clean wheel install | Python 3.11.9 on Windows. Pip reported consistent dependencies. |
| Installed-wheel tests | All 352 tests passed. |
| Native startup and offline audit | The desktop opened and audited 12 supplied rows with zero attempted network calls. |
| Model workflows | Tested three training holdout rows and 12 trusted import rows, including fitted explanations. |
| Exports | The installed-wheel check generated an eight-page PDF, JSON, and a ZIP with three charts. |
| Hosted CI | Ubuntu and Windows passed the test suite and the 70% core coverage gate. |

The GitHub release points to commit `30b35ea`. The downloadable wheel matches the SHA-256 of the wheel used in the clean-install checks. [Release](https://github.com/karim-mrad/fair-gauge/releases/tag/v1.1.0) · [CI run](https://github.com/karim-mrad/fair-gauge/actions/runs/47953516492)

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

## Historical Windows 3.14 checkpoint

The earlier Windows 11 x64 run used Python 3.14.0 and the pre-rename `1.1.0.dev0` wheel. It installed offline from 37 cached dependency wheels. The source suite recorded 326 passes and one Tcl initialization skip, which passed in the separate eight-test installed-desktop run. That run attempted zero network calls and produced a seven-page PDF and three charts. The original wheelhouse and receipts were retained separately under `reports/phase8-release-v1/`. [Historical Windows dependency pins](../requirements/windows-314-validation.txt)

## Security, privacy and release scope


- Model import accepts .skops and checks the file checksum and separately reviewed type names. A scikit-learn version mismatch is reported. A hash detects file changes and does not authenticate the author. Use artifacts from a known source. [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
- The CSV parser checks the header, delimiter, record lengths, encodings and local path. Required fields, missing data, score bounds and class definitions are validated during mapping. Transcripts and tracebacks may contain filenames. Very large workbooks or CSVs require available memory.
- Exports use a temporary file in the destination directory and replace the target after a successful write. The rollback test preserves the earlier PDF after a simulated partial output. Reports can include small-group counts, source row IDs, scores, and case evidence. Review exported content before sharing.
- Saved sessions can reference local input paths and audit settings. The release bundle contains the synthetic equipment example. Historical datasets, model files, private reports and machine configuration stay in their local research locations.
- Installation verification and dependency consistency are separate from a dependency vulnerability assessment. The Windows build configuration, wheel digests and tested environment are retained for review.
- The public release uses the MIT license. A compatible evaluation cohort is still needed to validate the frozen COMPAS predictors externally. [License](../LICENSE) · [Cohort feasibility](phase7-independent-evaluation.md)
