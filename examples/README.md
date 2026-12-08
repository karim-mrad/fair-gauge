# Examples

## Files

| File | What it is |
|---|---|
| `equipment-maintenance.csv` | A small example file with 12 machines in two depots. |
| `quick_start.py` | Audits `equipment-maintenance.csv` with the Python API and exports a PDF and JSON report. |

Run the quick start from the repository root:

```powershell
python examples/quick_start.py
```

It writes `reports/equipment-audit.pdf` and `reports/equipment-audit.json`.

## Data and licences

**`equipment-maintenance.csv` is synthetic.** The team made it up for this project to show the workflow. It does
not describe real machines, depots or people. It is part of this repository and is covered by the repository's
[MIT licence](../LICENSE).

The case studies in the paper also use three public datasets. They are **not stored in this repository**. The
case-study script downloads each one from its original source and checks its SHA-256 hash before use:

| Dataset | Source | Licence |
|---|---|---|
| Adult (census income) | Becker and Kohavi, UCI Machine Learning Repository, [doi:10.24432/C5XW20](https://doi.org/10.24432/C5XW20) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Student Performance | Cortez, UCI Machine Learning Repository, [doi:10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| COMPAS (`compas-scores-two-years.csv`) | ProPublica, [compas-analysis](https://github.com/propublica/compas-analysis) repository, fixed commit `bafff5d` | No open licence. ProPublica's [standard terms of use](https://projects.propublica.org/datastore/terms/) apply (see below). |

**COMPAS terms.** ProPublica allows use of its free data under its
[standard terms of use](https://projects.propublica.org/datastore/terms/). They
do not allow the raw data to be republished or distributed on its own, changed,
resold or sub-licensed, and any publication that uses it must cite ProPublica.
For this reason the COMPAS file is downloaded from ProPublica at run time and is
never copied into this repository. Case study 3 also writes the audited rows
with their model decisions to `compas-decisions.csv` in your local output
folder, so you can open them in the app. Keep that file and the downloaded CSV
to yourself: do not publish or share them.

See `experiments/case_studies` and the README section "Reproduce the case studies" to rerun them.
