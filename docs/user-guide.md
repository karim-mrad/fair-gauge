# FairGauge user guide

FairGauge checks whether a binary classification model treats groups of people,
or other groups such as depots or schools, differently. You give it a CSV file,
choose which columns hold the outcome, the predictions and the groups, and it
shows how often each group is selected, how often it is right or wrong, and how
sure those numbers are. Everything runs on your own computer.

This guide walks through the desktop app. For the Python API, see the
[README](../README.md#python-api).

## 1. Install and start

You need Python 3.11 or later with Tcl/Tk (included in the python.org
installers for Windows).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fair-gauge
python -m fair_gauge
```

On Linux, activate the environment with `source .venv/bin/activate`.

On Windows you can instead download `FairGauge-<version>-windows-x64.exe` from
the [latest release](https://github.com/karim-mrad/fair-gauge/releases/latest)
and double-click it. It needs no Python installation. The
[README](../README.md#windows-executable) explains the warning Windows shows the
first time.

The app has four steps, shown at the top of the window. The **Help** button
opens a short guide at any time.

## 2. Open & inspect

Open a UTF-8 `.csv` file. FairGauge shows a preview and a profile of each column.

If some column names are blank or repeated, FairGauge offers to fix them and
save a cleaned copy of the file. Your original file is never changed.

To try the app, open `examples/equipment-maintenance.csv` from the repository.
It is a small synthetic file with 12 machines in two depots.

## 3. Map columns

First choose where the predictions come from:

| Choice | Use it when |
|---|---|
| **Labels + scores** | The CSV has both a predicted class and a score. |
| **Labels only** | The CSV has a predicted class only. |
| **Scores only** | The CSV has a score only. Set the cutoff and its direction, for example `>= 0.60`. The app repeats the rule in words so you can check it. |
| **Train a model** | You want FairGauge to train a logistic regression, decision tree or random forest. Pick the model inputs in **Features…** and the share of rows to hold out. The audit uses the held-out rows. Needs an observed outcome. |
| **Import a fitted model** | You have a scikit-learn model saved as a `.skops` file. Only use files from a source you trust. |

Then map:

- the **observed outcome**, if you have one, and which value is **positive** and
  which is **negative**;
- **one to three sensitive columns**, such as sex, race or depot. With more than
  one, FairGauge also checks every combination (for example, women in the South
  depot). Numeric columns such as age can be split into bands with bin edges.

## 4. Review & run

Check how missing values are handled. FairGauge can stop or leave the affected
rows out, and records why each row was left out. Then choose the confidence
level (95% by default).

**Show advanced settings** has more options:

- **Small-Group Warning Threshold** and **Metric-Denominator Warning
  Threshold**: the row counts below which FairGauge warns that a group or a
  rate rests on too few rows.
- **Overall Gap Intervals**: how the intervals for the overall gaps are
  calculated. When a group rate is 0% or 100%, the bootstrap cannot run, so
  that gap uses adjusted exact limits instead.
- **Rates Below the Denominator Threshold**: whether rates on fewer cases than
  the metric-denominator threshold count toward the overall gaps. By default
  they are left out, because a rate on one or two cases can swing the gap by
  50 points or more. The gap over every group is still shown next to each
  gap.
- **Fairness Review Limit (Percentage Points)**: when set, the summary says for
  each gap whether it is above the limit, within it, or too uncertain to tell.

Select **Run audit**. Large audits run in the background, so the window stays
responsive.

## 5. Explore results

| Tab | What it shows |
|---|---|
| **Overview** | Row counts, overall performance, a plain-language summary and warnings. |
| **Groups & Intersections** | Each group's rate, its count, its confidence interval and its difference from the reference group. Select a row and press Enter for details. Below the table you can explain a single case. |
| **Disparities** | The fairness gaps and ratios with their intervals. **Explain fairness metrics** describes them in plain language. |
| **Thresholds** | Try another cutoff with **Apply cutoff** and compare it with the main audit. The main audit does not change. Needs a score. |
| **Model Explanation** | **Explain model** ranks the inputs with the largest effect on the predictions. Needs a trained or imported model. |

### Explain a single case

In **Groups & Intersections**, enter a source row number (row 1 is the first row
after the header) and select **Explain this row**.

- **Plain Language** lists up to three inputs that pushed the prediction up or
  down, and by how many percentage points.
- **Technical Evidence** shows the full calculation.

For a CSV with predictions only, the explanation shows the recorded class, score
and cutoff. Input-level effects need a trained or imported model.

### Read the warnings

FairGauge flags small groups, rates based on few rows, wide intervals and rates
it cannot calculate (for example, a group with no positive cases). A large gap
from a group of five people is a reason to look closer, not proof of unfair
treatment.

An overall gap is the highest group rate minus the lowest, so a group with very
few cases can make it look large by chance. By default, FairGauge leaves rates
on fewer cases than the metric-denominator threshold out of these gaps. In
**Disparities**, each gap's note gives the gap over every group, and **Rates
Left Out of the Gaps** lists what was left out. If too few groups have enough
cases, the gap shows as unavailable with the reason.

## 6. Export and save

- **Export PDF**: a report with the summary, tables, settings and the rows left
  out.
- **Export JSON**: every number, count, setting and source row ID, plus the seed
  and package versions.
- **Export charts**: a ZIP of PNG charts.
- **Save case JSON…** in a case explanation saves that one case.

Use **Session → Save session…** to keep the CSV location and your choices, and
**Session → Open session…** to continue later. **Clear setup** keeps the CSV but
resets your choices, and **Unload CSV** clears both.

## 7. Repeat a result

Every audit uses a random seed (42 by default) for the training split, the
model, the bootstrap intervals and the rows sampled for the model explanation.
The seed, the settings, the software versions and the SHA-256 of the input CSV
are saved in the JSON export and the PDF report. The same file, settings and
versions give the same results. To check that a report came from a given file,
compare its SHA-256 with the output of `Get-FileHash <file>.csv` (Windows) or
`sha256sum <file>.csv` (Linux).

## 8. Privacy and safety

- **Your data stays on your computer.** Audits, explanations and exports need
  no network connection once FairGauge is installed.
- **Only import `.skops` models from a source you trust.** FairGauge checks the
  file's hash and asks you to review any unusual object types, but the hash
  only shows that the file has not changed. It does not show who made it.
- **Check reports before you share them.** PDF and JSON exports can include
  small-group counts, source row IDs, scores and case details.
- **Session files store local file paths** to your CSV and model, so they can
  reveal folder names on your computer.
- **A failed export never replaces an earlier file.** FairGauge writes to a
  temporary file first and only replaces the old one when the write succeeds.

## 9. Get help

Report problems or ask questions on the
[GitHub issue tracker](https://github.com/karim-mrad/fair-gauge/issues).
