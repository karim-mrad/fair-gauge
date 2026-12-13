# Changelog

All notable changes to FairGauge are listed here. Versions follow
[semantic versioning](https://semver.org/).

## [1.2.1] - 2026-12-14

### Added
- A Windows executable. Each GitHub release from this version has
  `FairGauge-<version>-windows-x64.exe` and its SHA-256 checksum attached. It
  is the desktop app in a single file and runs without a Python installation.
  The release workflow builds it with PyInstaller from
  `packaging/FairGauge.spec`, which can also build a one-folder version
  locally. Reports from the executable record the same package versions as an
  installed copy.

### Changed
- When FairGauge runs as a packaged executable, it looks for model runtimes
  (`.venv-model-<version>`) in the folder that holds `FairGauge.exe`. The
  single-file executable runs from a temporary folder, which the previous rule
  would have searched instead.

## [1.2.0] - 2026-12-13

### Changed
- Fitted-model explanations now compare each case with a background sample
  instead of a single reference row. By default this is 16 real rows drawn
  with the audit seed: training rows for a model trained in the app, and
  retained audit rows for an imported model. Rows are put in order by their
  values before the draw, so reordering the CSV does not change the sample.
  The baseline is the mean predicted probability of the background rows, and
  the plain-language view names the background instead of a reference row.
  **This changes feature effects and rankings for fitted models.**
- The default exact-calculation allowance (`AttributionLimits.max_exact_work`)
  rises from 1,000,000 to 1,500,000 work units, because the ten-feature Bank
  Marketing checks need about 1.3 million with a 16-row background. The
  **Larger sample (32 rows)** preset allows up to 3,000,000 for a full 32-row
  draw, within the scoring-row and workspace limits.
- The public benchmarks in `experiments/` explain cases with the same
  16-row training sample as the app and check its recorded source, seed, pool
  size and row IDs.
- The README now uses the desktop's own labels for case explanations
  (**Explain an Audited Row**, **Explain this row**), and links the Zenodo
  DOI that covers all versions and always points to the latest.
- Overall gaps (highest group rate minus lowest) now leave out rates that rest
  on fewer cases than the minimum rate denominator (10 by default). A rate on
  one or two cases can only be 0%, 50% or 100%, so it pushes this gap upward:
  on Student Performance, one student with an observed fail produced a
  100-point equalized-odds gap. Each rate is checked on its own, so a group
  can stay in the true-positive part of equalized odds and be left out of the
  false-positive part. When fewer than two groups have enough cases, the gap
  is undefined and says why. **This changes headline gaps for audits with
  small groups.** Set `exclude_low_support=False` in `AuditConfig`, or choose
  **Include in headline gaps** in the desktop's advanced settings, to get the
  previous results.
- When a group rate is 0% or 100%, the default bootstrap has nothing to draw
  from. The gap now uses adjusted exact binomial limits instead of showing no
  interval. An `EXACT_INTERVAL_FALLBACK` warning says so, in place of
  `BOOTSTRAP_UNAVAILABLE` for these gaps.
- The fairness review verdict uses the gap without the low-support rates.
- The Fairlearn and hand-count checks in `experiments/` compare against the
  gap over every group, which is what those references compute.
- The recorded results for case studies 1 and 2 were updated. Case study 1's
  headline gaps are now undefined, because each depot has six machines. Its
  gaps over every group are unchanged. In case study 2, the Adult
  equalized-odds gaps fall to 28.55, 24.23 and 29.49 percentage points
  (logistic regression, decision tree, random forest), from 46.67, 30.00 and
  33.75. The Student equalized-odds gaps are undefined, because no group has
  20 observed fails (the study's minimum). Case study 2 now also records the
  gaps over every group and the rates each headline leaves out.
- Case study 3 (COMPAS) now also records FairGauge's headline gaps, the gaps
  over every group and the rates each headline leaves out. Its earlier values
  are unchanged. With the default minimum of 10 cases, the equalized-odds
  headline leaves out the Asian rates (3 observed reoffenders, 8 who did not
  reoffend) and the Native American rates (0 and 2), and falls from 31.78 to
  8.05 percentage points after the threshold adjustment, the same as the gap
  among the four supported groups. The equalized-odds gap over every group is
  undefined, because no Native American defendant reoffended. The shift to
  false positive rates (Caucasian 36.30% against 0% for the 8 Asian defendants
  who did not reoffend) is visible in the left-out rates and the group table,
  not in a headline gap.
- When an audit uses more than one sensitive attribute, the desktop's results
  now open on the combination of those attributes, such as
  **Region · Channel**, instead of the first attribute alone. **Clear** next
  to **Group By** returns to the combination, and a saved session that has no
  breakdown opens on it.
- On **Map Columns**, the two panels are now **Prediction Source and Decision
  Rule** and **Observed Outcomes and Label Semantics**. **Observed Outcome**
  now comes before **Positive Label** and **Negative Label**, with
  **Outcome Mapping Rule** directly below it.
- Desktop page and section titles, step and tab names, and the labels of
  dropdowns and text boxes now use title case, such as
  **Groups & Intersections** and **Reference Group**. Sessions saved with the
  earlier tab names still reopen on the same tab.
- **Reliability and Data Notices** on the Overview tab now shows each notice in
  full in its own yellow box, with its code, such as `SMALL_GROUP`, in bold.
  Up to seven notices show at once, and the rest scroll within the section.
  Before, they were rows of a table that cut long notices short.

### Added
- Model setup offers five explanation backgrounds: the default 16-row sample,
  a smaller 8-row sample, a larger 32-row sample, an alternate 16-row sample
  drawn with a different seed, and a 16-row sample of held-out audit rows.
  `train_and_audit` and `import_and_audit` take `background_size` and
  `background_seed`, and `train_and_audit` also takes `background_from_audit`.
- **Local Explanation Background** in the case view explains one row against
  the audit background, a sample from an audited group, or exact audited row
  numbers. In Python, use `AuditRun.explain(row, reference_group=...)` or
  `AuditRun.explain(row, reference_rows=[...])`.
- **Compare group effects** in **Model Explanation** explains up to 32 cases
  from each of two audited groups against the same background. It shows the
  mean signed effect of each feature in both groups and the difference in
  their mean predicted probabilities, with warnings for low support, missing
  feature evidence and incomplete sampling convergence. In Python, use
  `AuditRun.explain_group_difference`.
- Audit metadata and case JSON record `explanation_background`: its source,
  row count, source row IDs, candidate pool size, sampling method, seed and a
  SHA-1 hash of the rows. **Save case JSON** records which rows were used.
- `experiments/validate_framework.py` adds a background sensitivity
  experiment. On a synthetic four-feature problem, it checks exact effects
  with seeded random backgrounds, weighted k-means representatives and
  reordered rows for three classifiers, and records how often the leading
  features change. The results go to `background_sensitivity` in
  `reports/experimental-validation.json`.
- `--compare-shap` also checks those effects against `shap.ExactExplainer`
  with the same background, to within 1e-12. Install `shap==0.51.0`, the last
  release that supports Python 3.11. `CITATION.cff` now lists the SHAP paper
  as a reference.
- `AuditConfig.exclude_low_support` (default `True`) and the matching desktop
  setting **Rates Below the Denominator Threshold**.
- Each overall gap records `excluded_rates`, the group rates it leaves out and
  their case counts. It also records `all_groups`, the same gap over every
  group with adjusted exact binomial limits. The JSON export includes both.
- A `HEADLINE_EXCLUDES_LOW_SUPPORT` warning names the left-out rates and gives
  the gap over every group.
- The desktop's Disparities tab shows the gap over every group in each gap's
  note and lists the left-out rates in **Rates Left Out of the Gaps**. Group
  flags read "Low metric support (left out of gaps)".
- The PDF report has a row for the gap over every group, a table of the
  left-out rates, the setting, and a methods paragraph on why small groups
  push the gap upward.

## [1.1.2] - 2026-12-08

### Added
- `python -m fair_gauge` starts the desktop app.
- `python -m experiments.case_studies` reruns the paper's three case studies
  with seed 42 and compares the results with the recorded values in
  `experiments/case_studies/expected/`.
- Case study 3 on ProPublica's COMPAS data, rebuilt on the public CSV. The data
  is downloaded at run time and checked by SHA-256; it is not stored in the
  repository, because ProPublica's terms of use do not allow redistribution.
  `examples/README.md` names those terms.
- `examples/quick_start.py`, the README's equipment example as a script.
- `examples/README.md`, with the source and licence of each dataset. It notes
  that `equipment-maintenance.csv` is synthetic.
- `python -m experiments.environment_snapshot` saves the Python version,
  operating system, package versions and `pip freeze` output.
- `docs/user-guide.md`, a short guide to the desktop app, with a privacy and
  safety section.
- Desktop audits record the SHA-256 of the input CSV. The JSON export, PDF
  report and case explanations include it.

### Changed
- Each audit now records the operating system and the versions of
  scikit-learn, Fairlearn, skops, Matplotlib, ReportLab and FairGauge, in
  addition to Python, NumPy, pandas, SciPy and statsmodels. The JSON export
  and PDF report include them.
- Case study 2 (UCI Adult and Student Performance) moved from
  `experiments/phase6` to `experiments/case_studies` and now uses seed 42
  instead of 6091.
- `experiments/dataset_independence.py` moved from `examples/` to
  `experiments/`.
- `tests/test_phase3.py` is now `tests/test_attribution_limits_and_adjusted_bounds.py`.
- The README's cutoff and export instructions now match the desktop app.
- `experiments/validate_framework.py` runs on public data only.
- Dataset downloads retry with the certifi certificate bundle when a Windows
  certificate store rejects a valid site.
- Releases are automatic. Pushing a version tag such as `v1.1.2` builds the
  wheel and source archive from that tag, uploads them to PyPI and then
  creates the GitHub release with these notes and both files attached. The
  old workflow uploaded a fixed 1.1.0 wheel.

### Fixed
- `experiments/validate_framework.py` runs again. Its checks had fallen behind
  the core:
  - the metric check now covers the ratio FairGauge reports for every group
    rate, not only the disparate impact ratio;
  - the explanation check accepts exact subset attributions, which the core now
    uses whenever its budget allows, and sampled ones otherwise;
  - it checks the current plain-language wording ("up/down N percentage
    points") and ignores the run time when comparing repeated explanations.

### Removed
- Experiments that needed the private COMPAS research folder: Phase 2, 4 and 5,
  `remaining.py`, the frozen COMPAS baseline scripts and their tests.
- The Phase 6, 7 and 8 reports in `docs/`, which described the removed
  research phases and the 1.1.0 release check. The case studies, the user
  guide and this changelog replace them.
- `experiments/phase8_smoke.py` (a one-time check of the 1.1.0 wheel) and
  `requirements/windows-314-validation.txt` (old Windows dependency pins).
- `Model1Explainer` and the `model1=` option of `explain_case`. They needed a
  private research package that was never published, and the desktop app did
  not use them. Case explanations from trained and imported models are
  unchanged.

## [1.1.0] - 2026-12-08

First public release as FairGauge (earlier development used the name
FairAudit), published on PyPI as `fair-gauge`.

- Desktop app for auditing binary classifiers from existing predictions, a
  model trained in the app (logistic regression, decision tree or random
  forest), or an imported `.skops` model.
- Group and intersectional fairness metrics with confidence intervals,
  reliability warnings and cutoff comparison.
- Case and model explanations with exact or sampled Shapley effects.
- PDF, JSON, chart and session exports.
- Tests on Windows and Linux in GitHub Actions with a 70% coverage gate on the
  core modules.

[1.2.1]: https://github.com/karim-mrad/fair-gauge/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/karim-mrad/fair-gauge/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/karim-mrad/fair-gauge/compare/v1.1.0...v1.1.2
[1.1.0]: https://github.com/karim-mrad/fair-gauge/releases/tag/v1.1.0
