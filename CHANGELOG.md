# Changelog

All notable changes to FairGauge are listed here. Versions follow
[semantic versioning](https://semver.org/).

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

[1.1.2]: https://github.com/karim-mrad/fair-gauge/compare/v1.1.0...v1.1.2
[1.1.0]: https://github.com/karim-mrad/fair-gauge/releases/tag/v1.1.0
