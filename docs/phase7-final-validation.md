# Phase 7 final scientific validation

## Reference and robustness checks

The synthetic stress case contains 100,000 observations, 163 positives, and 25 region-by-cohort-by-site intersections. The inclusive 0.50 rule encountered 130 exact ties. Independent counting verified the complete confusion and group tables at 0.50, 0.35 and 0.65. An analytic Wilson formula matched 461 defined intervals. A singleton at exactly 0.50 stayed in the primary audit, was assigned positive, and had an undefined true-positive rate with the reason recorded. The two runs produced the same serialized audit and took 0.84 s each including both alternate cutoffs on the test environment. A larger Phase 2 stress case already extends to 200,000 rows.

The focused suite passed 170 tests. Existing cases cover malformed and empty table inputs, missing or mismatched columns, missing data, single-class outcomes, invalid scores, small denominators, unsupported artifacts, explanation verification, and mixed fitted schemas. Two new cases cover preservation of an existing PDF during a mid-render error and identical exclusion membership across inclusive and strict decisions. Phase 6 additionally replayed explanations and checked PDF, JSON, and chart artifacts under a second public schema.

## Methodology review

| Study | Verified result and scope |
| --- | --- |
| Phases 1–2 | Reference calculations validate metric and attribution definitions under matched inputs. The frozen COMPAS results come from the same archived 1,235 cases. The population is screened historical Broward records. Recorded rearrest reflects follow-up and enforcement as well as the events of interest. |
| Phase 3 | Separate uncertainty and attribution checks validate bounded methods, dynamic dimensions, and evidence availability. An additive residual confirms reconstruction at the stated reference. It cannot establish the precision of individual sampled terms or causal effects. |
| Phase 4 | Reconstructed history before the applicable date. Same-assessment custody lacks intraday ordering. Tuned, calibration and threshold selection used search records. The 1,482 reserved rows were within the source cohort. The matched 24-feature fit reached 69.77% and the best tuned result was 68.49%. The guided versus conventional difference was uncertain. |
| Phase 5 | Nested evaluation excluded both the archived cases and the 1,482 Phase 4 confirmation cases. Earlier feature development used the eligible records. The paired differences condition on the fixed fitted folds and observed demographic/outcome counts. Bonferroni-adjusted comparisons are recorded. Both class-weighting intervals include zero, and supported-group gap reductions can redistribute errors or leave the all-group gap unchanged. |
| Phase 6 | FairGauge operated on other schemas with pinned sources and stable audit outputs. Adult’s official test has 2,586 rows sharing a prepared input, group and outcome signature with a training-source row, across 1,887 signatures. Student has two repeated prepared rows. This comparison cannot infer shared people and does not establish subject-level independence. Cross-dataset metrics demonstrate software behavior on those files. |

Statistical comparisons are exploratory within their stated cohorts. Multiple threshold alternatives are research diagnostics. A fitted score or group statistic does not establish unfair treatment, causal discrimination, or transport to another population. Equalized odds throughout uses the larger of the between-group TPR and FPR ranges. Reference ratios, any averaged gap, and the supported-group sensitivity must be identified by their own definitions.

The reference-based software validation and robustness work is complete. External COMPAS validation remains unavailable under the current data evidence. [Cohort feasibility](phase7-independent-evaluation.md)

## Run the regression tests

~~~
python -m pytest -q tests/test_release_robustness.py tests/test_config.py tests/test_loader.py tests/test_validation.py tests/test_reliability.py tests/test_uncertainty.py tests/test_model_loader.py tests/test_thresholds.py tests/test_phase3.py tests/test_reporting.py
~~~

The recorded Phase 7 run checked the locally retained Phase 4–6 manifests and both frozen model snapshots. The regression tests above run without participant data.
