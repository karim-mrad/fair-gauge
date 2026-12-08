# Phase 6 scientific validation

FairGauge exercised three audit entry points on two additional licensed datasets. The same external prediction vector and trusted fitted import gave identical row, decision, score, accuracy, and group-gap results. This is evidence about the software across data schemas and model families. COMPAS prediction-model validation requires a separate compatible cohort.

## Consolidated evidence matrix

| Capability | Implementation and validation | Boundary |
| --- | --- | --- |
| Fairness metrics and group construction | Counts, rates, and gap signs audited against independent counts and Fairlearn. Phase 2 compared 966 Fairlearn/scikit-learn, 494 AIF360, and 252 Aequitas scalar values. Defined estimates agreed within 10⁻¹². | A zero denominator yields an undefined rate. The selected cohort, target and group mapping determine the estimates. |
| Subgroup and intersectional analysis | Phase 2 verified sparse and missing-group cases. Phase 6 preserved ten race-by-sex groups on Adult’s official test and four sex-by-school groups on Student’s holdout. | Estimates for small groups remain imprecise. The workflow does not assign new demographic labels. |
| Statistical uncertainty | Phase 1 checked 390 Wilson intervals and 4,065 Newcombe intervals. Phase 2 tested gap interval coverage in known binomial populations. Phase 3 added adjusted exact gaps alongside simultaneous bootstrap. | Confidence levels describe the specified repeated-sampling method. Selection, dataset shift and incomplete outcomes can add uncertainty beyond the intervals. |
| Local and global explanations | Frozen original logistic replay verified signed log-odds evidence. Fitted workflows use exact or sampled, single-reference probability Shapley contributions. Phase 6 verified 48 local residuals and 48 global sample slots. | Reference, sample coverage and attribution budget matter. Approximate contributions can reconstruct a score while individual feature allocations remain uncertain. |
| Adaptive attributions and feature dimensions | Exact-subset oracle and larger-budget checks in Phases 1–2. Phase 3 regression fixtures cover up to 80 raw features, mixed preprocessing and a contribution on feature 72. | Resource budgets limit expensive estimate refinement. A different reference can change rankings. |
| Scale and execution | Phase 2 measured about 1.5–1.6 s for 200,000 synthetic records with one or three variables used for grouping. Phase 6 audited 16,281 supplied rows in 0.146–0.179 s across three models. | Timings describe those Windows runs and settings. Individual and aggregate attribution costs depend on model complexity and input width. |
| Trusted import and reproducible runs | Phase 6 pinned both archives and inspected local checked .skops types and file digests. A fresh repeat reproduced scores, labels, audit points and explanations for six fitted comparisons and two supplied boosting audits. | Same supported class, named inputs, and compatible scikit-learn version are required. Runtime and serialized file bytes can vary. |
| Technical and plain-language display | The local case and global summary tests check both views, evidence provenance and unavailable feature explanations. Phase 6 exercised these API paths using 10 and 15 input features. | Supplied scores and labels support decision tracing. Fitted feature effects require a compatible model and its inputs. |
| Thresholds and exports | Phase 2 compared 81 rate rows and 66 disparity rows across PDF and JSON. Phase 6 cross-checked selection counts at 0.35 and 0.65 and opened both PDF files and chart ZIPs. | A threshold comparison leaves the baseline audit in place. The PDF rounds display values. |

## Cross-dataset protocol

The pinned UCI Adult files contain 32,561 training rows and 16,281 official test rows. FairGauge fit each model after its seeded 80/20 split of the training file. The training workflow audited its own 6,513-row holdout. Trusted import and supplied predictions used the same official test observations. The outcome is recorded income above USD 50,000. Ten inputs exclude race, sex, the census weight, and duplicate education information. The original 48,842 rows contained 2,809 missing occupation values, 2,799 missing workclass values, and 857 missing country values. The standard fitted imputation and encoding paths handled them. This audit does not estimate census-weighted population gaps. [Adult data and citation](https://doi.org/10.24432/C5XW20)

The Portuguese-language file from Student Performance contains 649 observations. The positive outcome is a final recorded grade of at least 10 out of 20. Fifteen inputs exclude earlier grades, absences, sex and school. The audit uses sex and school as grouping variables. One 130-row seeded holdout is shared by the training, import and supplied-prediction workflows. The source has no missing values in selected features, and 84.59% of records meet the target. School is a recorded sampling stratum here. Separate performance estimates for unseen schools would need another design. [Student Performance data and citation](https://doi.org/10.24432/C5TG7T)

Both datasets carry CC BY 4.0 according to their UCI records. The archive fingerprints, outcome transformations and settings are preserved in the results. The release instructions point to the authoritative distributions. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Evaluation file | Model | Audited rows | Accuracy | Intersection equalized-odds gap |
| --- | --- | ---: | ---: | ---: |
| Adult official test | Logistic regression | 16,281 | 85.14% | 80.00 pp |
| Adult official test | Decision tree | 16,281 | 81.75% | 43.75 pp |
| Adult official test | Random forest | 16,281 | 84.54% | 36.67 pp |
| Student internal holdout | Logistic regression | 130 | 85.38% | 37.50 pp |
| Student internal holdout | Decision tree | 130 | 78.46% | 23.81 pp |
| Student internal holdout | Random forest | 130 | 83.85% | 37.50 pp |

These performance results describe their specified evaluation files. The all-intersection gap can be driven by a group with a very small outcome denominator. The exported audit carries the original counts and warnings. Researchers should examine those values before drawing comparisons.

## Compatibility and workflow

- Logistic regression, decision trees and random forests completed both fitted entry points. The maximum direct reconstruction error was 2.22 × 10⁻¹⁶. Global summaries recorded sample size, ranking and approximation status. Imported and trained predictors use different default reference rows, so rank equality across these modes is not an invariant.
- Locally fitted Gradient Boosting classifiers were rejected by the fitted workflows with their supported-family message. Their probabilities and labels could still be audited through the existing-prediction workflow. This tests a clear evidence boundary with a real model.
- On each dataset, the two alternate cutoffs were independently counted from the supplied score. JSON matched the audited object after serialization. The Adult logistic example produced a 17-page report and three chart PNGs. Timings, model metadata and group counts for each run are in the results.
- A practical research workflow is to compare the full subgroup audits and their uncertainty, use global and local score evidence to form a hypothesis, then change the threshold or evaluate a matched policy on separate development folds. The Phase 5 two-point policy brought the supported race equalized-odds gap from 38.56 to 4.12 points. Its all-race gap was 66.67 points in both runs. The subgroup errors moved in different directions. This shows the value of retaining all observed groups, presenting a supported comparison separately, and checking event counts before interpreting a gap reduction.
- Phase 4’s strongest tuned candidate did not exceed the matched 24-feature logistic baseline on reserved development data. Phase 5’s class-weighted comparison remains statistically uncertain. These negative and inconclusive findings are part of the case studies. No usability or participant study was conducted.

## Reproduce

The tables above come from the earlier Phase 6 run, which used seed 6091. The case-study script now uses seed 42 for every study, and its recorded results are in `experiments/case_studies/expected/public.json`.

Run from a Git clone of FairGauge with the development dependencies installed. The manifest records the source commit. Use `--download` to retrieve checksum-pinned UCI files on the first run and omit it to reuse cached archives. [Installation](../README.md#installation)

~~~
python -m experiments.case_studies --study public --download
python -m pytest -q tests/test_phase3.py tests/test_workflows.py tests/test_model_explanation.py tests/test_fitted_explainability.py tests/test_reporting.py
~~~

The observed focused run passed 72 tests. The fresh experiment repeat matched six supported model runs and both gradient score audits. Each successful run writes results and an artifact manifest. The original checkpoint also verified the two historical baselines, 94 Phase 4 outputs and 1,585 Phase 5 outputs before and after execution.
