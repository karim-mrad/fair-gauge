# Phase 4 independent evaluation feasibility

**Compatible independent cohort confirmed: none. External validation remains pending.**

The Phase 4 pipelines predict recorded rearrest within two years from information available at Broward County pretrial screening. Independent evaluation needs a separate enrollment cohort with a screening index date, adequately observed two-year outcomes, and an independently reproducible definition of each predictor at that date. Record linkage should rule out overlapping people across cohorts, and the protocol should state how censoring, different jurisdictions, and missing histories will be handled. Predictor names alone do not establish equivalence of feature definitions or availability.

## Georgia NIJ recidivism forecasting data

The official study covers people released to discretionary parole in Georgia in 2013–2015. The index event is release to community supervision and the official outcome is a new arrest after supervision starts. The local CSV header has release-age bands, categorized arrest and conviction counts, variables accrued during supervision, and first-, second-, and third-year arrest fields. That header was checked without reading case records. A two-year endpoint might be constructed for a new release-time study, given adequate follow-up, but the timing origin, population and usable inputs differ. The dataset does not provide the matching Broward screening features or the raw dated jail and prison histories needed to reproduce a frozen Phase 4 pipeline. Post-release supervision variables would also be future information for a release-time predictor. No NIJ data were scored or used in model selection. [Official NIJ challenge](https://nij.ojp.gov/funding/recidivism-forecasting-challenge), [NIJ codebook](https://nij.ojp.gov/funding/recidivism-forecasting-challenge-appendix-2-codebook.pdf)

## ProPublica Broward records

ProPublica documents the public COMPAS release as a Broward County cohort assessed in 2013–2014. The extra arrest-history records have no independently verified enrollment or person-level disjointness from this cohort. They can supply linked histories under documented temporal restrictions. They are insufficient evidence of a separate evaluation cohort. The 1,235 archived COMPAS rows already evaluated by the two frozen baselines remain a historical replay set. [ProPublica methodology](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm), [Original analysis repository](https://github.com/propublica/compas-analysis)

## Requirements before external scoring

1. Document provenance, data access, index date, outcome ascertainment and cohort inclusion before accessing outcomes.
2. Match the raw feature definitions to the locked pipeline schema and verify historical events precede the index date. Record any schema gaps before evaluation.
3. Assess cohort and person overlap with an independently governed linkage method and retain denominator warnings for small groups.
4. Verify the model hash and use the frozen preprocessing, calibration and cutoff. Record any transportability checks separately from performance on the published frozen candidate.
