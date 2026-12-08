# Phase 5 independent evaluation status

No compatible independent evaluation cohort was verified. Phase 5 evaluated 3,455 eligible discovery cases through nested cross-validation and saved full-development candidate instances for future evaluation. The 1,482 Phase 4 confirmation cases and 1,235 archived COMPAS cases had zero influence on Phase 5 fitting, selection, or threshold learning.

## Cohorts examined

| Cohort | Evidence and fit |
| --- | --- |
| Georgia NIJ Recidivism Forecasting Challenge | The index event is release to parole supervision. The published inputs use a release-time schema and include information collected during supervision. The population, index date, and predictors differ from Broward pretrial screening. See the official challenge and codebook. |
| Indiana IRAS-PAT, twelve counties | The published study measures misconduct during the pretrial period between release and case disposition, using an IRAS-PAT assessment schema. The official report does not establish access to a case-level two-year endpoint and all 24 Broward predictors. |
| New York State domestic violence court evaluation, ICPSR 34484 | A distinct court population assembled around domestic violence case processing. The distributor restricts data access and requires a data-use agreement and IRB approval or exemption. Neither access nor equivalence of the screening-time inputs was established. |
| Sonoma County pretrial pilot validation | New arrests were measured during the pretrial period. The project linked county and state administrative data. Its official report has a different follow-up definition and does not establish public access to the matched two-year outcome and 24 dated inputs. |

Sources for the assessment are the [official NIJ challenge](https://nij.ojp.gov/funding/recidivism-forecasting-challenge), [NIJ codebook](https://nij.ojp.gov/funding/recidivism-forecasting-challenge-appendix-2-codebook.pdf), [Indiana Office of Court Services study](https://www.in.gov/courts/iocs/files/differential-prediction-report.pdf), [ICPSR 34484 study record](https://www.icpsr.umich.edu/web/NACJD/studies/34484), and [Sonoma County validation report](https://sonomacounty.gov/Main%20County%20Site/General/Sonoma/Sample%20Dept/Divisions/Adult%20Services/Services/A%20Service/_Documents/20210628-Sonoma-Co-Initial-PPT_ENG.pdf).

## Evidence required before independent scoring

1. Identify an independently enrolled cohort with a screening date and recorded rearrest ascertainment for two years. State how incomplete follow-up and custody during observation affect the outcome.
2. Verify access and a reproducible crosswalk for charge degree, prior and juvenile counts, time windows, prior completed custody, and initial custody status from information available at each screening. Document missing or incompatible inputs before viewing scores.
3. Assess person-level disjointness and sufficient support within the intended audit groups. Exact name and birth-date matching in the source research is an imperfect identity check.
4. Verify the recorded fingerprints of the candidate and its feature definitions. Lock the evaluation protocol and its statistical comparisons before inspecting independent outcomes.

These other cohorts could be considered for separate dataset-independent FairGauge demonstrations. Reporting such a study as external validation would require a separate contract matching the outcome, features and index date.
