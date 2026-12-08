# SoftwareX release checklist

FairGauge `1.1.0` is available on GitHub. Use the release and verification records below for the course submission and the deferred SoftwareX manuscript. [GitHub release](https://github.com/karim-mrad/fair-gauge/releases/tag/v1.1.0)

## Completed

| Item | Evidence |
| --- | --- |
| Public source, release tag, and tested wheel | GitHub release `v1.1.0` on commit `30b35ea`. The attached wheel matches the artifact used for the clean-install tests. |
| License and software citation | The source includes the MIT license and the confirmed author order. See [LICENSE](../LICENSE) and [CITATION.cff](../CITATION.cff). |
| Testing and coverage | Windows and Ubuntu passed the hosted suite and the 70% core coverage gate. The clean Windows wheel install passed 352 tests. [Hosted CI](https://github.com/karim-mrad/fair-gauge/actions/runs/47953516492) · [Wheel verification](phase8-release-candidate.md) |
| Public-data examples and reproducibility | Phase 6 specifies datasets, checksums, splits, and a reproduction command for UCI Adult and Student Performance. [Case studies](phase6-scientific-validation.md) |
| Comparison and limitations | Five external tools appear in the comparison. The methodology review records the limitations of archived COMPAS replay and the additional evidence an external evaluation would require. [Tool comparison](software-tool-comparison.md) · [Methodology](phase7-final-validation.md) |

## Remaining

| Item | Action |
| --- | --- |
| PyPI distribution | Use the manual [PyPI publishing workflow](../.github/workflows/publish-pypi.yml) and verify a clean install from PyPI with `python -m pip install fair-gauge==1.1.0`. |
| Permanent archive | Archive the tagged release in Zenodo. Add the version-specific DOI to [CITATION.cff](../CITATION.cff) and the manuscript when issued. |
| SoftwareX manuscript | Resume the deferred draft using the current publisher template. Complete the software availability and citation links, document the two public case studies, and state the external-validation limits. |
| Manuscript author details and declarations | Confirm affiliations, corresponding contact, contributions, funding, competing interests, and any applicable AI disclosure or approvals. |

## Manuscript references

Use the publisher resources to confirm the current template, limits, and supplementary-material instructions when the team resumes the manuscript. [SoftwareX Guide for Authors](https://www.sciencedirect.com/journal/softwarex/publish/guide-for-authors) · [Publisher resources](https://www.elsevier.com/researcher/author/tools-and-resources/research-elements-journals)

The [research inventory](local-research-inventory.md) records where archived evidence was retained. The two public-data examples and aggregate findings are described in the [validation reports](phase6-scientific-validation.md).
