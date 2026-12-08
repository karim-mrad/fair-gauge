# SoftwareX release checklist

Reviewed on 2026-12-02. The last verified Windows wheel is 1.1.0.dev0. The paper is a private Original Software Publication draft for author review. No public release is implied by this checkpoint.

## Source for submission requirements

The publisher's Research Elements page links to the SoftwareX Original Software Publication template. The official LaTeX and Word files were retrieved and fingerprinted. The Word template identifies version 6, March 2026. Its LaTeX counterpart specifies a short abstract, code metadata C1–C8, five named main sections, numbered references, a 4,000-word and six-main-text-page template limit, and a maximum of six figures. The draft uses a 97-word abstract, six keywords, two figures, and a word budget below 3,000 to leave room for a stricter live guide.

The live SoftwareX Guide for Authors returned HTTP 403 through the available access route. Its current limits, approved software-license list, submission-form requirements, and optional or required supplementary files need final verification. The downloadable publisher template confirms the GitHub, README, and code-license requirements used here. [Publisher journal resources](https://www.elsevier.com/researcher/author/tools-and-resources/research-elements-journals) · [SoftwareX OSP LaTeX template](https://legacyfileshare.elsevier.com/promis_misc/softwarex-osp-template.tex) · [Guide for Authors](https://www.sciencedirect.com/journal/softwarex/publish/guide-for-authors)

## Readiness

| Item | Status | Evidence or owner action |
| --- | --- | --- |
| Package source and desktop functionality | Verified locally | Isolated Windows wheel, native module startup, offline audit, export and installed desktop tests. |
| Version and environment | Verified for a local candidate | Version 1.1.0.dev0, pinned CPython 3.14 validation dependencies, wheel hash and retained logs. Release numbering and supported platform claims need owner review. |
| Software-focused evidence | Verified within stated scopes | Reference metric calculations, synthetic stress cases, public schema portability, and negative or inconclusive development results appear in the validation reports. |
| Independent COMPAS model evaluation | Blocked on a compatible cohort | Keep the manuscript's external-validation limit. Public case studies illustrate the workflow. |
| Original Software Publication draft | Ready for author review | The private copy follows the publisher template headings and numeric reference style. Code links and author fields remain pending. |
| GitHub code URL and permanent version snapshot | Requires owner approval | Publish a reviewed commit and choose the tag or archival record. Verify the link publicly before handoff. |
| Software license | Requires owner and contributor agreement | Confirm ownership and choose a license accepted by the current journal. Add the publisher-requested Licence.txt after approval. |
| Authors, institutions and corresponding support contact | Requires author input | Supply verified names, order, affiliations, and contact details. |
| CRediT, funding, interests, AI disclosure and applicable approvals | Requires author input | Review and confirm each declaration. The author draft identifies actual AI assistance without assigning researcher responsibilities. |
| Software and data availability | Drafted | Link the release and cite original datasets. Approve every file included in the final deposit. Released examples use synthetic or appropriately licensed inputs. |
| Optional or required supplementary materials | Recheck live submission resources | Two aggregate figures and local reproducibility receipts are prepared. Confirm artwork requirements and upload forms before submission. |
| Teammate coordination | Requires project owner review | Agree on release scope, author roles, eligibility of teammate code, and branch integration. The last remote-main check matched the current shared base. |

## Publication strategy after approval

1. Review the local checkpoints together with the teammate and confirm which evidence and documentation can be public. Keep historical model artifacts, personal records, workbench output, and the unpublished manuscript private.
2. Confirm software ownership and licensing, fill the code and data availability entries, and check the live author guide. Prepare the license and author statements before making a public version.
3. Publish the approved source branch and use the team's normal review process to integrate it. Tag the reviewed release and verify the version permalink, installation instructions, licensing text and inclusion of the synthetic demo.
4. Archive the fixed version and public reproducibility materials with an approved persistent identifier if required or desired. Confirm any remaining submission forms and the exact source archive contents before sending the manuscript.

## Eligible local materials

- [Inventory of private outputs and reproducible sources](local-research-inventory.md)
- [Scientific validation matrix and public use cases](phase6-scientific-validation.md)
- [Validation limits and population overlap checks](phase7-final-validation.md)
- [Windows package and deployment guidance](phase8-release-candidate.md)
- [Package validation pins](../requirements/windows-314-validation.txt)
