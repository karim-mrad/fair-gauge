# Local research checkpoint inventory

The application and its tests use the shared FairGauge code from main. The global Model explanation tab is part of that application. The experimental runners live under experiments and are outside the installed package. A version-controlled fingerprint describes both frozen COMPAS baselines without storing participant-level records.

| Material | Storage |
| --- | --- |
| Application source, tests, synthetic example, and research runners | Version control |
| Phase 4 and 5 manifests, checkpoint pipelines, predictions, fold membership, test logs, and figures | Local reports/phase4-development-v1 and reports/phase5-development-v1 |
| Earlier experimental outputs and generated PDF fixtures | Local experiments/results |
| Original baseline inputs, frozen XAI evidence, and archived model replay | Separate standalone research workspace and its artifacts/compas-baselines-v1 snapshot |
| Additional validation datasets, environment wheels, model files, and generated results | Local data/raw, data/processed, reports, and ignored environment directories |
| Older untracked draft documentation and unpublished writing | Local docs and private working folders |
| Credentials and local configuration | Local only |

The archival manifests retain the source hashes, dependencies, run settings, and artifact receipts. Verify Phase 4 and Phase 5 against the originals before using their values. The source report records the historical Git state. Use a new output directory for a fresh experiment after a checkpoint changes the current commit. A digest-checked local artifact can be replayed with its matching dependency environment.

The inherited results contain restricted or unnecessary case-level and binary material. Keep the originals available to the research team. Release bundles can use the synthetic equipment example and instructions for obtaining licensed public inputs from their original sources.
