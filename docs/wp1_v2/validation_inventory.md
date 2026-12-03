# Active publication validation inventory

Snapshot on 21 November 2026. The active pairs-cap workflow has 16 completed all-method refits out of 22. The latest evaluated snapshot contains 15. The additional completed fit is lung normal-to-tumor at N=10. Breast normal-to-normal N=10 target-only inference was active at inspection.

| Available material | Location | Reuse |
|---|---|---|
| Patient draws, source features, scaler statistics | manifests/wp1_v2/ | Verify same-tissue membership, disjoint pools, draw overlap and shared features |
| Reference-supported node lists and VAE checkpoints | manifests/adaptation_pairs_cap_v1/ and outputs/reference_pairs_cap_v1/ | Recompute scores and matched-numerator ablations |
| Frozen adaptation and inference configurations | configs/n35_pairs_cap_followup_v1.json and configs/wp1_pairs_cap_v1.json | Reuse solver, fold and grid settings |
| Tuning selections, folds, fitted method matrices and selection records | outputs/n35_pairs_cap_tuning_v1/ and outputs/n35_pairs_cap_refits_v1/ | Matched-budget precision, density, weight changes, and comparator provenance |
| Registered silver networks and split-half diagnostics | outputs/pyhlicorn_pairs_cap_networks_v1/ and outputs/n35_pairs_cap_diagnostics_v1/results.json | Silver prevalence and repeatability |
| Verified descriptive outcomes | outputs/pairs_cap_panel_v1/snapshots/completed_15/results.json | Existing per-draw results and manuscript numbers |
| Paper and publication figures | manuscript/elsevier/ | Update after approved analyses |

The new uniform-anchor, matched-numerator and predictive-control comparisons require new adapter or regression fits. The structural sensitivity analysis uses existing matrices. No additional pyHLicorn inference, reference VAE training or NetREX fits are needed for the proposed N=35 validation.
