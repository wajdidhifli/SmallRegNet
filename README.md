# SmallRegNet publication project

Fresh workspace for the v4.1 same-tissue normal-to-tumor study. The supplied
`legacy/` files and external `GRaPE_script/` repository are preserved.

Current stage: **WP1 inference stopped at the PI's request**. Eight diagnostic
networks are complete; partial outputs/logs are preserved. Do not restart local
runs without instruction. Version 2
uses female normal breast → female BRCA and normal lung → LUAD, with separate
tissue-matched normal controls. Manifests and the max-coreg2 pyHLicorn settings
were committed before inference. Comparative adaptation has not started.

Start with the [active protocol amendment](docs/wp1_v2/amendment.md) and
[frozen cohort summary](docs/wp1_v2/cohort_summary.json).
Runtime progress is recorded in `outputs/wp1_v2/batch/status.json`.
For the simplified first pass and office handoff, see [Office run](docs/OFFICE_RUN.md).
The [earlier benchmark candidate](docs/wp1/benchmark_protocol_candidate.md)
remains a review document; version 2 supersedes its cohort/inference choices.
Legacy [audit evidence](docs/reproducibility_report.md) is historical context;
old results do not define the new study.

Scientific scope remains the supplied
[decision record](smallregnet_launch_v4_1/DECISION_RECORD.md) and
[working benchmark protocol](smallregnet_launch_v4_1/benchmark_protocol.md).
The protocol is not yet frozen or approved for confirmatory comparisons.

Reproduce the read-only audit from this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python scripts/audit_legacy.py
```

This reads the supplied local pickle caches and hashes source artifacts; use
only the trusted local research folder. It does not retrain models. Full saved
environments, hashes, replayed metrics and test logs are in `docs/audit/`.

No legacy numerical claim is adopted as a new-study result. Main evaluation is
prespecified at N=35 for BRCA and LUAD, with NetREX mandatory and the inferred
tumor evaluation networks described as silver standards.
