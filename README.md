# SmallRegNet publication project

Fresh workspace for the v4.1 same-tissue normal-to-tumor study. The supplied
`legacy/` files and external `GRaPE_script/` repository are preserved.

Current stage: **WP1 authorized and underway for the new study**. Data are
downloaded and extracted; patient-disjoint candidate manifests, tested metrics
and source-only inference inputs are prepared. No study networks or comparative
adaptation experiments have been generated. Version control is initialized.

Start with [new-study status](docs/wp1/status.md) and the
[concrete benchmark candidate](docs/wp1/benchmark_protocol_candidate.md).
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
