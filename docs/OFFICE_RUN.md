# Minimal office continuation

Local inference remains stopped. This note does not authorize a local restart.
Keep the name **smallRegNet**: small refers to the adaptation cohort, not the
number of genes or the size of the independent validation dataset.

The agreed first comparison is at N=35, followed by N=5,10,20,35 to show the
small-cohort response. N=50/100 remain prespecified secondary analyses, deferred
from the first pass. No new competitor, architecture, tissue or endpoint is added.
The silver-standard and prediction patients never enter adaptation or tuning.

## Finish only the essential diagnostics first

The default queue now selects ten jobs: prior, silver standard, one fixed
split-half pair (seed2001), and normal-control prior in each tissue. Six of
these ten jobs are already complete. Preserve the two additional completed
BRCA half-split networks; do not discard them or choose splits by performance.
Further repeated split-halves are deferred until a specific reliability question
requires them. This is a prospective workload simplification requested by the PI,
not a change to frozen inference parameters or patient manifests.

Transfer the repository **and the ignored `data/` and `outputs/` directories**.
Git alone does not contain the expression matrices or completed raw outputs.
Completed outputs are checked and reused; interrupted fits restart in a new
attempt folder. They do not resume optimizer state.

On an office machine with the same pinned environment, from the project root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_wp1_batch.py --phase core --workers 1 --retry-failed
OPENBLAS_NUM_THREADS=1 python scripts/summarize_wp1.py --phase core
```

One queue worker runs one four-worker pyHLicorn job at a time. Increase queue
concurrency only if office resources justify it. There is no reason to change
gene counts, supports, inference version or biological parameters for the move.

**Portability resolution:** The runner verifies the pinned pyHLicorn Git commit (`a9b1f5ca...`), all 27 Python sources, and the C source (`comblicorn.c`, SHA256 `8455a064409485b6ef61d2c9a07c953258bc66001654e813253b923ab1fef58e`). On a different OS (e.g. Linux x86_64) or a different native build, the batch runner (`run_wp1_batch.py`) or the standalone script (`python scripts/record_office_provenance.py`) performs a functional check on the native kernel and records host build provenance in `docs/wp1/office_software_provenance.json`. Tampered sources or binaries are strictly rejected. No actual execution on the physical office host has been performed yet.

## Then the smallest useful adaptation pilot

Use the existing ten paired N=35 draws per tissue. Compare full smallRegNet with
the unchanged prior and original2018 NetREX; retain target-only inference,
simple-residual/same-adapter and ungated adaptation as the necessary controls.
Keep prediction on held-out tumors and the tissue-matched normal control simple.
No broad hyperparameter sweep or supplementary method collection is needed.

The core diagnostic report is descriptive: one half-split does not estimate
split-to-split variability. Final model/tuning definitions and the original
pre-comparison protocol gate still need completion; this note is not a claim
that adaptation experiments or the publication are finished.
