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

**Portability check:** the runner currently checks the exact installed Python
sources and native-binary hashes recorded on this Mac. A Linux machine or a
different native build needs its build provenance recorded and the runtime
check adapted before use; do not bypass that check or claim the commands are
already tested on the office machine. No office deployment has been performed.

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
