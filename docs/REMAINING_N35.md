# Remaining N35 fitting jobs

First-pair BRCA/LUAD seed1001 tuning and all-six-method refits are complete and
verified. No independent silver/E endpoint has been opened. The planned N35
set has20 main draws (10 per tissue) and2 unique normal controls;2 are complete,
20 remain. Normal-control seed files reuse the same35 donors, so fit them once.

Run from SmallRegNet:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_remaining_n35.py
python scripts/run_remaining_n35.py --execute
```

The first command is a dry run. The second runs sequentially, skips verified
completed jobs, prepares missing inputs from frozen manifests, performs A-only
tuning and refits all six methods including mandatory target-only pyHLicorn.
It does not evaluate silver/E, choose favorable seeds, alter grids, retrain
reference models or overwrite attempts. Existing completed jobs are checked
against config, cohort/draw, reference and raw hashes before skipping.

This is a long compute batch, potentially more than a day based on first-pair
runtime. Run it in a persistent terminal session. No Codex monitoring is needed.
Do not launch two copies. Partial/failed attempts stop the batch for inspection;
they are not deleted. After diagnosing a failure, an explicit --attempt2 on
the individual driver creates a new attempt. The batch uses the latest attempt
when resumed, preserving earlier failures. Do not automatically retry scientific
failures, change hyperparameters or silently exclude problematic draws.

At completion, all22 job folders have verified tuning selections, six final
method networks and immutable success records. Independent endpoint evaluation,
statistical reporting, smaller-N experiments, essential validation/ablations
and the final manuscript remain separate work. Ten overlapping draws are not
ten independent clinical studies and do not supply confirmatory intervals.
