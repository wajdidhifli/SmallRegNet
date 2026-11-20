# N35 tuning: office compute handoff

The bounded first N35 internal executions completed for BRCA and LUAD.
This is not a complete comparison: NetREX and target-only pyHLicorn remain
mandatory, and no silver/E endpoint has been evaluated.

The A-only tuning implementation is now available. Each draw needs27 native
NetREX fits (9 settings x3 folds), each with2 native bootstraps, plus the same
nine-setting adapter selection budgets. Do not launch all draws before timing
one. Historical breast pyHLicorn reference inference took nearly3 hours;
fast VAE/internal-control execution does not predict external-method runtime.

From the SmallRegNet directory, with the pinned native source/data/reference
checkpoints available and verified for this host, run one tissue at a time:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/tune_n35_draw.py --tissue BRCA
python scripts/tune_n35_draw.py --tissue BRCA --execute \
  --approval docs/wp1_v2/n35_A_tuning_authorization_v1.json
python scripts/tune_n35_draw.py --tissue LUAD --execute \
  --approval docs/wp1_v2/n35_A_tuning_authorization_v1.json
```

The first command is a dry run. The executed jobs use seed1001, A only, and
write immutable attempts in outputs/n35_tuning_v1/{tissue}/main/seed1001.
Inspect per-fold/per-setting solver.log and success.json files. Ctrl-C retains
partial evidence; never delete or overwrite attempts. A new explicit
--attempt value creates a fresh attempt (completed solver fits are not yet
cached across attempts; do not retry a running job).

After the first pair's resource review, another frozen main draw can be
prepared with `python scripts/prepare_n35_target_inputs.py --seed 1002` and
selected with `--seed 1002` on the tuning command. Seeds1001–1010 are fixed;
do not pick favorable seeds. For normal controls, use --study normal_control
with seed1001 only, because all N35 seed files have the same35 donors.

Selection artifacts are selection.json and success.json. No S/E data is used
by this command. These artifacts do NOT contain final all-A method refits,
all six method networks, target-only inference or independent endpoint results.
Those remaining stages must be completed before claiming a finished benchmark.
Native output ranks cannot be used as signed prediction weights. Source models,
node universe, metric definitions and tuning grids remain fixed after results.
No confirmatory patient-level interval is supplied by overlapping draw scores.

## After a verified first-pair selection

BRCA and LUAD seed1001 tuning completed, with all54 native fit outputs and
selection hashes verified. `first_pair_tuning_verified_v1.json` records selected
settings. Do not rerun tuning for this pair. Final all35-patient fits can use:

```sh
python scripts/run_n35_execution_check.py --tissue BRCA \
  --tuned-selection outputs/n35_tuning_v1/BRCA/main/seed1001/attempt_01 \
  --approval docs/wp1_v2/n35_A_refit_authorization_v1.json
```

Repeat with LUAD in both paths. This refits selected per-method settings and
runs the mandatory target-only pyHLicorn baseline; it computes no silver/E
metrics. Outputs go to outputs/n35_refits_v1/{tissue}/main/seed1001/attempt_01.
The target-only stage may be slow; its log is target_only_native/cli.log.
A completed refit contains all six method files and success.json. This remains
one draw per tissue, not the full ten-draw benchmark. Do not overwrite attempts.

## Faster local execution

Use three independent NetREX worker processes with one BLAS thread each. The
parent collects validation predictions by grid index, so completion order has
no effect on scoring, ties or selection. Each worker retains the original
native solver, seed, two bootstraps and its own output directory. The final
NetREX refit and target-only pyHLicorn inference still run sequentially as in
the original driver. The worker default is one for existing callers.

For the two pending normal controls following the four-draw pilot:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_remaining_n35.py --normal-controls-only --netrex-workers 3
python scripts/run_remaining_n35.py --normal-controls-only --netrex-workers 3 --execute
```

The first invocation previews the scope. The second runs only those two
same-tissue control draws. Use a single batch invocation. Completed jobs are
verified and reused, and incomplete attempts are preserved for inspection.
A single draw can also use `--netrex-workers 3` with `tune_n35_draw.py`.

On the study Mac, three settings on archived BRCA seed1001 fold1 data took
57.2 s sequentially and 22.9 s with three workers (2.49x) with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The benchmark used retention .6,
total-edge ratios 1.0/1.2/1.5, two native bootstraps and a four-iteration cap
solely for timing. Serial and parallel rank and per-bootstrap prediction CSVs
matched byte for byte, and the in-memory predictions matched exactly.
The production budget remains 1000 iterations. This is a bounded tuning
benchmark, so full-draw speed and scaling to higher worker counts are unmeasured.
The 72-test suite passed. The accumulated saved durations include wall time,
which can include laptop sleep. They should be read as stage breakdowns and
not forecasts of active computation.
