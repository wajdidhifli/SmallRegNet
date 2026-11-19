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
