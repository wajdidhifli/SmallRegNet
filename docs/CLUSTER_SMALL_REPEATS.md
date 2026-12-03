# Run the small-sample tumor repeats on Lille HPC

The job runs three concurrent lanes for 5, 10, and 20 donors. Each lane
runs the six frozen breast/lung tumor draws (seeds 1002–1004) and allows
six single-threaded NetREX tuning workers at the default allocation. It requests
20 CPUs on one node, 40 GB of RAM and 12 hours. The original NetREX solver is used.
Seed 1001, the reference networks and all existing outcomes are reused.

## Upload and environment

Upload the current project tree, including its local code changes and the
following data and fit artifacts that Git may omit:

- `data/processed/BRCA_expression.npz` and `data/processed/LUAD_expression.npz`
- Git metadata with the original `HEAD` for the frozen-input checks
- `outputs/reference_pairs_cap_v1/`
- `outputs/pyhlicorn_pairs_cap_networks_v1/{BRCA,LUAD}/main/prior/`
- `outputs/pyhlicorn_pairs_cap_networks_v1/{BRCA,LUAD}/main/silver/`
- `outputs/pyhlicorn_013_cutoff_cap_v1_pairs_full/{BRCA,LUAD}/main/silver/`
- `external/netrex/NetREX.py` (the pinned upstream source)

Keep the repository-relative paths. A Linux Python environment with this
project's dependencies, CPU PyTorch, and progressbar2 is required. From
the uploaded repository root, create it if needed:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[models]' progressbar2
bash scripts/run_small_repeats_cluster.sh --check
```

The job uses `.venv/bin/python` by default. Set `SMALLREGNET_PYTHON` to an
absolute interpreter path and export it to the job if you already have
a suitable environment.

Lille's linked Zeus documentation uses Slurm. Submit from the repository
root with `sbatch scripts/run_small_repeats_cluster.sh`. If your front end
uses OpenPBS, use `qsub scripts/run_small_repeats_cluster.sh`. Use your
account's normal project or queue options if the scheduler requires them.

Each lane evaluates its six draws after fitting. Logs are under
`outputs/cluster_small_repeats/<job-id>/`, and summaries under
`outputs/pairs_cap_panel_v1/n{5,10,20}_repeat_evaluation/`. You can submit
the same script again after an interrupted job. It reuses successful fits
and preserves incomplete attempts.

This job covers the unchanged prior, NetREX, gated and ungated SmallRegNet,
and the VAE-free residual control. The new draws omit target-only
pyHLicorn. The N=20 de novo extension can be scored separately with the
reviewed pyHLicorn build. The cluster job does not use the Mac native
extension.
