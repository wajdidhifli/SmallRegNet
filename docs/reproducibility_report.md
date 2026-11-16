# WP0 reproducibility report

2026-11-16. Evidence is local and empirical; this is not a completed publication
benchmark. Original networks, inputs, source and saved figures were not edited.
Post-audit SHA-256 verification confirms all 600 inventoried files are unchanged
(`audit/preservation_check.json`).

## Environment and execution

Python 3.12.9, macOS arm64, torch 2.5.1, NumPy 2.0.2, pandas 2.2.3,
SciPy 1.15.2, scikit-learn 1.6.1, pytest 8.3.4. Exact package versions,
hardware/platform, commands, timestamps and source Git state are recorded in
`audit/environment.json`. Audit ran with OPENBLAS/OMP threads set to 1;
no GPU training or expensive sweeps were requested. Installed dependencies
were used without package installation.

Source repository HEAD is `4675380` (full hash in environment JSON), with modified
`.gitignore`, `compute_utils.py`, `grn_compare.py`, `result_real_data.ipynb`,
`smallRegNet/src/finetune_en.py`, and untracked network/data folders. Reproduction
is tied to SHA-256 content hashes of **600** supplied files, not HEAD alone.
The new SmallRegNet workspace had no `.git` directory at audit start.

Run the read-only artifact replay from the new workspace:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python scripts/audit_legacy.py
```

The script streams the original network JSON, reconstructs the notebook's
summed signed matrices over its exact common feature universe, loads saved
local N=35 delta caches, and executes the original metric functions through
AST extraction to avoid package side effects. It writes separate audit outputs.
No original network inference or adaptation training occurs. `audit/run.log`
contains the original run output.

## Replayed real-data numbers

All 20 N=35 rows (five methods × two encoders × two gating settings) reproduce
seven saved metrics with maximum absolute error **1.942890293094024e-16**.
Use 1e-12 absolute tolerance for same-environment replay. Full precision data:
`audit/replayed_N35.csv`. Normalized AP values:

| Encoder | Gate | Prior | Anchored gradient | Uniform anchor | Pruned |
|---|---|---:|---:|---:|---:|
| masked | z=0.5 | .057961 | .051616 | .057943 | .050466 |
| masked | all | .057961 | .051575 | .053435 | .051384 |
| free | z=0.5 | .057961 | .053434 | .057943 | .050683 |
| free | all | .057961 | .051577 | .053435 | .053066 |

The evaluation network compared to itself yields approximately 1.0, as expected;
this oracle row is a metric sanity check. None of the adaptations improves on
the prior. No inferential uncertainty is available from this single draw.
These are supplementary cross-tissue results, not the proposed BRCA/LUAD study.

Status: **exact saved-artifact/metric reproduction**, not independent fit
reproduction. Saved VAE objects/checkpoints for these runs were not found;
cache keys lack complete source/input provenance. Other N values and the
score-vs-shift table were inventoried, not independently retrained or replayed.

## Behavior checks and tests

`audit/behavior_checks.json` records a CPU tensor check with torch seed 9:

- Observation-noise gradient is `None`; one Adam step leaves -4.5999999046
  unchanged. This verifies a code defect rather than a numerical tolerance issue.
- A vector of ten zero perturbation scores flags five genes.
- Constant all-zero edge predictions yield AP_norm=0; perfect predictions 1;
  an empty evaluation network yields NaN. All-positive truth also returns NaN
  by direct code inspection. Ranking signs are ignored; equal scores are handled
  by sklearn AP, not arbitrary rank order. Explicit signed/self-edge policies,
  nonfinite-input guards and calibration are not supplied.

Original legacy tests were run without changes, using a writable temporary CWD:

```sh
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/smallregnet-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider /Users/wajdi.dhifli/Desktop/GitHub/SmallRegNet/legacy/test_grn_autoencoder.py /Users/wajdi.dhifli/Desktop/GitHub/SmallRegNet/legacy/test_statistical_validation.py
```

Result: **2 failed, 6 passed, 20 warnings in 14.25 seconds**.
`audit/legacy_pytest.log` retains failures and warnings. Mask test fails because
`F` is only imported in the script main path, not pytest import scope. Config
integration fails on relative `config.yaml` from the temporary CWD. This is a
working-directory portability failure, not proof its YAML is invalid. Several
tests return values instead of asserting: notably the permutation test returns
`False` and still passes pytest. Passing counts do not establish statistical
validity. Sources were not patched to turn failures green.

## Simulation and manuscript reproduction status

`script_dhifli.ipynb` has 48 cells and 27 executed code cells with saved outputs.
It imports `src.models.GRaPE_autoencoder`, `src.models.GRaPE_VAE` and
`src.simulation.simulation_data`; those paths are absent in the supplied root
`src/`. Renamed modules under `smallRegNet/src/` are not an exact substitute.
It is **not reproducible as supplied** without recovering historical sources.
No fresh 3000-epoch fit was attempted on an assumed substitute.

The manuscript noise table agrees textually with saved notebook cell 26
(VAE AUROCs .9993/.9886/.9936/.9586/.9950); this is a saved-output match only.
Saved subtle-shift results include AUROC .2157 at multiplier .8 and .4664 at
1.2, which do not support a general subtle-shift success claim. Cell 22 saves
mean latent correlation .293, whereas the draft reports .884. Cell 23 reports
different decoder-path MSEs (4.2940 versus 1.8006).

Saved r=.7115 and AUROC/AUPRC=1 reproduce as **text**, not validated calculations:
cell 45 constructs disease truth from detected flags, making the subsequent
evaluation circular. The draft's N=25 comparator prose (.287 vs .177) also
contradicts its table (.876 vs .115). No matching executed comparator table is
present in the real notebook. These claims remain unverified and must be removed
or replaced with independently validated results in the new manuscript.

The January AE checkpoint loads with `torch.load(..., weights_only=True)`;
it contains a 100×20 mask, encoder/decoder weights and deltas, and training
history (`audit/checkpoint_summary.json`). No config, source hashes, patient
IDs or evaluation dataset are embedded. Loadability is not scientific reproduction.

## pyHLicorn and comparators

`pyhlicorn --version` returns 0.1.2; `--help` succeeds. The installed package's
27 Python files match the clean checkout
`/Users/wajdi.dhifli/Desktop/GitHub/PyHLicorn` at
`a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda`. This establishes source correspondence,
not that this commit produced the old networks. The local package metadata
does not contain `direct_url.json`. Exact source comparisons and available test
files are recorded in `audit/pyhlicorn_provenance.json`. No new inference ran.

Existing `netrex/netrex.py` implements `CFNetREX`, not the mandatory 2018 NetREX.
`grn_compare` labels its CF wrapper “NetREX”; the real notebook's actual METHODS_3
omits it despite introductory prose. `run_netrexcf(E_Tg,W_prior_TR,...)` accepts
target×sample expression and target×TF prior, returning target×TF weights.
The wrapper imports `CFNetREX` from `netrex`, but this folder is a namespace
without an exporting `__init__.py`; the implementation is `netrex/netrex.py`.
The top-level compatibility import also needs path setup. Static wiring is
insufficient to establish executable comparator parity. No comparator was
installed or run. Claims in its comments of exact published equivalence were
not independently established in WP0.

Full simulation training, full real-data retraining, historic network generation,
patient provenance, data licenses and manuscript headline comparator superiority
are **not reproduced**. No approximate reproduction is passed off as exact.
