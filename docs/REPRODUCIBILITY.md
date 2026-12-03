# Reproducing the Manuscript Analyses

This guide summarizes how to verify and reproduce the experiments reported in:

> *SmallRegNet: gene regulatory network adaptation in small transcriptomic cohorts using variational autoencoders and prior-guided learning*

## 1. Environment & Public Data Sources

Install the package with inference and test dependencies:

```bash
pip install -e ".[inference,dev]"
```

Run scripts with deterministic single-thread BLAS settings matching the benchmark protocol:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

Public external resources used by the pipeline (ignored by Git under `data/` and `external/`):

- **Transcriptomic expression:** UCSC Toil RNA-seq Recompute Compendium (`GTEx` normal breast/lung, `TCGA-BRCA`, `TCGA-LUAD`), <https://xenabrowser.net/datapages/?host=https%3A%2F%2Ftoil.xenahubs.net>
- **Curated interaction validation:** CollecTRI v2.0, <https://zenodo.org/records/8192729>
- **Reference & de novo GRN inference:** `pyhlicorn==0.1.3` (<https://pypi.org/project/pyhlicorn/>, <https://github.com/wajdidhifli/PyHLicorn>)
- **Comparator:** NetREX (<https://github.com/ncbi/NetREX>), placed under `external/netrex/`

Committed patient pools (`A`, `S`, `E`, `normal_reference`), adaptation draw manifests (`N = 5, 10, 20, 35, 50, 100`), node universes (`manifests/adaptation_pairs_cap_v1/`), and SHA-256 verification manifests (`manifests/wp1_v2/freeze_index.json`) ensure strict disjoint donor separation across reference, adaptation (`A`), silver-standard (`S`), and held-out expression (`E`) pools.

---

## 2. Package Verification & Automated Reproduction Suite

Run the full test suite:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -v
```

When local `data/processed/` caches and reference checkpoints are present, `tests/test_smallregnet_package.py` verifies exact reproduction of the archived `N = 35` adapted weights (`rtol=1e-12`) and Table 2 mean `nAP` values:

- **Primary SmallRegNet (Ungated VAE + Intercept):** `0.03040` (BRCA), `0.04434` (LUAD)
- **Uniform anchor (VAE-free + Intercept):** `0.03119` (BRCA), `0.05005` (LUAD)
- **Raw residual (Intercept):** `0.02742` (BRCA), `0.04532` (LUAD)
- **Gated VAE (Intercept):** `0.01617` (BRCA), `0.01972` (LUAD)
- **Gated reference residual (Intercept):** `0.01631` (BRCA), `0.02002` (LUAD)

---

## 3. Manuscript Experiment Scripts

### Reference CVAE Training (`Section 2.3.2`)

Frozen protocol settings (`configs/n35_pairs_cap_followup_v1.json`):
- `prior_std = sqrt(0.1)` (τ<sup>2</sup> = 0.1), `initial_observation_std = 0.1`, `encoder_mode = "free"`
- `steps = 10000`, `learning_rate = 1e-3`, 200-step linear KL warm-up, analytic expected ELBO, profiled observation variance MLE (`noise_optimizer = "profiled_mle"`)

```bash
python scripts/train_reference_v1.py --tissue BRCA --study main --config configs/n35_pairs_cap_followup_v1.json --preflight docs/wp1_v2/n35_preflight_v4.json --series reference_pairs_cap_v1
python scripts/train_reference_v1.py --tissue LUAD --study main --config configs/n35_pairs_cap_followup_v1.json --preflight docs/wp1_v2/n35_preflight_v4.json --series reference_pairs_cap_v1
```

### Methodological Ablations at `N = 35` (`Table 2`, `Table 6`, `Table 7`)

```bash
python scripts/run_n35_intercept_discrepancy_ablation.py
python scripts/run_n35_gated_intercept.py --scoring vae
python scripts/run_n35_gated_intercept.py --scoring reference-residual
python scripts/run_n35_encoder_mask_ablation.py
```

### Cohort-Size Panel (`N = 5` to `100`), Ridge Controls & Uniform-Anchor Sensitivity (`Fig. 4–5`, `Table 5`, `Tables 8–9`)

```bash
python scripts/run_final_adapter_regression.py --task 2
python scripts/run_final_adapter_regression.py --task 3
python scripts/run_intercept_validation.py
python scripts/run_uniform_anchor_size_panel.py
python scripts/run_uniform_anchor_wider_grid.py
```

### Reference Rewiring, Donor-Pairing Shuffles, NetREX & CollecTRI (`Table 3`, `Table 4`, `Table 10`, `Appendices C–D`)

```bash
python scripts/validate_rewired_prior.py
python scripts/diagnose_donor_pairing.py
python scripts/run_netrex_budget_sensitivity.py
python scripts/evaluate_curated_interactions.py
```

### Verifying `pyHLicorn` Build Provenance

```bash
python scripts/record_office_provenance.py
```
