# SmallRegNet

[![PyPI version](https://img.shields.io/pypi/v/smallregnet.svg?v=0.1.1)](https://pypi.org/project/smallregnet/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

**SmallRegNet** is a Python package and reproducible study repository for **gene regulatory network (GRN) adaptation in small transcriptomic cohorts** using conditional variational autoencoders (CVAEs) and prior-guided learning.

---

## Method Overview

When adapting a tissue-matched reference GRN <i>W</i><sub>0</sub> ∈ ℝ<sup><i>g</i> × <i>p</i></sup> (<i>g</i> target genes, <i>p</i> transcription factors) to a small target cohort of <i>N</i> ≪ <i>p</i> donors, SmallRegNet combines:

1. **Reference Conditional VAE (<i>D</i><sub>0</sub>):** A conditional Gaussian prior <i>p</i>(<i>z</i> | <i>r</i>) = 𝒩(<i>r</i>, τ<sup>2</sup><i>I<sub>p</sub></i>) (τ<sup>2</sup> = 0.1) centered on measured TF expression <i>r</i>, paired with a linear Gaussian decoder <i>p</i><sub>θ</sub>(<i>x</i> | <i>z</i>) = 𝒩(<i>W</i><sub>dec</sub><i>z</i>, σ<sup>2</sup><i>I<sub>g</sub></i>) constrained to the reference network support mask <i>M<sub>ij</sub></i> = <b>1</b>(|<i>W</i><sub>0,<i>ij</i></sub>| > 10<sup>−6</sup>).
2. **Probabilistic Discrepancy Scoring:** Marginalizing <i>z</i> yields the gene-level predictive variance <i>v<sub>i</sub></i> = τ<sup>2</sup>‖<i>W</i><sub>dec,<i>i</i>:</sub>‖<sub>2</sub><sup>2</sup> + σ<sup>2</sup> and normalized target discrepancy score <i>S<sub>i</sub></i> = (1 / (<i>N v<sub>i</sub></i>)) ∑<sub><i>a</i>=1..<i>N</i></sub> [<i>x<sub>ai</sub></i> − (<i>W</i><sub>dec</sub><i>r<sub>a</sub></i>)<sub><i>i</i></sub>]<sup>2</sup>.
3. **Prior-Anchored Adaptation with Unpenalized Intercept:** For each target gene <i>i</i>, SmallRegNet solves the weighted quadratic objective around <i>w</i><sub>0<i>i</i></sub> = <i>W</i><sub>0,<i>i</i>:</sub><sup>⊤</sup>:

   ```text
   min_{δ_i, α_i}  ||e_i − α_i 1_N − R δ_i||_2^2 / (N g)  +  (μ_i / 2) δ_i^T D_i δ_i,    e_i = X_{:i} − R w_{0i}
   ```

   with μ<sub><i>i</i></sub> = μ<sub>0</sub> / (log(1 + <i>S<sub>i</sub></i>) + ε) (or constant μ<sub><i>i</i></sub> = μ<sub>0</sub> for the **VAE-free uniform-anchor variant**) and <i>D<sub>i,jj</sub></i> = (|<i>W</i><sub>0,<i>ij</i></sub>|<sup>1/2</sup> + ε)<sup>−1</sup>.
4. **Exact Patient-Space Optimization:** Using the centering matrix <i>H</i> = <i>I<sub>N</sub></i> − <b>1</b><sub><i>N</i></sub><b>1</b><sub><i>N</i></sub><sup>⊤</sup> / <i>N</i> and the Woodbury matrix identity, the <i>p</i>-dimensional linear system reduces exactly to an <i>N</i> × <i>N</i> patient-space solve per target batch, with μ<sub>0</sub> selected via 3-fold stratified masked-gene cross-validation within the adaptation cohort.

---

## Installation

Install the core package from PyPI:

```bash
pip install smallregnet
```

Optional extras:

- **Reference / silver-standard inference via [pyHLicorn](https://pypi.org/project/pyhlicorn/)** (GPL-3.0-or-later):
  ```bash
  pip install "smallregnet[inference]"
  ```
- **Development and testing tools**:
  ```bash
  pip install "smallregnet[dev]"
  ```

From a local clone of this repository:

```bash
git clone https://github.com/wajdidhifli/SmallRegNet.git
cd SmallRegNet
pip install -e ".[dev]"
```

---

## Quickstart

**Shape conventions:**
- `prior_weights`: shape `(n_targets, n_regulators)` (<i>W</i><sub>0</sub> ∈ ℝ<sup><i>g</i> × <i>p</i></sup>)
- `regulators`: shape `(n_samples, n_regulators)` (<i>R</i> ∈ ℝ<sup><i>N</i> × <i>p</i></sup>)
- `targets`: shape `(n_samples, n_targets)` (<i>X</i> ∈ ℝ<sup><i>N</i> × <i>g</i></sup>)

### 1. Primary SmallRegNet (CVAE Discrepancy + Unpenalized Intercept)

```python
import numpy as np
from smallregnet import SmallRegNet

# Fits ReferenceVAE on the reference cohort (r_ref, x_ref), selects mu0 via
# 3-fold masked-gene CV on (r_adapt, x_adapt), and solves the exact patient-space system.
model = SmallRegNet(scoring="vae", intercept=True, gated=False)
model.fit(prior_weights, r_ref, x_ref, r_adapt, x_adapt)

# Inspect adapted network, per-gene offsets, discrepancy scores, and held-out predictions
w_hat = model.weights_              # W0 + delta
delta = model.delta_                # quantitative regulatory weight changes
offsets = model.intercept_          # gene-specific intercepts alpha_i
scores = model.discrepancy_scores_  # gene-level discrepancy scores S_i
x_pred = model.predict(r_eval)      # alpha_i + R_eval @ W_hat^T
w_thr = model.thresholded_weights(cutoff=1e-4)
```

Using a pre-trained frozen `ReferenceVAE` checkpoint directly:

```python
est = SmallRegNet.from_reference_model(trained_vae, prior_weights=prior_df)
est.fit_adaptation(r_adapt_df, x_adapt_df, sex=donor_sex)
top_shifts = est.top_edge_changes(n=20)
metrics = est.evaluate_ranking(silver_df)
```

### 2. VAE-Free Uniform-Anchor Variant (`scoring="uniform"`)

Replaces gene-specific discrepancy weighting with a uniform regularization strength μ<sub><i>i</i></sub> = μ<sub>0</sub> while retaining the same edge penalties <i>D<sub>i</sub></i>, unpenalized intercept α<sub><i>i</i></sub>, and patient-space Woodbury solver:

```python
uniform = SmallRegNet(scoring="uniform", intercept=True, gated=False)
uniform.fit_adaptation(r_adapt, x_adapt, prior_weights=prior_weights)
```

### 3. Exporting the Adapted Network & PyHLicorn Interoperability

`SmallRegNet` reads `PyHLicorn` GRNs (`network.json`, `network.json.gz`, or `pyhlicorn.Network`) via `load_pyhlicorn_prior(...)` (or directly as `prior_weights`) and exports the adapted network in matrix, edge-list, summary, and `PyHLicorn`-compatible JSON formats:

```python
# Export full weight matrix, filtered edge list (|w| > 1e-6), gene summary, and network.json.gz
files = model.export_network("results/adapted_brca", cutoff=1e-6, prefix="tumor")

# Individual in-memory or standalone exports
edges_df = model.to_edge_list(cutoff=1e-4)
gene_df = model.gene_summary(cutoff=1e-4)
model.export_pyhlicorn_json("results/adapted_network.json.gz", cutoff=1e-6)
net = model.to_pyhlicorn_network(cutoff=1e-6)  # requires smallregnet[inference]
```

### 4. Supported Manuscript Variants & Solvers

All methodological variants evaluated in Table 2 of the manuscript are available directly through `SmallRegNet(...)`:

| Manuscript Formulation | `scoring` | `intercept` | `gated` |
|---|---|---|---|
| **Ungated VAE (Primary SmallRegNet)** | `"vae"` | `True` | `False` |
| **Uniform anchor (VAE-free)** | `"uniform"` | `True` | `False` |
| Raw residual | `"raw"` | `True` | `False` |
| Gated VAE | `"vae"` | `True` | `True` |
| Gated reference residual | `"reference_residual"` | `True` | `True` |
| Any variant without intercept (α<sub><i>i</i></sub> = 0) | any above | `False` | `False` / `True` |

For low-level direct optimization with precomputed μ<sub><i>i</i></sub>, use `solve_anchored_weights(...)` (or `anchored_l2(...)` for the original no-intercept active-mask API).

See [examples/quickstart.py](examples/quickstart.py) for a complete runnable script on DataFrames.

---

## Running Tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest
```

In the full research repository (with frozen local transcriptomic caches and checkpoints under `data/` and `outputs/`), `tests/test_smallregnet_package.py` also verifies bit-level reproduction (`1e-12` weight tolerance) of the published `N = 35` BRCA and LUAD adaptation weights and Table 2 normalized average precision (`nAP`) values. In clean standalone package installs without local study archives, those data-dependent checks are skipped automatically while all unit and solver-equivalence tests run.

---

## Reproducing the Manuscript Experiments

All study manifests (`manifests/`), frozen configuration files (`configs/`), evaluation scripts (`scripts/`), public data source URLs, and step-by-step reproduction commands are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

- **Expression data:** UCSC Xena Toil RNA-seq Recompute hub (<https://xenabrowser.net/datapages/?host=https%3A%2F%2Ftoil.xenahubs.net>)
- **Curated interactions:** CollecTRI v2.0 (<https://zenodo.org/records/8192729>)
- **Cooperative reference/de novo inference:** [pyHLicorn](https://github.com/wajdidhifli/PyHLicorn) (`pip install pyhlicorn`)
- **Comparator:** [NetREX](https://github.com/ncbi/NetREX)

---

## Authors & Citation

Wajdi Dhifli, Ali Assi, Allan De Clercq, Quentin Kalinka, Nour Elislem Karabadji, and Mohamed Elati.

> *SmallRegNet: gene regulatory network adaptation in small transcriptomic cohorts using variational autoencoders and prior-guided learning*

---

## License

`smallregnet` is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`), permitting any noncommercial purpose including academic, educational, and public research use.

> Required Notice: Copyright 2026 Wajdi Dhifli, and SmallRegNet contributors

Note that optional cooperative GRN inference via `pyhlicorn` (`smallregnet[inference]`) is distributed separately under `GPL-3.0-or-later` and is not bundled with the core `smallregnet` distribution.
