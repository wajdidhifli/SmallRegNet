# SmallRegNet

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

**SmallRegNet** is a Python package and reproducible study repository for **gene regulatory network (GRN) adaptation in small transcriptomic cohorts** using conditional variational autoencoders (CVAEs) and prior-guided learning.

---

## Method Overview

When adapting a tissue-matched reference GRN $W_0 \in \mathbb{R}^{g \times p}$ ($g$ target genes, $p$ transcription factors) to a small target cohort of $N \ll p$ donors, SmallRegNet combines:

1. **Reference Conditional VAE ($D_0$):** A conditional Gaussian prior $p(z \mid r) = \mathcal{N}(r, \tau^2 I_p)$ ($\tau^2 = 0.1$) centered on measured TF expression $r$, paired with a linear Gaussian decoder $p_\theta(x \mid z) = \mathcal{N}(W_{\mathrm{dec}} z, \sigma^2 I_g)$ constrained to the reference network support mask $M_{ij} = \mathbf{1}\{|W_{0,ij}| > 10^{-6}\}$.
2. **Probabilistic Discrepancy Scoring:** Marginalizing $z$ yields the gene-level predictive variance $v_i = \tau^2 \|W_{\mathrm{dec}, i:}\|_2^2 + \sigma^2$ and normalized target discrepancy score $S_i = \frac{1}{N v_i}\sum_{a=1}^N [x_{ai} - (W_{\mathrm{dec}} r_a)_i]^2$.
3. **Prior-Anchored Adaptation with Unpenalized Intercept:** For each target gene $i$, SmallRegNet solves the weighted quadratic objective around $w_{0i} = W_{0,i:}^\top$:

   $$\min_{\delta_i, \alpha_i} \frac{\|e_i - \alpha_i \mathbf{1}_N - R\delta_i\|_2^2}{Ng} + \frac{\mu_i}{2}\delta_i^\top D_i \delta_i, \qquad e_i = X_{:i} - R w_{0i}$$

   with $\mu_i = \mu_0 / (\log(1 + S_i) + \epsilon)$ (or constant $\mu_i = \mu_0$ for the **VAE-free uniform-anchor variant**) and $D_{i,jj} = (|W_{0,ij}|^{1/2} + \epsilon)^{-1}$.
4. **Exact Patient-Space Optimization:** Using the centering matrix $H = I_N - \mathbf{1}_N \mathbf{1}_N^\top / N$ and Woodbury matrix identity, the $p$-dimensional linear system reduces exactly to an $N \times N$ patient-space solve per target batch, with $\mu_0$ selected via 3-fold stratified masked-gene cross-validation within the adaptation cohort.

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
- `prior_weights`: shape `(n_targets, n_regulators)` ($W_0 \in \mathbb{R}^{g \times p}$)
- `regulators`: shape `(n_samples, n_regulators)` ($R \in \mathbb{R}^{N \times p}$)
- `targets`: shape `(n_samples, n_targets)` ($X \in \mathbb{R}^{N \times g}$)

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

Replaces gene-specific discrepancy weighting with a uniform regularization strength $\mu_i = \mu_0$ while retaining the same edge penalties $D_i$, unpenalized intercept $\alpha_i$, and patient-space Woodbury solver:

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
| Any variant without intercept ($\alpha_i = 0$) | any above | `False` | `False` / `True` |

For low-level direct optimization with precomputed $\mu_i$, use `solve_anchored_weights(...)` (or `anchored_l2(...)` for the original no-intercept active-mask API).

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
