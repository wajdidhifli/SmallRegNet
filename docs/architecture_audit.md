# WP0 architecture audit

**Update 2026-11-18:** The PI has now supplied the original master’s thesis.
See [the thesis alignment review](thesis_method_alignment.md) for verified
AE/VAE equations and page references. Statements below about the missing thesis
describe the historical WP0 audit.

Audit date: 2026-11-16. Scope: supplied `legacy/`, the external
`/Users/wajdi.dhifli/Desktop/GitHub/GRaPE_script`, and the installed pyHLicorn.
Locations below beginning `GRaPE/` refer to that external repository. File
hashes and the exact dirty Git state are in `audit/file_manifest.csv` and
`audit/environment.json`.

## PI-facing findings

The legacy workflow is auditable but cannot currently substantiate the proposed
publication claims. Retain the scientific decomposition—reference model,
residual scoring, selective anchored adaptation—and rebuild its experiment
interfaces after the protocol gate. A new neural architecture is not justified
by this audit.

Verified facts:

- All 20 saved N=35 real-data rows replay across seven metrics with maximum
  absolute discrepancy 1.95e-16. This is artifact/metric reproduction, not a new
  training run. None of the three adaptations beats the prior in any of the
  four encoder/gating combinations.
- The VAE observation-noise parameter has no gradient in the implemented loss.
  Its value stays at initialization after an optimizer step.
- The plotted `wcorr` is final-weight agreement, despite the figure's ΔW label.
- pyHLicorn 0.1.2 is callable; all 27 installed Python files match the clean
  local source checkout at `a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda`.
- Sample UUID rows in regulator/target matrices align, but patient identities,
  tumor status and the networks' original inference pools are not established.

Serious blockers: absent original thesis with equation identifiers; missing
simulation imports; unknown original-network provenance; no independent
evaluation pools; misleading noise/metric claims; missing mandatory 2018
NetREX implementation. The existing manuscript's positive conclusions must not
be carried forward as established results.

## Two different software lineages

| Component | Implementation | Role and boundary |
|---|---|---|
| January masked AE | `legacy/grn_masked_autoencoder.py:69` | `MaskedLinear`, nonlinear AE, separate encoder/decoder deltas, FDR/permutation/bootstrap helpers |
| Student package | `GRaPE/smallRegNet/src/smallRegNet.py:30` | Wrapper, reference 80/20 split, training and scoring dispatch |
| Masked/free VAE | `GRaPE/smallRegNet/src/models/variational_autoencoder.py:7` | Linear conditional-latent model; both variants keep a masked decoder |
| Scoring | `GRaPE/smallRegNet/src/perturbation.py:138` | Cohort score from measured regulator expression |
| Main adapters | `GRaPE/smallRegNet/src/finetune_en.py:119` | Direct measured-regulator regression with score-dependent anchor |
| Alternative estimators | `GRaPE/smallRegNet/src/finetune.py:1` | Residual lasso, elastic net, Bayesian/empirical-Bayes variants |
| Benchmark engine | `GRaPE/grn_compare.py:517` | CV, fitting, disk caches, metrics; separate from model training |
| Real notebook | `GRaPE/result_real_data.ipynb`, cells 5–15 | Breast-to-bladder transfer; saved outputs mostly cleared |

These lineages have different objectives and checkpoint formats. The 100-target,
20-regulator `legacy/adapted_grn_model.pt` is not the notebook's VAE checkpoint.

## Clarification from source reinspection (2026-11-17)

SmallRegNet does support optional new edges in adaptation. The reference
VAE decoder's structural mask is separate from the adaptation support option.
`smallRegNet.py:662` exposes `gradient_mask_support=False`; `finetune.py:599–603`
retains prior support when True and opens regulator positions for flagged genes
when False. The `no_add` behavior described below is specific to selected
notebook benchmark wrappers, not the package's overall capability. The current
benchmark file is located at `GRaPE_script/notebooks/grn_compare.py`.

## Correctness and interpretation risks

**Observation noise (critical).** VAE lines 193/426 declare scalar
`log_sigma_obs`, but losses at 254–265 and 449–460 use unscaled MSE plus KL.
There is no Gaussian noise likelihood term or log-variance penalty. The scalar
is excluded from the computational graph. Scoring divides by exp(-4.6), a
fixed positive scalar; this cannot improve rank metrics by noise normalization
alone. It can affect `log1p` gating/anchor scales. Calling it learned,
gene-specific, self-calibrating or posterior edge uncertainty is unsupported.

**Conditional latent model.** Masked encoder is
`X @ [fc_weight * sigmoid(att_mu) * mask]`, not simply sigmoid attention.
Free encoder removes this gate. Posterior log variance is shared across samples.
The KL uses `epsilon` as variance and averages dimensions and samples, whereas
the docstring describes a per-sample sum. KL weighting therefore depends on
this reduction convention. The observation MSE is not the claimed fitted-noise
negative log likelihood.

**Scoring path.** Both VAE variants score `Decoder(R)`; the encoder is bypassed
at query scoring. Its training can still affect the learned decoder. The AE
scorer uses `Decoder(Encoder(X))` instead, confounding architecture and scoring
path in AE/VAE comparisons. Patient burden in the simulation notebook uses
the inferred-latent path. Neither equality nor interchangeable interpretation
of the paths follows from the KL penalty. Saved notebook cell 23 actually
reports MSE 4.2940 for inferred latents and 1.8006 for measured regulators.

**Selection and adaptation.** `finetune_en.py:31–38` forces a top-five fallback
when no gene clears the Z threshold. Ten zero scores flag indices 0–4 in a
direct check: the null workflow cannot abstain. Scores drive both selection and
`mu_base/log1p(score)` anchoring. The main adapter fits `R @ W` with MSE and
elastic-net penalty on ΔW, not a VAE ELBO. Tiny anchors at absent edges are
controlled by `1/(|W0|^.5+1e-8)`; benchmark wrappers explicitly prohibit new
edges for the three main legacy methods. Pruning is a separate operation.
Adam plus constant soft threshold in other variants is not automatically an
exact proximal algorithm for the documented convex objective.

The flat benchmark's uniform-anchor control passes constant scores through the
same positive-Z gate (`grn_compare.py:424`). At z=0.5 this triggers the fallback
and adapts five arbitrary columns rather than the scored method's selected set.
It therefore confounds anchor uniformity with gene selection; preserve a common
selected set when isolating anchor effects in the approved future ablation.

**Evaluation.** `grn_compare._aupr` is chance-corrected average precision on all
TF-target pairs, not trapezoidal PR area or change recovery. Signs are discarded.
`_wcorr` correlates signed final weights on nonzero evaluation-network edges;
it does not subtract the prior. The wrapper's `finetune_metrics` is a different
change-recovery metric with a truth-derived percentile label and union-support
universe. It reports prior ΔW correlation as zero although it is undefined.
These definitions cannot share one manuscript label.

**Simulation validation circularity.** `script_dhifli.ipynb` cell 45 rebuilds
the purported true disease shift using *predicted flagged genes*. Cell 47
then evaluates discovery against that constructed shift. The saved r=.7115
and perfect discovery metrics are not independent validation of the originally
perturbed ten genes. Preserve them as historical outputs, not validated claims.

**January AE statistics.** Row permutation in `legacy/grn_masked_autoencoder.py`
519–526 preserves a deterministic row-wise AE's mean residual, so it does not
produce the claimed null distribution. The passing pytest permutation function
actually returns `False`; it has no failing assertion. Adaptation leaves base
parameters outside the optimizer but does not disable all gradient accumulation.
Bootstrap helpers and edge intervals require fresh statistical validation.

## Leakage and reproducibility

Notebook cell 5 intersects regulators and targets with the bladder evaluation
network: evaluation evidence determines the feature universe. No A/S/E pools or
patient mapping are stored. Its bladder GRN may include adaptation patients;
overlap cannot be verified from the metadata. Do not state confirmed overlap,
but independence is unproven. Rows are selected positionally and indices reset.

Scores are computed on the whole adaptation draw before CV and reused within
folds (`grn_compare.py:576–585`), exposing validation expression to selection
and penalty construction. For N<=10 the engine skips CV and stores a middle-grid
choice with `cv_error=0`; `cv_k=1` in the notebook becomes two folds at N=35.
Notebook prose claiming universal CV and four folds is inaccurate.

Cache signatures omit seed and input/source hashes (`grn_compare.py:71–79`),
and manual `data_sig` is not a provenance guarantee. Current source is dirty;
Git HEAD alone cannot identify the files behind saved results.

## Recommended action and decisions

Review WP0, supply the original thesis if available, and authorize WP1 dataset
feasibility and protocol freezing. Then approve any noise-loss correction,
abstention rule and exact ΔW endpoint as explicit versioned changes before
comparative outputs. Retain fixed BRCA/LUAD, N=35, NetREX and negative controls.
Do not substitute the favorable simulation outputs for evidence in this study.
