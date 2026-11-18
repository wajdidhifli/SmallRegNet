# Thesis-aligned reference models: implementation amendment

2026-11-18. The PI explicitly authorized the focused alignments following
review of the supplied thesis: correct learned-noise likelihood, explicit
TF-conditioned prior, consistent scoring and structural/adaptation separation.
This records the model change prospectively, before any adaptation study output.
It does not authorize comparative runs or change frozen pyHLicorn inference.

## Implemented

`src/smallregnet/reference_models.py` now provides:

- ReferenceAE: thesis masked deterministic encoder and masked decoder,
  initialized from the reference network, with measured-TF alignment loss.
- ReferenceVAE: masked/free encoder means, diagonal shared posterior variance,
  conditional Normal(R, prior_std^2 I), reparameterized training and deterministic
  mean inference. Both encoder modes retain the same masked decoder.
- One scalar learned observation variance, parameterized by its log variance.
  Gaussian NLL includes squared residual/variance, log variance and log(2*pi).
  This fixes the legacy scalar parameter's missing gradient. It is not a
  gene-specific noise model, edge posterior or calibrated uncertainty estimate.
- Explicit sum-over-target reconstruction NLL and sum-over-TF KL, each averaged
  over reference patients. ELBO is estimated using one latent sample per train
  step. beta=1 is the standard negative ELBO; other beta values and annealing
  are explicit weighted objectives. Numerical beta is not interchangeable with
  the legacy mean-over-dimensions loss. Evaluation mode uses the posterior mean,
  so its reconstruction value is a plug-in loss, not a Monte Carlo ELBO estimate.
- A common AE/VAE gene scoring function, using Decoder(R) by default and an
  explicit frozen shared observation variance. An inferred-mean path is named
  separately. For an AE/VAE path-controlled comparison supply the same
  reference-derived variance to both. No noise scale is estimated from A/S/E.
- A small CPU-only full-batch reference training helper with explicit steps,
  optimizer rate, seed, beta schedule or AE alignment weight. It restores RNG
  and input train/eval state and rejects nonfinite losses/gradients. It does
  not split data, select settings or dispatch study experiments.
- An integration function mapping frozen reference scores to the abstaining
  gene gate, thesis score-dependent anchor strengths and the tested L2 adapter.
  The caller explicitly supplies anchor_prior: untouched inferred W_prior and
  trained decoder weights must never be silently interchanged. Adaptation
  never updates the reference model or its noise. Existing new-edge on/off
  behavior and exact preservation of nonselected genes remain intact.

PyTorch is an optional `models` extra in pyproject.toml. Existing cohort,
inference and metric utilities do not require importing it. The installed
PyTorch was used; no package install or legacy-file modification was needed.

## Verification

45 tests pass with four inherited NetREX numpy.matrix deprecation warnings.
New tests compare Gaussian NLL and conditional KL to torch.distributions,
check the analytic observation-noise gradient, masked gradients and free
encoder behavior, train/eval sampling, deterministic tiny reference training,
RNG restoration, matched scoring and frozen/no-selection adaptation behavior.
Existing tests check the closed-form L2 solution, rank-deficient tiny cohorts,
node order/projection and both edge-addition modes. Only synthetic reference
training was performed (five steps for the VAE test and two for AE).

## Not yet a study run

`configs/reference_model_v1.json` records approved mathematical conventions
and explicitly lists unresolved numerical/run settings. No hidden training
schedule, gate, edge mode or anchor choice is adopted from old outcomes.
The model is now available for integration into the audited study runner;
NetREX's non-oracle tuning and final protocol choices remain before N=35.
Source/tissue isolation and A/S/E restrictions apply to all future callers.
The low-level tensor APIs cannot establish patient provenance themselves;
the eventual runner must verify the frozen manifests and source-only fits.

Existing raw priors, silver networks, patient/node manifests, diagnostic scores,
installed pyHLicorn and its hashes remain unchanged. No inference or comparative
adaptation batch was launched. The quadratic adapter remains the implemented
family; no L1/grid expansion or gene-specific variance model was added.

## Mathematical interpretation

The probabilistic model supplies latent TF distributions and an observation
scale. A learned scalar scale may change training and absolute score/gate/anchor
values, but does not change residual rankings for a fixed decoder. Its learned
value is an effective residual scale under the chosen model, not proof of a
separately identified biological or technical noise process. Improved benchmark
performance and uncertainty calibration are not established by these tests.
