# Source QA review before N35 comparisons

**Subsequent PI decision:** Full predictive variance was explicitly selected.
See `predictive_score_amendment_v1.md` for the implemented prospective change.
The source-fit findings below remain unchanged; the alternatives and gate
status below describe the review before that decision.


2026-11-18. All measurements here use normal references; no tumor-adaptation
fit, tumor silver-method ranking, normal-control A/E or tumor E evaluation was
performed. All attempts/checkpoints are preserved. 53 project tests pass;
54 inherited NetREX numpy.matrix/random_integers deprecation warnings remain.

## Completed preparation

- Frozen input/phenotype/hash preflight, distinct reference-node manifests,
  deterministic fold/hidden-gene plans and four first-draw target-only inputs.
- Four masked reference VAEs at1000 steps and four at10000 steps, with source
  provenance and histories. The1000-step losses were plainly still decreasing;
  the10000-step final loss windows change approximately0.9–2.1% per100 steps.
  Neither fixed budget alone proves convergence.
- Two diagnostic free encoders on the30-donor breast and216-donor lung normal
  CONTROL REFERENCE cohorts only. This avoids using control A/E expression to
  choose shared settings. The reference decoder remains masked.
- Exact, fast patient-space L2 adapter; native NetREX bootstrap/ranking wrapper
  with visible-target-only validation; fixed-preset internal controls; guarded
  first-draw execution runner. Full nine-setting tuned pilot is not assembled
  or authorized by this execution runner. It computes no silver/E metrics.

## What the source checks show

Normal-control reference MSE using measured TFs (not a held-out benchmark):

| Source | Untouched prior | Masked VAE decoder | Free-encoder VAE decoder |
|---|---:|---:|---:|
| Breast,30 donors |0.4267|0.9409|0.3774|
| Lung,216 donors |0.5206|1.1698|0.7842|

Posterior-mean reconstruction is better than measured-TF reconstruction for
the trained VAEs. The model's ELBO trains through sampled latent activities,
whereas the thesis gene score uses Decoder(R). Improving ELBO does not ensure
improved Decoder(R) error. This does not by itself establish a software bug:
NLL, KL, variance gradients and matrix masks have independent mathematical tests.
It does invalidate treating finite/decreasing loss as sufficient reference
quality or assuming learned observation variance calibrates Decoder(R) residuals.
Source in-sample results do not establish generalization or justify changing a
primary encoder based on favorable tumor outcomes. No primary-mode switch has
been adopted. Both encoders were already options in the thesis.

Reproduction: scripts/diagnose_reference_paths.py;
source_encoder_diagnostic_results_v1.json; reference_fits_v1.json/v2.json.
Original raw networks, manifest/scaler definitions and pyHLicorn are unchanged.

## Precise scientific scoring choice

Thesis Eq.16 uses
  S_i = mean[(X_i - Decoder(R)_i)^2] / sigma_obs^2.
This is an observation-noise-normalized residual statistic. It is not generally
a full predictive-variance-normalized residual under the stated conditional VAE.

For this same linear Gaussian model, integrating the fixed TF prior gives
  E[X|R] = Decoder(R),
  Cov[X|R] = sigma_obs^2 I + epsilon_prior^2 W W^T
for target-by-TF W. The gene-i marginal variance is therefore
  v_i = sigma_obs^2 + epsilon_prior^2 sum_r W_ir^2.
A predictive-variance score would instead divide the same measured-TF squared
residual by v_i. This requires no extra trained gene-specific variance parameter
and does not encode the tested target expression. Cross-gene covariances also
exist; marginal residual scores do not exploit the full covariance.

The exact mean/marginal variance are implemented as diagnostic API
ReferenceVAE.conditional_predictive_moments and tested against the corresponding
multivariate Gaussian. The primary scorer has NOT been changed. This identity
does not establish empirical calibration, correct the observed mean-prediction
weakness or guarantee stronger adaptation. Even predictive-variance-normalized
source residuals need not be near1 under model misspecification/variational bias.

Recommendation for review: use the full model-implied marginal predictive
variance if we want a probabilistically normalized gene score. Alternatively,
retain the exact thesis score with the narrower noise-normalized interpretation.
Do not call either a calibrated gene test/edge posterior without an appropriate
experiment. Keep the prior/simple-residual controls and preserve the weaker
source results. Fix the score interpretation/definition prospectively, not
by inspecting tumor method rankings.

## Run boundary and next decision

Source preparation and source diagnostics are complete for this stage. No
clinical comparative job remains running. The first-draw runner requires a
separate explicit approval record matching the concrete candidate hash.
The launch DECISION_RECORD.md requires PI approval of the frozen protocol
before comparative adaptation; the active amendment retains that gate.
Resolve the scoring choice and finalize the concrete protocol, then execute
the smallest N35 check. The score change is a scientific amendment distinct
from the already approved likelihood bug fix. Do not silently launch under a
new score or claim the original score was automatically calibrated.

Resource note: the existing frozen breast normal-reference inference took
about2h53m; N35 target-only runtime is not established. Do not infer that its
full-network runtime is small from the fast source VAE fits. The mandatory
first-draw target-only inputs are prepared, but those long CLI jobs have not
been launched. Preserve the office continuation option and avoid duplicate
normal-control N35 draws (one unique cohort per tissue).
