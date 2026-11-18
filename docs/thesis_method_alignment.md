# Master's thesis: authoritative method alignment

Reviewed 2026-11-18. Source: Allan De Clercq and Quentin Kalinka,
Master Thesis - GRN and Transfer Learning, supplied by the PI. The PDF has
55 image-only pages; relevant pages were rendered and visually inspected.
Below, printed page numbers are followed by the 1-based PDF page in parentheses.
This is a scientific source, not execution authorization. No experiments,
model settings or original artifacts were changed during the review.

## AE versus VAE

| Aspect | Thesis AE | Thesis VAE |
|---|---|---|
| Reference topology/weights | Masked encoder and decoder, initialized from reference | Same masked decoder; masked or free encoder options |
| Encoder | Point estimate z=X(sigmoid(A)*M), Eq.7 | Gaussian q(z|x)=N(mu_z(x),sigma_z^2), Eq.10; reparameterized sampling, Eq.11 |
| Biological latent constraint | Squared deviation from measured regulator vector r, Eq.9 | Conditional p(z|r)=N(r,epsilon_prior^2 I), Eq.12, enforced by KL in Eq.13 |
| Decoder | Masked linear reconstruction, Eq.8 | Same structural form; probabilistic observation-noise interpretation |
| Observation noise | No learned observation-noise parameter in the stated AE objective | Section2.4.1 explicitly calls sigma_obs^2 learnable |

Evidence: sections2.3–2.4.3, printed pp.6–7 (PDF12–13), Eqs.7–15.
Both use a GRN prior; simply claiming that the VAE uses a prior and the AE
does not would misstate the thesis. The network topology prior and conditional
latent TF prior are distinct constraints.

The latent distribution is over regulator coordinates, not a separately fitted
empirical distribution for each target gene. Expression variability is modeled
through latent variation and observation noise around decoder predictions.
The notation uses sigma_obs^2 without a gene index; these sections do not
establish a separate learned noise variance for each gene, calibrated edge
uncertainty, or a posterior over regulatory-network edges.

## Scoring and adaptation remain separate stages

Figure1, printed p.4 (PDF10), explicitly separates reference training,
perturbation scoring and fine-tuning.

- Eq.16, section2.5, printed p.8 (PDF14): gene score is mean squared
  X_i-Decoder(r)_i residual divided by sigma_obs^2. This is a measured-TF
  decoder score, not a KL score or posterior-averaged predictive surprise.
- Eq.17: standardize log1p scores over genes; stated selective default .5.
  The thesis also describes an all-gene global regime. The new implementation
  has not silently adopted a study threshold from those historical results.
- Eqs.18–20, printed pp.8–9 (PDF14–15): adapt selected decoder columns by
  regression on measured regulators, with a score-dependent prior anchor.
  mu_i=mu_0/(log(1+S_i)+epsilon); the anchor includes L1 and adaptively
  weighted quadratic terms. Nonselected genes remain frozen.
- Section2.6.3, printed pp.9–10 (PDF15–16): optional structural editing adds
  pruning and growth of previously absent edges. Thus optional new edges are
  part of the thesis design, consistent with the PI's recollection. Adding
  edges is distinct from adding new nodes.

## Verified gaps between thesis and legacy code

1. Learned noise: the legacy VAE defines log_sigma_obs but elbo_loss uses
   unscaled MSE plus KL. Observation variance is absent from that objective;
   the existing audit verified no gradient for it. A correct Gaussian
   reconstruction likelihood includes both squared-residual/variance and
   log-variance terms with explicit reduction conventions. Merely dividing
   residuals by a trainable variance is insufficient. Until corrected and
   tested, do not claim the thesis's learned-noise calibration is implemented.
2. Prior parameter: Eq.12 calls epsilon_prior a standard deviation and squares
   it. The code's epsilon is a variance. Compare epsilon_code to
   epsilon_prior^2, not to epsilon_prior. Freeze the convention before porting.
3. ELBO scaling: code averages KL over samples and latent dimensions, whereas
   the displayed ELBO leaves reduction conventions implicit. State exact
   reductions and beta; never transfer a numerical beta by assuming invariance.
4. AE/VAE scoring parity: legacy perturbation.py scores VAE via Decoder(R)
   but AE via Decoder(Encoder(X)). This changes both model and scoring path.
   The launch roadmap already requires isolating measured/inferred decoder
   paths and the simple-residual baseline with the same downstream adapter.
5. Addition settings: smallRegNet.py exposes gradient_mask_support=False;
   finetune.py opens masked positions for flagged genes when support masking
   is disabled. Some notebook benchmark wrappers separately enforce no_add.
   Those wrappers are not evidence that the method cannot add edges.

## Consequence for the new implementation

Retain the thesis's probabilistic distinction and three-stage decomposition.
The tested anchored_l2 primitive is only the quadratic downstream solver;
it does not replace the VAE or complete its uncertainty/noise model.
Use this thesis to finalize VAE integration, noise likelihood and parameter
conventions, with focused equation/gradient checks before any study fitting.
Keep the already agreed same-tissue scope, fixed reference nodes and original
N=35/comparator roadmap. Historical breast-to-bladder results do not authorize
reviving cross-tissue transfers or supply new-study evidence.

## Source code checked

GRaPE_script/smallRegNet/src/models/autoencoder.py;
models/variational_autoencoder.py (encoder, elbo_loss, noise parameter);
perturbation.py (_score_vae/_score_ae); smallRegNet.py (adaptation API);
finetune.py (mask_support); notebooks/grn_compare.py (no_add wrappers).
The original report was unavailable during WP0; historical notes describing
that absence should now be read in light of this supplied primary source.
