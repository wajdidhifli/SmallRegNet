# Approved predictive-variance gene score

The PI explicitly selected “Full predictive variance (recommended; includes
TF-prior uncertainty)” in reply to the prospective scoring question. Approval
is recorded in predictive_score_approval_v1.json. No target adaptation or
silver/E method evaluation preceded this decision. The approval fixes the
score definition; it is not approval of the entire comparative protocol.

## Definition

For trained, masked target-by-TF decoder weights W, the conditional model gives

    mean_i(R) = sum_r R_r W_ir
    variance_i = sigma_obs^2 + prior_std^2 * sum_r W_ir^2
    score_i = mean_samples[(X_i - mean_i(R))^2] / variance_i

The denominator is determined entirely by reference-trained parameters and
fixed prior variance. The tested target expression enters only the residual,
not latent inference, variance fitting or predictive moments. Marginal gene
variances differ without introducing separately trained per-gene noise scales.
Cross-gene covariance exists; the score uses marginal variances, not a full
Mahalanobis distance. It is not a p-value, FDR control, calibrated gene test or
edge posterior. No guarantee of empirical calibration or better prediction is
implied. In particular, it does not fix the source mean-reconstruction gap
recorded in source_qa_review_v1.md.

## Implementation and controls

- ReferenceVAE.conditional_predictive_moments implements the exact Gaussian
  moments. full_predictive_gene_scores is the primary measured-TF scorer.
- gene_residual_scores accepts an explicit positive scalar or a correctly
  aligned per-target variance vector. This supports matched AE/VAE scoring
  ablations. The observation-only statistic remains available explicitly as
  the historical thesis score; it is not the primary default.
- adapt_with_reference_scores defaults to full predictive variance. The N35
  runner's internal controls use that score for both selective SmallRegNet and
  ungated adaptation, preserving the common anchor/scorer when isolating gating.
- SIMPLE_RESIDUAL_SELECT remains genuinely VAE-free: its score is raw prior
  residual MSE in the frozen source-standardized expression units, passed to
  the same gene gate, score-to-strength mapping and L2 adapter. The previous
  wrapper divided this score by the VAE's learned scalar; that dependence has
  been removed. It receives neither VAE predictive variances nor decoder/noise
  parameters. A unit test changes both VAE weights and noise and verifies the
  simple control's scores, selections, strengths and adapted weights do not
  change. Its different normalization is part of the defined simple-score
  baseline, not a claim of an isolated denominator-only comparison.

## Provenance and reuse

New contracts are configs/reference_model_v2.json and
configs/n35_pilot_candidate_v3.json; earlier configs/reports are preserved.
The reference-training recipe is unchanged. The runner verifies its original
configuration hash, exact settings and node hashes separately from the new
scoring contract, allowing all four existing masked reference checkpoints to
be reused. A free-encoder diagnostic cannot silently become a primary checkpoint.
No source model, patient/node manifest or pyHLicorn network needs regenerating.
Reuse checks and checkpoint hashes are recorded in
predictive_score_checkpoint_reuse_v1.json. Preflight was repeated read-only
under the new config as n35_preflight_v3.json. No inference/adaptation launched.

58 tests pass. New checks cover Gaussian marginal moments, direct score
agreement, matched AE/VAE vector scales, frozen parameters, the primary
adaptation path, genuinely VAE-free simple controls and rejection of changed
training recipes when reusing checkpoints. Existing native NetREX deprecation
warnings are retained (54 warnings in the full synthetic test suite).

Remaining before comparative execution: review the concrete protocol and
source-model interpretation, finish the full tuned-pilot orchestration and
record the required PI sign-off. The prepared first-draw execution runner
remains guarded; it is not the complete ten-draw tuned benchmark. Primary
encoder remains the existing masked preset; no automatic mode switch follows
from the source-only diagnostics.
