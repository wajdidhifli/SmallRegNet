# Existing encoder-option diagnostic, before adaptation

2026-11-18. The corrected, mathematically checked masked VAE ELBO decreases,
but source reconstruction from measured TFs worsens. Posterior-mean decoding
reconstructs the same normal source data more accurately. This identifies a
reference-training/scoring-path mismatch; it is not a tumor adaptation result.
The frozen reference_v2 outputs are preserved and not declared converged.

Check the already implemented free encoder option from the thesis, retaining
the masked decoder and every other setting (10000 steps, same seed and source
inputs). This is a source-only diagnostic, not automatic adoption or a new
architecture/grid. Record overrides explicitly and separate immutable outputs.

Use only the normal-control REFERENCE cohorts (30 breast and216 lung donors),
not normal-control A/E or tumor A/S/E. These donor sets are also within the
main normal reference cohorts. Restricting this diagnostic to these sets avoids
choosing a shared encoder setting on the main-reference donors that also serve
as the normal control's held-out E patients. Do not infer generalization or
select a confirmatory model on in-sample reconstruction alone.

Any primary encoder decision or change to the thesis's observation-noise-only
score must be reviewed and recorded before comparative experiments. The exact
linear-Gaussian prior-predictive variance is sigma_obs^2 +
epsilon_prior^2*sum_r W_ir^2, distinct from observation variance alone.
Calculating that identity diagnostically does not adopt a new score and does
not establish calibrated uncertainty. Keep both the prior and full required
comparator lineup; no tumor ranking is used to choose the next action.
