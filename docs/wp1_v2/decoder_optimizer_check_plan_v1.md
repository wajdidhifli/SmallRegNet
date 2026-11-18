# Decoder investigation: same-objective optimization check

Before any target adaptation, use only the separate normal-control reference
cohorts (breast30 donors, lung216). No A/S/E expression, new inference or
comparison outcomes. Preserve every existing checkpoint and input.

Exact stationary checks on the saved models identify:
- Observation variance is2.4–12.2 times below its exact conditional optimum.
- Decoder coefficients are already close to the optimum for their current
  variational posterior. Optimizing those coefficients alone barely changes
  measured-TF reconstruction.
- The masked encoder cannot exactly recover measured TF expression on these
  source sets even with an optimal linear solve: its in-sample capacity lower
  bound is about.43/.54 TF MSE for breast/lung. This is a family limitation,
  separate from optimizer convergence. The free encoder can interpolate source
  TFs, which does not imply independent generalization.

Numerical correction to check: integrate the linear-Gaussian expected NLL
exactly instead of estimating it with one latent sample, and conditionally
maximize the same shared observation variance after each neural optimizer
step. Its exact optimum is E_q[||X-Decoder(z)||^2]/(patients*targets), including
posterior variance, not the squared error of the posterior mean alone.
No new trained parameters, architecture, objective, data, prior standard
deviation, beta schedule, gate, adaptation parameter or score definition.
Noise remains estimated from source data only. A learnable log-variance remains
in the checkpoint; its update is conditional maximum likelihood instead of
Adam. Exact expectation removes Monte Carlo variance without changing ELBO.

Use the existing masked encoder,10000 steps,Adam learning rate.001 for neural
parameters, same beta schedule and seed as the existing source fits. One
check per reference cohort. Explicit options are `analytic` and `profiled_mle`;
write outputs under a separate `reference_optimizer_diagnostic_v1` series.
Defaults remain sampled/Adam so historical recipes are reproducible. Synthetic
checks compare exact moments/ELBO and prove the conditional noise optimum is
stationary and cannot increase the same expected objective with other
parameters fixed. Do not automatically promote a diagnostic checkpoint to
primary or force superiority over the untouched prior.

The approved full predictive-variance gene score is unchanged. A remaining
source mean-decoder gap after optimization will be reported as a limitation
of the model/scoring contract, not concealed by score rescaling. No tumor
N35 experiment is part of this diagnostic.

## Follow-up using the existing free encoder, if capacity remains limiting

The first exact-optimization breast check reduces measured-TF source MSE
from.941 to.507 and puts shared noise at its conditional optimum, but encoder
TF error.452 remains close to the masked family's.432 capacity lower bound.
Check the thesis's existing free encoder under the SAME exact-ELBO/profiled
noise optimizer on the two normal-control reference cohorts. This separates
encoder-family limitations from the numerical optimizer defect, without a new
architecture, parameter grid or patient pool. Preserve separate
reference_optimizer_free_diagnostic_v1 outputs and explicit runtime settings.
No primary-mode switch or tumor comparison is authorized by this diagnostic.
