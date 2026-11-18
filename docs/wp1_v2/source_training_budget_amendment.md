# Source-only training-budget amendment

2026-11-18. The four initial 1000-step reference VAE fits completed with finite
outputs, about12–15 seconds each. Their final100-step mean losses remained
15–25% below the preceding100-step means; completion of a fixed budget was
not evidence of convergence. Those raw attempts/checkpoints remain untouched.

Increase only the source-reference training budget to10000 steps, retaining
learning rate, architecture, variance conventions, warmup, seed, source nodes,
source patients and all other settings. Record the candidate as v2 and a new
preflight v2, fit separate immutable reference_v2 attempts. Source-only training
is permitted by the PI's instruction to proceed; this is not authorization for
comparative adaptation. No target expression, silver-method ranking or E
expression was used to make this amendment. No claim of optimal hyperparameters
or generalization is made from source training losses.

This is source optimization-budget calibration before the first adapted fit,
not a change made in response to a comparative outcome. Inspect histories and
source-only diagnostics before treating the checkpoints as usable; do not
silently accept a nonfinite or still-unsettled fit as converged. Retain all
negative findings and do not tune a training budget on S/E.
