# Donor roles in the N=35 validation

| Quantity | Fit pool and implementation |
|---|---|
| TPM transformation | Fixed conversion to log2(TPM+1). No donor-estimated parameters. |
| Feature eligibility, TF and target selection, mean and SD | Corresponding normal reference only, scripts/prepare_wp1_v2.py. The saved feature table supplies the same scales to A and E in source_standardized_input. |
| Network universe and VAE | Reference prior fixes the node universe. scripts/train_reference_v1.py fits the reference checkpoint on source donors. The validation loads the checkpoint bound to each refit's metadata. |
| Raw and variance-normalized scores | Frozen decoder, measured TFs and target residuals on training-fold A donors. Observation variance and propagated latent variance come from the source checkpoint. Final refits use the whole A draw. |
| Anchor and ridge strengths | Original threefold A partitions and hidden target indices. Grid selection uses validation-fold residual sums on A only. scripts/validate_n35_adaptation.py fits the selected weights using all A donors. |
| Recalibration | Gene-wise slope and intercept fit on A. A constant prior prediction uses the A mean. |
| Evaluation | Predictions use measured TFs from E. E target expression is used for MSE. S supplies structural labels only. The fixed edge budget comes from reference support. Reused evaluation pools make this follow-up descriptive. |

The small-N runtime amendment omits unfinished target-only baselines. It does not impute those methods' scores. No additional batch or purity correction is fitted in this validation.
