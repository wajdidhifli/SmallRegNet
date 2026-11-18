# Decoder investigation and corrected reference recipe

Only normal-control reference donors (breast30,lung216) were used to diagnose
and choose the correction. No control A/E or tumor A/S/E expression was used.
All earlier checkpoints and negative diagnostics remain preserved.

## Two causes, not a matrix-transpose bug

1. Noise was underoptimized. Exact stationary checks put its conditional optimum
   2–12 times above the saved Adam estimate. For this linear Gaussian decoder,
   E_q[reconstruction NLL] is analytic and the shared-noise conditional MLE is
   E_q[||X-Decoder(z)||^2]/(patients*targets). Both include latent variance.
   Exact integration and this block update optimize the SAME ELBO, with no new
   model parameters or changed prior/score. The neural parameters still use Adam.
2. Masking the inverse encoder by the forward GRN is too restrictive for these
   sources. The optimal source linear mapping under that mask cannot reduce TF
   alignment MSE below .432/.542 for breast/lung. The trained corrected masked
   encoders are near those limits (.452/.558). A sparse forward relationship
   need not have an inverse with the same sparsity. The thesis's existing free
   encoder removes that inverse bottleneck; the biological DECODER stays masked.

## Fixed source-only checks, measured-TF reconstruction MSE

| Normal-control reference | Prior | Old masked/sample-Adam | Masked/exact-profile | Existing free/exact-profile |
|---|---:|---:|---:|---:|
| Breast,30 donors |.4267|.9409|.5068|.2921|
| Lung,216 donors |.5206|1.1698|.7379|.5217|

The corrected free encoder's TF alignment MSE is .029/.020. Noise is at its
conditional optimum (ratio1 within floating-point precision). Its variational
mean gap to the exact conditional Gaussian posterior is much smaller. The
large measured/inferred decoder discrepancy is resolved to the practical
source-prior level; lung is comparable to the prior, not superior. This does
not prove all parameters are at a global optimum or establish independent
prediction/biological performance. Tests are in-sample optimization diagnostics.
No scalar rescaling was used to hide a mean-reconstruction failure.

## Corrected reference recipe, before tumor adaptation

Use the existing FREE encoder with the unchanged masked decoder, the approved
full predictive-variance scorer, analytic Gaussian expectation and exact
conditional noise updates. Keep prior_std=sqrt(.1), seed20261118,10000 steps,
Adam learning rate.001 for neural parameters, the200-step beta warmup and
four CPU threads. No L1 extension, new architecture, TF/gene universe change,
new edge rule or hyperparameter sweep. Preserve the masked encoder as an
optional named ablation; do not add a full extra grid by default.

Configs are reference_model_v3.json and n35_pilot_candidate_v4.json. Defaults
in the low-level helper retain the historical sampled/Adam mode for exact
reproduction; the new configuration explicitly selects the corrected path.
Actual reference training settings are checked when registering/reusing a
checkpoint, including optimizer/estimator and encoder mode. Previously masked
or sampled checkpoints cannot silently satisfy this recipe.

The two matching corrected-control diagnostic checkpoints can be reused without
refitting. Fit the main breast/lung normal references with the same fixed
recipe after this source-only decision; those fits do not select settings.
Do not pool their data, parameters, preprocessing or noise. Main references
are allowed to use all their frozen normal donors; no architecture selection
is performed on their fit outcomes. The reusable model index must retain raw
checkpoint, settings, source-input, node and provenance hashes.

Reproduction: scripts/diagnose_decoder_optimizer.py --include-optimizer-check
--include-free-optimizer-check, with a fresh --out path. Raw evidence is in
outputs/reference_optimizer*_diagnostic_v1 and
`decoder_optimizer_diagnostic_v3.json`. Full predictive variance remains a
model-implied scale, not proof of calibration or an edge posterior.

N35 comparisons remain on hold until the original protocol gate is satisfied.
This resolves a numerical/family mismatch before that review; it is not a
claim that SmallRegNet improves on the prior or NetREX on independent patients.

## Main references fitted after fixing the recipe

| Frozen main normal reference | Donors | Prior MSE | Old masked/sample-Adam MSE | Corrected free/exact-profile MSE |
|---|---:|---:|---:|---:|
| Female breast |80|.4595|1.4148|.4227|
| Lung |266|.5174|1.1818|.5187|

The large discrepancy is removed on the main references as well. Lung is
comparable to its prior, not superior. Final100-step loss windows change by
about.015–.032%; noise is at its conditional optimum within float precision.
These are training/reference diagnostics, not independent generalization or
clinical adaptation results and not proof of a global optimum. The correction
was fixed before fitting these main references; their outcomes did not select
settings. Main reference fits use their own frozen normal donors; no model,
normalization or checkpoint is shared with the separate normal controls.

All four corrected fits are registered in manifests/reference_model_v3/index.json
with actual training recipes, raw-artifact hashes, source-config provenance
and node/input identities. Compatible diagnostic control fits are reused
without retraining. The first-draw runner now resolves this index and requires
its hash in any later run-approval record, preventing old/wrong encoder or
optimizer checkpoints from silently being selected. Config v4 supersedes v3
for reference-model selection; earlier artifacts remain immutable.

63 tests pass, including exact expected NLL, analytic conditional-noise
stationarity/improvement, restored RNG/gradient flags and registry corruption/
recipe rejection. Four-model registration and source summary ran against the
actual preserved checkpoints. See corrected_reference_fits_v1.json. The
remaining comparative-protocol/tuning work is unchanged; no N35 fit launched.

For any later AE-versus-VAE claim, match encoder freedom and decoder scoring
path or explicitly identify those differences. Free inverse connections are
not new biological GRN edges; the source decoder mask remains enforced and
adaptation's edge-addition option is separate. No claim that the VAE's gain
comes solely from probability rather than architecture is supported here.
