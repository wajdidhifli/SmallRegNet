# Adaptation v1: implementation and prospective node-scope amendment

2026-11-17. The PI approved reference-network nodes, preservation of the
edge-addition on/off option and preparation of the minimal implementation in
chat. This document records that scope before adaptation outputs. It does not
approve comparative runs or replace the frozen WP1 inference specification.

**Implementation update 2026-11-18:** The PI authorized the thesis-aligned
reference-model corrections. AE/VAE code, learned-noise likelihood, common
scoring and L2 integration are now implemented and synthetically tested; see
[reference model v1](reference_model_v1.md). Unresolved run settings listed
below still require a concrete study configuration before comparative fits.

## Fixed nodes (recorded)

Select TF columns and target rows incident to at least one source-prior edge
with abs(weight)>1e-6, matching the existing support metric convention. Preserve
original label order. The prior alone determines selection; no tumor/silver/E
expression, labels or method rankings enter it. Store labels and source-prior
hashes under manifests/adaptation_v1; index.json records every manifest hash.

| Separate study | Targets | TFs |
|---|---:|---:|
| Female breast → BRCA | 1983 | 1058 |
| Lung → LUAD | 1912 | 642 |
| Breast normal control | 1962 | 1126 |
| Lung normal control | 1939 | 673 |

Project each method and each evaluation matrix onto the same fixed labels.
Never recompute an intersection from evaluation evidence. Missing nodes are
errors, not permission to drop them. Preserve raw networks and original WP1
metrics; restricted-universe metrics must have distinct provenance and names.
No prior or silver-standard inference needs repeating. Target-only inference
must still use the approved full WP1 inference universe and then project its
output; restricting its candidate TFs during inference would change the
comparator's algorithm/input configuration and requires separate approval.

This source-only restriction resolves NetREX's unsupported TF-column error.
Native NetREX receives binary prior support at the same 1e-6 tolerance, with
all retained TFs supported. Its own per-sample scaling remains disclosed.

## Implemented primitives (synthetic validation only)

`node_universe.py` selects/projects labelled nodes. `adaptation.py` implements:

- A log1p-score population-Z gate with explicit threshold and no forced top-k
  fallback. Constant scores select nothing, even at a negative threshold.
- An exact quadratic anchored-regression solver using measured TF expression.
  For target-by-TF W, minimize mean((X-R W^T)^2) +
  sum_j mu_j sum_r D_jr (W_jr-W0_jr)^2/2, with only selected targets free.
  D=1 for gamma=0, otherwise 1/(abs(W0)^gamma+epsilon). All mu are positive.
- `allow_new_edges` is mandatory at the API. Off: only prior-supported entries
  may change; other coefficients retain their original values exactly. On:
  all retained TF positions may change for selected genes. Unselected genes
  remain exactly equal to the untouched prior in both modes.

This is the existing L2 anchored family with an exact solve, not a new neural
architecture. Loss normalization uses the full adaptation expression matrix,
matching the audited full-MSE-plus-summed-anchor convention. Penalty values
from differently normalized losses are not automatically interchangeable.
It is not a reimplementation of every elastic-net/L1 legacy estimator or the
full VAE. Adaptive weighting can strongly suppress absent edges even with
addition enabled; a switch permitting additions does not guarantee additions.
No post-hoc pruning, noise calibration, new gate threshold or study default
for the edge option is silently introduced.

## Compact model specification proposed for review

Retain the masked reference VAE, conditional latent prior around measured TFs,
reference-trained decoder and gene residual scoring. Keep Decoder(R) and
Decoder(mu_z(X)) distinctly named; the latter must not predict a held-out target
by encoding that same target. Reference training uses source samples only.
All internal adapter controls share the implemented downstream objective.
The simple-score control uses the untouched prior residual with the same
selection/anchor mapping. Ungated uses every retained target with the same
adapter. Source-derived fixed scaling applies to all allowed pools.

Before implementing/fitting the full model, explicitly version the noise
choice (the legacy scalar was not trained), VAE training settings, score-to-mu
mapping, gate threshold, gamma and primary edge-addition mode. These remain
review items, not values reverse-engineered from silver performance. Preserve
an optional mode without launching a full second experiment grid by default.

## Proposed shared non-oracle tuning contract (not yet executable)

Use the same three patient folds inside each A draw and nine candidate configurations
per method (27 fold fits), as in the previous comparator proposal; never use S or E. Fit
selection and preprocessing for target-dependent operations inside folds.
The proposed NetREX grid remains .6/.75/.9 retention ×1/1.2/1.5 total-edge
ratio. The adapter's nine settings and solver budgets still need freezing.

To score every candidate on the same task, hide a fixed, source-ID-selected
subset of target genes in validation patients. Measured-regulator adapters
predict those genes from their observed TFs. NetREX fits its weighted network
on training patients, estimates each validation patient's activities from
visible target genes only, then predicts hidden genes. Never use hidden target
values to infer activities or to calculate a sample's scaling statistics.
Native training sample scaling may use all training genes; validation scaling
must use visible genes, applied unchanged to hidden targets, with inverse
transformation before common error scoring. Reject zero-range visible data.

The precise hidden-gene fraction/seed, latent activity regularizer, trained
weighted-matrix access and inverse-transform implementation need unit tests
before this contract can authorize a fit. The native consensus ranks alone
cannot supply expression predictions. If this contract cannot be implemented
faithfully, document the limitation and review a prespecified alternative;
do not select NetREX on in-sample reconstruction or silver agreement.

## Execution boundary

The original N=35, both-tissue, mandatory-comparator roadmap stays intact.
Start with a first-draw execution check after protocol approval, then the ten
committed paired draws, retaining all outputs. No tuning on the execution
check's silver outcomes. Defer larger N, repeated half-splits, extra grids and
expensive bootstrap refits. Report pilot uncertainty descriptively because
draws overlap; do not present it as confirmatory patient-level uncertainty.
The held-out prediction margin and remaining reliability/confounding review
also remain to be finalized before comparative runs. Installed pyHLicorn and
its frozen hashes are unchanged. No study adaptation has been fitted here.
