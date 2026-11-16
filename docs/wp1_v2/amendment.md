# WP1 version 2: same-tissue-only diagnostic phase

The PI's latest instruction is: “don't mix tissues, (keep it always like brest
to brest, etc). Ok proceed”. This continues the authorized WP1 work and accepts
the preceding recommendation to use 80 female normal breast donors matched to
female BRCA tumors. Breast and lung are always separate studies, including
normal-to-normal controls, preprocessing, feature selection and inference.

This version supersedes candidate v1 prospectively, before any study GRN or
adaptation performance has been inspected. It excludes the breast-to-bladder
supplement formerly contemplated in the launch pack. All source artifacts and
candidate-v1 files remain unchanged.

BRCA: female-only GTEx breast reference and female-only primary BRCA tumors.
LUAD: GTEx lung reference and primary LUAD tumors, with stratified sex handling.
Sample identities and manifests are rebuilt deterministically with the same
prespecified partition/draw/half-split seeds. No tissue substitution is allowed.
Code validates original phenotype labels, study and sample type for every job;
filename labels alone cannot authorize a transfer.

For all new networks, fix pyHLicorn max-coreg=2 instead of candidate v1's 3.
This is the resource alternative already examined using source-only candidate
profiling: it preserves the entire expressed-TF set while bounding within-group
complexity. All other candidate inference settings, TF/target rules and edge
projection remain fixed in `configs/wp1_v2.json`. It is an outcome-independent
computational choice, not a response to structural reconstruction scores.

With only 80 eligible breast normal donors, the planned normal negative-control
split leaves 30 reference, 35 adaptation and 15 held-out donors. This control
tests null perturbation/prediction behavior; it cannot support a claim of a
large reference or a normal silver standard. The main breast reference remains
80 donors, and the primary tumor N remains 35. These size limitations must be
reported rather than mixing sexes or tissues to enlarge a cohort.

Commit manifests, source-only feature/scaler hashes and the single inference
configuration before generating diagnostic priors, tumor silver standards and
the five fixed split-half pairs per tissue. Target sharding is an engineering
execution detail: each target uses the same full TF universe and identical
parameters; raw shard outputs are preserved and merged deterministically.

Authorization is for proceeding with WP1 diagnostic networks. Exact reliability,
headroom and computational feasibility are still to be measured. No comparative
adaptation run or confirmatory success claim is authorized by this amendment;
the original v4.1 protocol's pre-comparison gate remains in force.
