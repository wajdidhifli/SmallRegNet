# Reference-node scope and roadmap alignment

2026-11-17. Checked the launch v4.1 DECISION_RECORD.md and benchmark_protocol.md,
WP0 architecture audit, equation-to-code mapping, refactoring recommendations,
and NetREX2018 paper/official implementation documentation. No study settings,
raw networks or evaluation definitions were modified by this review.

## Core idea retained

The research question remains selective, parsimonious adaptation of a normal
reference GRN to a small same-tissue tumor cohort. Preserve the reference model,
gene perturbation score and selective anchored adapter; do not replace this
with a new architecture or general de novo inference task. A simple residual
score using the same adapter is essential to establish the VAE's contribution.

The PI agreed in chat to use reference-network TFs and target genes. This is a
source-only restriction of the node universe, separately for each tissue and
normal control, applied consistently to all methods and evaluation. It must be
recorded in a prospective versioned amendment, including a precise prior-support
threshold, node lists/hashes, changes in evaluation denominators and cropped
silver reliability diagnostics. Raw inference outputs remain unchanged.
The original universe's diagnostic scores cannot be relabelled as scores on
the restricted universe. No such amendment or derived metrics are executed here.

## Two distinctions

1. Fixing nodes does not fix edges. New TF-to-target relationships between
   retained nodes can be modeled without adding a node. v4.1 H3 addresses edge
   growth and deletion; NetREX explicitly adds and removes edges. Restricting
   every method to pre-existing edges would change this task and misrepresent
   native NetREX. Do not impose such a restriction by accident.
2. SmallRegNet supports optional new edges during adaptation. Direct source
   reinspection confirms `smallRegNet/src/smallRegNet.py:662` exposes
   `gradient_mask_support=False` by default and forwards it to `finetune_grn`.
   In `src/finetune.py:599–603`, `mask_support=True` retains the decoder's prior
   mask; False opens all regulator positions for flagged target genes. Reference
   decoder training independently uses the prior-support mask. Additionally,
   `finetune_en.py:748` exposes `allow_adds` for its score2 estimator; this changes
   the absent-edge penalty rather than imposing a universal hard support mask.
   The notebook benchmark (`notebooks/grn_compare.py:256–280`) explicitly uses
   `no_add=True` and post-masks three selected adapters. That is a benchmark
   setting, not a limitation of SmallRegNet. Preserve an explicit edge-addition
   on/off option in the new specification; freeze its study setting before fits.

Earlier chat also overstated the general distinction between adaptation and
inference: adaptation is itself prior-informed inference; some methods extend
node sets. Excluding new nodes here is a deliberate study scope, not a universal
mathematical definition or a claim that references prohibit node extension.

## Roadmap retained

- Female breast to female BRCA; lung to LUAD; matched normal negative controls.
  The active same-tissue amendment overrides the launch pack's old bladder supplement.
- N=35 primary in both tissues; N=5/10/20 secondary first; defer extra sweeps.
- Mandatory PRIOR, target-only pyHLicorn, NetREX2018, simple residual selection,
  ungated adapter and full SmallRegNet. NetREX-CF remains conditional.
- Disjoint A/S/E pools; source-only node choice; no selection using S/E.
- AP_norm against the independent inferred silver standard remains primary;
  expression prediction and orthogonal support remain separate checks.
- Descriptive pilots do not establish confirmatory superiority; preserve
  protocol gates, failures and the original two-tissue/two-comparator claim rule.

Next concrete work: record the agreed node-scope amendment and implement/test
its deterministic projection, then finalize the compact adapter/tuning contract
for protocol review. Do not regenerate prior/silver networks or adopt the
separate pyHLicorn optimization patch to accomplish node projection.

## Sources

- smallregnet_launch_v4_1/DECISION_RECORD.md: research question, H1–H3,
  architecture, comparator requirements and execution gates.
- smallregnet_launch_v4_1/benchmark_protocol.md: parity, edge changes, endpoints.
- docs/architecture_audit.md and docs/equation_to_code_mapping.md: legacy masks,
  no-add wrappers, scoring path and anchored-regression distinction.
- docs/refactoring_recommendations.md: preserve decomposition and minimal ablations.
- Wang et al. (2018), https://www.nature.com/articles/s41467-018-06382-z
  (also https://pmc.ncbi.nlm.nih.gov/articles/PMC6170494/): prior-informed topology
  reprogramming through edge addition/removal.
- https://github.com/ncbi/NetREX: native retention/total-edge parameters and inputs.
