# New-study benchmark: concrete WP1 candidate

Version 4.1-WP1-candidate-1, 2026-11-16. **Prepared for review; not an approval
record and not authorization for comparative runs.** User authorized WP1 in
this chat after WP0. No legacy results define choices or success criteria here.
This document fills in proposed engineering/scientific details while preserving
the launch pack's BRCA/LUAD, N=35, comparator and claim requirements.

## Data and patient isolation

Use UCSC Toil RSEM TPM, dataset release 2016-09-03, original unit
log2(TPM+.001), publicly retrieved 2026-11-16. The archive is 1,323,254,426
bytes; SHA-256 and all metadata hashes are in `data_provenance.json`.
Source processing is described in the [dataset metadata](https://toil-xena-hub.s3.us-east-1.amazonaws.com/download/TcgaTargetGtex_rsem_gene_tpm.json)
and [UCSC documentation](https://ucsc-xena.gitbook.io/project/faq/advanced-data-and-datasets).
Uniform processing does not eliminate study, composition or collection effects.

Use GTEx Normal Tissue and TCGA Primary Tumor only, matching exact tissue/disease
annotations. TCGA patient ID is the first three barcode fields; GTEx donor ID
is the first two fields. Retain the lexically first sample per patient/donor,
without inspecting expression/outcomes. Preserve unknown sex in a separate
stratum. No normal TCGA specimens, metastatic tumors or TARGET samples enter
the main cohorts.

| Study | Normal reference donors | Tumor A | Tumor S | Tumor E |
|---|---:|---:|---:|---:|
| Breast → BRCA | 179 | 150 | 842 | 100 |
| Lung → LUAD | 266 | 150 | 263 | 100 |

Lung has 288 available normal specimens from 266 donors; no replicate donor
crosses pools. BRCA has 1092 primary tumors, including one unknown-sex patient.
The 179 breast donors comprise 80 female and 99 male donors, versus predominantly
female tumors: this is a substantial limitation, not a batch-free design.
Primary candidate includes all sexes, with sex-stratified pool allocation and a
mandatory female-only BRCA sensitivity. **PI must review whether this mixed-sex
breast reference is acceptable before freezing.** A female-only reference has
only 80 donors, which also limits the “large reference” claim. Tissue substitution
is not a remedy chosen on performance.

Partition seed 20261116; E uses seed+1. A and E fixed at 150 and 100, with S
receiving the remaining eligible patients. Stratification uses proportional
largest-remainder allocation and stable lexical tie breaking. All patient lists
and selection code are in `manifests/candidate_v1/`; they are candidate lists,
not frozen study manifests.

N=5,10,20,35,50,100; ten identical paired draws per N and tissue, seeds1001–1010.
N=35 remains primary. Draws are sex-stratified without replacement; pairwise
patient overlap matrices are saved, including across N. Five prespecified S
half-splits use seeds2001–2005. BRCA halves have 421 patients each; LUAD halves
have 131 and 132. No S or E evidence is used in preprocessing/model selection.

Normal → normal negative controls use separate reference/A/E donor pools:
129/35/15 breast and 216/35/15 lung. N=5,10,20,35; ten draws at each N.
No donor crosses these pools. Endpoints are false flagging, change from prior,
density and prediction on normal E; no independent normal silver standard is
invented from these small remaining cohorts. Normal control maximum N=35 is
an availability constraint, not a result-driven change to tumor primary N.
Their features/scalers are fit only on their own smaller reference pool.

## Feature and preprocessing candidate

Use Ensembl stable IDs throughout, preserving original versioned IDs and gene
symbols as annotations. GENCODEv23 is the archive's mapping. Lambert v1.01
[official human TF catalog](https://humantfs.ccbr.utoronto.ca/download.php)
defines regulators; targets exclude all catalog TFs, eliminating self edges.
Do not use evaluation-network membership to define any feature universe.

Convert archive values to log2(TPM+1) by undoing log2(TPM+.001) first. A source
gene is eligible if TPM>=1 in at least20% of normal-reference donors and source
population SD>1e-6. Keep all eligible catalog TFs and the top2000 eligible
non-TF targets by source variance, with stable-ID tie breaking. This is a
restricted expressed-gene benchmark, not whole-genome reconstruction.
Source gene means/SDs are fitted solely on the normal reference and applied
unchanged to A/S/E. No joint batch correction, S/E variance filtering or target
normalization fitting is permitted. Every tuning fold recomputes any
adaptation-dependent scoring/selection using its training patients only.

Candidate main universes: BRCA 1247 TFs×2000 targets; LUAD 1222×2000.
Normal-control universes are independently fitted (1250 and1220 TFs respectively).
Expression matrices, source-only feature lists/scalers and hashes have been built.
All three internal adapter methods share a downstream objective and universe.

## Network generation candidate and computational gate

Installed pyHLicorn0.1.2 matches clean source commit
`a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda`. Candidate CLI settings:
min-gene-support=.1, min-coreg-support=.1, max-coreg=3, search-thresh=1/3,
n-grn=100 (including boundary ties), sigma1, OLS scoring (no10-foldCV),
4 workers and16GB working-memory budget. This same configuration applies to
priors, S, half-splits and target-only draws; no sample-size-specific threshold
or seed search. OLS avoids undefined10-foldCV at N=5. Report design-rank
deficiency/overfitting at very small N rather than silently changing the method.

Explicit discrete inputs are per-gene centered and thresholded at within-pool
population SD using only that inference pool. This fixes the CLI's conditional
auto-centering ambiguity on negative standardized data. It does not estimate
the adapter's preprocessing using S/E. Continuous input remains standardized
using the appropriate normal-reference parameters. E never enters inference.

Pairwise projection: select the highest-R2 candidate for each target; break ties
by lower RMSE, lexical coact/corep lists and coefficients. Keep signed individual
coefficients literally, allocating each cooperative coefficient equally among
its members. This is a **heuristic pairwise summary**, not an exact representation
of a cooperative expression model. Preserve raw cooperative models, missing
targets and warnings. The heuristic and no-candidate treatment (zero row) need
PI review. Never sum all retained competing models.

`network_plan.json` contains226 prospective inference jobs:144 main-study
jobs and82 normal-control jobs. All require approved manifests/config and a
recorded Git freeze commit. Source-only bounded profiling generated no GRNs.
At support.1, BRCA main and control hit a5,000,000 candidate cap, so counts are
lower bounds. LUAD profiles complete at521117 and653783 candidates, respectively.
These are co-regulator counts, not runtime predictions or target-pair counts.
An outcome-independent max-coreg2 resource proposal, preserving all TFs,
enumerates419596/85088 candidates on breast/lung main references; normal-control
counts are418338/86373. Full inference runtime remains unmeasured.
**Do not launch the full226-job plan under this configuration without reviewing
the resource issue.** A reduced max-coreg or source-only TF cap would require a
new explicit candidate version before any structural outcomes are inspected.

## Metrics to approve

Primary AUPR_norm = (AP−p)/(1−p), where AP is sklearn average precision,
p is silver-edge prevalence, positives satisfy abs(W_silver)>1e-6 and the edge
universe is every ordered TF→target pair in the source-defined universe.
Scores are abs(weight) for weighted methods and inverse positive rank for
NetREX's native output (unpredicted edges score0). This is unsigned support
recovery; directions are fixed by matrix orientation. Degenerate all-zero or
all-positive labels produce a missing value plus explicit status, never zero.
Ties use AP's threshold grouping. No evaluation percentile defines positives.

Secondary r(ΔW) is proposed as signed Pearson between vec(W_after−W_prior)
and vec(W_silver−W_prior) over the **fixed full** edge universe. It is undefined
for an untouched prior or constant target change and reported missing, not0.
This is an explicit new-study definition to approve; the unavailable thesis
definition is not asserted. Native rank-only comparator outputs do not receive
a fabricated signed ΔW correlation.

Prediction uses only measured regulator expression at E, via R_E@W.T in the
fixed source-standardized scale; no E target expression is encoded to predict
itself. Use mean squared error over patients/targets. Its proposed noninferiority
margin is +.05 absolute normalized MSE versus PRIOR—at most5% of source
target variance additional mean error. This is an operational tolerance, not
an established biological standard; approval is required. NetREX's native latent
activities/ranks do not directly support this endpoint, so report it for the
observed-regulator adapters/prior and mark the comparator limitation explicitly.

Report support density/retention/gains/losses at1e-6, signed-weight agreement,
distance to prior, missing targets, runtime, memory, failures and flag rates.
No inferred edge is asserted to be causal or a calibrated edge posterior.

## Comparators, model and tuning boundaries

Mandatory: PRIOR, target-only pyHLicorn, original2018 NetREX, VAE-free simple
prior-residual selection with the same adapter, ungated adapter and full
SmallRegNet. Separate measured-regulator versus inferred-latent scoring and
anchor/gate ablations must isolate one factor while holding selected genes or
the adapter fixed as appropriate. A no-signal gate must permit no adaptation.
Observation-noise fitting must be corrected or explicitly fixed and described
before any claim of learned noise. These are next-stage implementation choices
requiring a versioned model specification; no new neural architecture is proposed.

The official NetREX source at commit
`6c1d5856498ca229a8a1a41206827b1439fdac3b` is retrieved separately. Its obsolete
pandas I/O, rank orientation, TF-empty-prior restriction and per-sample scaling
are addressed by a checksum-pinned I/O adapter with a fabricated-data smoke test;
full validation/tuning remains. Review details in `comparator_review.md`.
No legacy CF implementation is relabelled NetREX.

Candidate NetREX search: prior edge-retention fractions .6/.75/.9 × total-edge
ratios1/1.2/1.5 (nine settings). Adapter search must also have nine settings and
the same non-oracle selection budget. Do not select NetREX on silver edges or
reconstruction that infers held-out activities from the same target values being
scored. A shared masked-gene prediction tuning contract and exact solver/model
settings remain unresolved; this blocks comparative authorization.

NetREX-CF accepts expression and a single prior, so it is input-compatible in
principle. Retain as conditional supplementary external comparison; do not
exclude it just because no extra TF-binding data are provided. Its confidence
normalization, modern implicit compatibility, tuning and dependency provenance
must be verified before inclusion; primary claims still require NetREX2018.

## Reliability, headroom and inference proposal

Before adapted outputs, generate S and five disjoint-half pairs under the one
approved inference configuration. Compute symmetric AP_norm, support Jaccard
and signed weighted agreement, including missing-target rates. Proposed
reliability flag: median symmetric AP_norm<.10 or first-quartile<=0. These
operational cutoffs are unvalidated and need PI approval before inference.

Proposed limited-headroom flag: full PRIOR-vs-S AP_norm is within.02 of, or
exceeds, median split-half AP_norm. Reliability-informed, not a strict ceiling.
Review reliability and headroom before allowing comparisons; preserve tissue,
N and endpoint even when flagged. A failure can motivate a feasibility/boundary
conditions result, not a favorable tissue replacement.

Pilot: paired differences for the ten fixed draws, reported as a conditional
finite-draw distribution with overlap matrices. Quantiles are descriptive,
not independent-patient confidence intervals. No naive seed t tests or bootstrap
of ten overlapping draw-level scores.

Confirmatory proposal: conditional on the frozen normal reference, independently
bootstrap unique patients in A and S, regenerate paired draws, refit/reselect
methods and rebuild the silver network within each bootstrap replicate.
2000 prespecified replicates; same resampled datasets across methods; evaluate
four N=35 contrasts (SmallRegNet−PRIOR and−NetREX in each tissue). Use two-sided
98.75% percentile intervals per contrast (Bonferroni four contrasts), fixed RNG
seed20261117; require positive lower endpoints for all four. Report Monte Carlo
error and compare sensitivity over the five predefined S half-splits. Duplicate
bootstrap patient entries are resampling weights, never independent biological
replicates. Do not substitute edge bootstraps for patient bootstraps.

This bootstrap requires full refits and is potentially expensive; cost calibration
is required before approval. If not feasible, keep the pilot descriptive and do
not make the confirmatory success claim. No lower-cost replacement may be
chosen by observed method rankings. Source-reference uncertainty remains a
limitation of this conditional estimand. No adaptation output exists yet.

## Outstanding review before inference/comparison

1. Mixed-sex breast reference policy and the restricted feature universe.
2. Resource-feasible frozen pyHLicorn config and pairwise projection policy.
3. Numeric reliability/headroom rules and prediction margin.
4. Full model/noise specification, shared tuning contract and NetREX adapter.
5. Computationally feasible patient-level uncertainty plan.

After these are resolved, commit approved manifest/config/protocol hashes and
record explicit PI approval; then run WP1 diagnostic networks. Comparative
adaptation remains gated by the launch protocol's subsequent sign-off.
