# smallRegNet — Benchmark protocol (v4.1 working draft)

**Status: PRE-IMPLEMENTATION PROTOCOL.** The high-level research design is agreed. The PI must approve WP1 dataset feasibility, frozen manifests, exact edge definitions, and statistical methods **before any comparative adaptation run**. An experiment is not 'confirmatory' until this protocol is approved and committed.

## Question and cohorts

- Main setting: **same-tissue large normal reference -> small tumor target** using uniformly processed expression resources where available.
- Study A: GTEx normal breast -> TCGA-BRCA tumors.
- Study B: GTEx normal lung -> TCGA-LUAD tumors.
- Controls: disjoint normal -> normal transfers within tissue; supplementary prior breast-cancer -> bladder-cancer stress test.
- Reserve: colon normal -> TCGA-COAD only under an explicitly recorded, outcome-independent feasibility/reproducibility reason.
- Use only bulk expression. Determine sample identifiers, tumor/normal status, platform, sex and relevant covariates, data licensing, missingness, and harmonization procedures during WP1.

## Data splitting: no leakage

For each tumor dataset, establish patient-disjoint pools *before* training:

- `A`: target adaptation sampling pool (sized to support N up to 100 if feasible).
- `S`: **large tumor silver-standard pool** used only to estimate a reference target GRN; not used to fit, tune or select an adaptation model.
- `E`: held-out expression evaluation pool used only for final prediction/fit evaluation.

Choose pool proportions based on verified sample availability and split-half stability, ensuring `A` supports the maximum pre-specified `N`, `S` is sufficient for meaningful split-half checks, and `E` is independent. Explicitly record counts for `A`/`S`/`E`, any required cap on `N`, and justifications **before network inference**; then freeze explicit patient-ID lists; do not adjust by observed performance. Samples belonging to the same patient must not cross pools. All preprocessing estimates that can leak target information (feature selection, fitted normalization, dimensionality reduction, batch-effect correction) must be isolated or fit using allowed training/reference information and applied unchanged to held-out pools. Distinguish uniformly reprocessed data from truly batch-free data.

For normal -> normal negative control, split normal samples into independent reference and target sets. Assess technical confounding and cell composition; tumor purity is relevant for tumor data only.

### Network inference provenance and order (pyHLicorn)

1. **First commit the patient-ID manifests** for normal-reference data and the tumor `A` (adaptation draws), `S` (silver standard), and `E` (held-out expression evaluation) pools, including the small-cohort draw IDs. **No new study GRNs may be generated before these IDs are frozen.** The original saved thesis networks are exempt from this *new-study* prohibition and must remain unchanged for WP0 reproduction.
2. **Then freeze one pyHLicorn inference configuration** and the exact `pyHLicorn` Git commit. Use the same algorithm version and inference parameters for the normal prior, silver standard, split-half networks, and target-only controls; document any parameter that necessarily depends on sample size and obtain PI approval for the deterministic rule before running. Record environment, feature universe and ordering, TF list, preprocessing, seeds, input hashes, config file hash, and output hashes.
3. Build `W_prior` **only from the normal reference pool**; build `W_silver` **only from tumor pool `S`**; build each `HLICORN_TARGET_ONLY` control **only from the corresponding small target draw inside `A`**, without using the prior network or `S`/`E`.
4. Build **two further GRNs on the disjoint halves of `S`** with the exact same frozen inference configuration for split-half reliability, recording half-split IDs and seeds. Repeat half splits according to the approved reliability plan. Never use `S` to tune candidate adapted networks.
5. Any regeneration of the old breast -> bladder stress test is a **separate supplementary workflow** with distinct configs and outputs; do not overwrite the thesis networks used in WP0.

## Algorithms

1. `PRIOR`: no adaptation, unchanged source W_prior.
2. `HLICORN_TARGET_ONLY`: de novo H-LICORN on small tumor target (no transferred network); internal H1 control.
3. `NETREX`: primary peer-reviewed comparator, using matched data and fair non-oracle tuning.
4. `NETREX_CF`: include only after documented equivalence of available inputs/output task; otherwise justify exclusion.
5. `SIMPLE_RESIDUAL_SELECT + ANCHORED_ADAPTER`: VAE-free gene selection with the same downstream adapter.
6. `UNGATED_ADAPTER`: all genes allowed to adapt; same reference and estimator family.
7. `SMALLREGNET`: original full model, as audited.
8. Existing `xtune`/elastic-net or other thesis estimators: supplementary only if correctly implemented.

Input parity is defined by sample IDs, TF/target universe, reference network availability, legal access to extra databases, and matched tuning budget. Document method-specific departures.

## Target sizes and repetitions

- Planned N: **5, 10, 20, 35, 50, 100** where the adaptation pool allows.
- **N=35 is the prespecified confirmatory analysis size** in both primary tissues. Smaller and larger N are sensitivity analyses.
- At least 10 prespecified adaptation subsamples per tissue and size in the pilot; increase for confirmatory precision if computationally feasible and pre-approved before viewing method rankings.
- Record the extent of patient overlap between repeated subsamples. Overlapping draws are **not independent biological replicates**. Provide conditional descriptive uncertainty and, where possible, repeated outer patient partitions or appropriate hierarchical/bootstrap uncertainty rather than naive independent-seed p-values.
- Freeze the seed list before comparing methods; use paired identical draws across methods.

## Primary outcome and comparison

**Primary outcome:** normalized AUPR against the tumor-expression-derived **silver-standard** GRN at **N=35** on each of BRCA and LUAD. Reuse the precise AUPR normalization in the thesis only after code verification; document binary support threshold, edge universe, how sign/direction are treated, and prevalence. All methods are compared over the same eligible regulatory edge universe. Avoid evaluating against training-sample-induced truth.

**Primary contrasts:** `SMALLREGNET - PRIOR` and `SMALLREGNET - NETREX`, paired within the same target draws, separately for each tissue. A strong main adaptation claim requires positive effects in **both** tissues against **both** comparators, with intervals showing clear support for those effects. If some effects are weak or negative, preserve the same protocol and present the bounded or negative findings.

**Statistical analysis to freeze in WP1:** choose interval construction that accounts for overlap across target samples and sensitivity to silver-standard estimation. Specify the estimator, resampling unit, number of resamples, and any simultaneous-inference/multiplicity approach *before* comparison results are visible. Do not treat 10 overlapping target draws as 10 independent clinical studies.

## Secondary outcomes (not substitutes for primary)

- `r(Delta W)` according to a verified thesis code definition. **Check whether the prior-only baseline makes a proposed Delta-W correlation undefined; do not quietly compute an alternative.**
- Held-out expression prediction error on `E` using input values available at inference time; define prediction target, metric and **numeric non-inferiority margin relative to the untouched prior**, with its rationale, in WP1 before viewing adapted-model results. Do not call this independent evidence of edge correctness.
- Edge density, support change, sign consistency, norm/distance to prior, robustness to N, runtime/memory where practical.
- Gene-level perturbation detection, VAE vs. simple score and `Decoder(r)` vs. `Decoder(mu_z(x))` ablations.
- Orthogonal support: curated TF-target sources (e.g. CollecTRI) and tissue-matched binding evidence where obtainable. Define coverage denominators and recognize these are not complete cancer-specific truths.

## Diagnostic and pre-run gates

1. **Silver-standard split-half repeatability** on `S`: compute edge support concordance, AUPR_norm and weighted-edge agreement across disjoint halves, with variability across repeated partitions. Record whether confidence in the target silver standard is sufficient for the primary endpoint. Any minimum reliability cutoff must be approved and entered here **before** adaptation outputs are seen. Split-half repeatability is a reliability reference, not a strict mathematical ceiling on all future estimators.
2. **Headroom:** calculate AUPR_norm(`PRIOR`, silver) in each tissue before running any adapted methods. During WP1, specify and freeze a **reliability-informed numeric headroom flag** using split-half results, with a rationale and no post hoc tissue substitution. The previously proposed 0.90 cutoff is an unvalidated placeholder, **not a locked headroom threshold**.
3. **Shared-algorithm bias:** source and silver standard may both originate from H-LICORN. Preserve a separate prediction endpoint and orthogonal biological checks.
4. **Composition/platform confounding:** evaluate tumor purity and normal/tumor cellular composition where data permit; report unadjusted and prespecified sensitivity results after covariate handling.
5. **Fairness:** document NetREX tuning ranges/budget and ensure model selection does not inspect silver network or test predictions.
6. **Prior corruption and model misspecification:** modest prespecified simulation tests, not a new modeling project.

## Claim decision rule

- If the N=35 primary comparisons favor smallRegNet against both PRIOR and NETREX in both tissues with convincing uncertainty, and secondary/biological diagnostics do not reveal a clear confounding explanation, frame as **successful small-cohort prior-constrained adaptation**.
- If not, do **not** change N, tissues, comparator or primary metric post hoc. Frame as **boundary conditions for transfer** or report the failure; any additional exploratory study must be marked as such.
- Never claim true causal rewiring, calibrated edge posterior uncertainty, or network inference at N=1 without dedicated evidence.

## Approval checklist — must be completed by PI before WP2/WP3

- [ ] Dataset versions, preprocessing, and sample counts audited.
- [ ] Source/adaptation/silver/evaluation patient-ID manifests committed **before new GRN inference**.
- [ ] N feasibility, seed list, repeated draw overlaps documented.
- [ ] Silver-standard edge definition and split-half reliability reviewed; reliability rule approved using the frozen pyHLicorn configuration.
- [ ] Exact AUPR_norm and r(Delta W) definitions/unit tests approved.
- [ ] Reliability-informed headroom threshold and confounding diagnostics reviewed *without adaptation outputs*.
- [ ] NetREX parity; NetREX-CF inclusion/exclusion decision documented.
- [ ] Held-out expression non-inferiority margin vs. untouched prior fixed with numeric rationale.
- [ ] Statistics, confidence intervals and reporting rules finalized.
- [ ] **Network-generation configuration and pyHLicorn Git commit recorded and frozen** (input IDs/hashes, feature order and seeds logged).
- [ ] PI approval commit/tag recorded.
