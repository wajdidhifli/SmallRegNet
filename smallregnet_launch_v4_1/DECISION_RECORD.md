# smallRegNet — Final research decision record (v4.1)

**Date:** 2026-11-16  
**Decision owner:** Principal investigator (PI)  
**Status:** Working scientific protocol agreed for implementation; WP0 authorized; confirmatory benchmark requires WP1 sign-off.

## Research question

Can a gene regulatory network (GRN) inferred from a large normal-tissue expression cohort be selectively and parsimoniously adapted to a small tumor cohort from the *same tissue*, and when does adaptation improve on leaving the reference network unchanged?

## Scope and hypotheses

- **Biological setting:** GTEx normal breast -> TCGA-BRCA primary tumors; GTEx normal lung -> TCGA-LUAD primary tumors, subject to data eligibility. Same-tissue normal -> normal is the mandatory negative control. Colon/COAD is a predefined reserve only if data feasibility fails or independent replication is demonstrably needed, never selected after examining favorable model results.
- **Supplement:** Existing breast cancer -> bladder cancer analysis is preserved as an extreme-domain-shift stress test, not the main biological demonstration.
- **Not in scope:** Cell-line transfers, new single-cell studies, general patient-survival predictors, unvalidated n=1 cohort rewiring, or a new neural architecture by default.
- **H1:** A large normal reference helps infer a small target GRN relative to the equivalent no-transfer reconstruction.
- **H2:** Selective, anchored adaptation improves on the untouched prior and on ungated/unanchored adaptation when appropriate headroom exists.
- **H3:** Adaptation can recover supported regulatory differences without indiscriminate growth or deletion of edges.

## Comparators

- **Mandatory peer-reviewed external competitor:** NetREX (2018), with input/output parity documented.
- **Conditional peer-reviewed external competitor:** NetREX-CF (2022), only after method compatibility review; explain exclusion if not compatible.
- **Mandatory internal controls:** untouched prior; H-LICORN de novo trained only on the small target cohort; simple prior residual (no VAE) driving the *same downstream adapter*; ungated adaptation; full smallRegNet.
- **Supplementary estimator studies:** xtune/elastic-net or relevant existing anchored estimators as implemented; no need to add unrelated algorithms.
- **Excluded as direct rivals:** LIONESS/SSN, GENIE3/GRNBoost2, PANDA, single-cell link-prediction methods, ATAC-dependent source-training frameworks, and unpublished algorithms. Related work may still discuss published adjacent methods, notably CellPolaris, with accurate input-assumption distinctions.

## Evaluation hierarchy

- **Single primary endpoint:** normalized area under the precision–recall curve (AUPR_norm) on the target network compared with a large **strictly disjoint** tumor-derived GRN. This is an **expression-derived silver standard, not biological ground truth**. The primary pre-specified target size is **N = 35** in **both** BRCA and LUAD. Show the whole N-response curve as secondary analysis.
- **Primary claim gate:** at N=35, smallRegNet must outperform both untouched prior and NetREX in both cancer types on paired AUPR_norm differences, with uncertainty assessed as specified in the frozen WP1 protocol. Point-estimate superiority alone is suggestive, not conclusive. If results do not support this claim, report them and develop a boundary-conditions article rather than changing the benchmark post hoc.
- **Key secondary metrics:** held-out tumor expression prediction; r(Delta W) once its thesis definition is verified; network density/edge retention; robustness over N. Prediction is an independent functional check but does not itself validate edge correctness. Do not conflate it with the structural primary endpoint.
- **Biological supporting validation:** curated TF-target interactions and/or tissue-matched ChIP evidence. These are sparse and not a complete tumor-specific edge truth; report coverage and limitations.
- **Conditional limitations:** the prior and silver-standard networks may both use H-LICORN, introducing shared-algorithm bias. Split-half silver-standard reliability, prior headroom, tumor composition, and study/platform effects are mandatory diagnostics.
- **Network provenance:** all newly generated study networks use the PI-maintained **pyHLicorn** implementation with one frozen inference configuration: normal-reference data for the prior, disjoint tumor `S` for the silver standard, and each target draw within `A` for the de novo control. Freeze patient-ID manifests first, then record pyHLicorn Git commit, config, input hashes, random seeds, TF/target ordering, and output hashes. Original thesis network artifacts stay unchanged for WP0.

## Architecture

Audit and reproduce first; do not redesign unless a specific failure is demonstrated. Test simple residual vs. VAE score and `Decoder(r)` vs. `Decoder(mu_z(x))` using the same downstream adaptation protocol. Call the existing score *noise-normalized*, not an edge-posterior uncertainty estimator. No claim of N=1 network rewiring without an experiment.

## Publication strategy

First provisional journal: **Computers in Biology and Medicine**. Second: **Journal of Biomedical Informatics**. Confirm the relevant Elsevier institutional agreement's *specific-title eligibility* before submission. Patient subtyping may remain supplementary (e.g., BRCA/PAM50) if it can be validated without diverting the main work. Five main figures are the target, subject to results.

## Execution authority and gates

1. **WP0:** audit only; agent stops and PI reviews report.
2. **WP1:** dataset feasibility and frozen patient manifests **before new network generation**; one frozen pyHLicorn commit/config; silver-standard and split-half reliability/headroom; comparator compatibility, exact metric implementation, pool sizes, held-out-prediction criterion, and statistical plan. PI approves the frozen `benchmark_protocol.md` *before comparative adaptation experiments*.
3. **WP2:** reproduce and run indispensable ablations.
4. **WP3:** normal -> tumor comparisons on BRCA and LUAD with negative controls.
5. **WP4:** orthogonal support, misspecification/prior-corruption tests, sensitivity analyses.
6. **WP5:** write, release reproducible code, submit only with supported claims.

**Non-negotiable:** Do not change tissues, metrics, splitting rules, baseline requirements, or success criteria after inspecting results without an explicit documented protocol amendment and transparent manuscript disclosure.
