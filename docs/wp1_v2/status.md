# Pairs-cap follow-up

Use `configs/wp1_pairs_cap_v1.json` for new network preparation. The completed
BRCA normal-control target-only draw has been registered as the first network
under `outputs/pyhlicorn_pairs_cap_networks_v1`. New inference attempts use
`outputs/pyhlicorn_013_cutoff_cap_v1_pairs_full`. Keep the original pilot
artifacts and paths available for provenance and reporting. This follow-up
uses the same frozen patient pools and has a separate network recipe.
The follow-up treats both same-tissue transfer settings as main experiments.
Normal-to-normal measures the magnitude of adaptation and held-out prediction
when both cohorts are normal. Normal-to-tumor measures those outcomes under a
disease context shift and also compares structural agreement with the disjoint
tumor silver network. Run each setting separately in breast and lung. The existing
directory labels `normal_control` and `main` identify the two settings and
preserve their recorded paths. Normal-to-normal has no tumor silver endpoint.

The PI authorized continuing the new recipe on 2026-11-20. The first execution
uses seed 1001 at N=35 in each of the four tissue and context combinations.
The source model is refit from each new reference prior using the earlier
training schedule. Adaptation and mandatory NetREX2018 retain the prior tuning
grids and A-only folds. The registered target-only networks supply the baseline.
This follow-up remains descriptive on previously evaluated patient pools.

The pairs-cap silver split-half checks are complete for the single frozen
split per tissue. All networks were projected on the new normal-prior node
sets. These figures describe repeatability within the follow-up.

| Tissue | Symmetric split-half AP_norm | Split-half support Jaccard | Prior vs silver AP_norm |
|---|---:|---:|---:|
| BRCA | 0.18021 | 0.19687 | 0.01050 |
| LUAD | 0.08734 | 0.12138 | 0.01305 |

The first-draw local queue log is `outputs/n35_pairs_cap_followup_queue_v1.log`.
The evaluation entry point is `scripts/evaluate_pairs_cap_followup.py`, which
verifies all four refits before opening any held-out outcomes.

The earlier pilot and status records follow.

# Current study status — reduced pilot evaluated

The PI-authorized four-paired-draw N35 pilot has been evaluated on the frozen
silver networks and E expression. No new fitting was launched. The full method
does not meet the original superiority criterion: ungated adaptation is stronger
in both tissues, and simple residual selection has no worse mean results.
Full SmallRegNet improves E MSE over prior but has mixed structural recovery.
See n35_pilot_results_v1.md and n35_pilot_interpretation_v1.md. Normal controls
remain incomplete. No confirmatory claim; further model changes after this
endpoint inspection are exploratory. Earlier progress below is historical.

# Current study status — first-pair refits verified

Both main seed1001,N35 jobs now have all six method networks, verified hashes,
finite values and matching node orders. BRCA refit38.3 minutes; LUAD37.8 minutes.
No silver/E independent evaluation has run. The fixed N35 plan has22 unique
jobs:2 completed,20 remaining (18 main draws and2 normal controls).
The sequential resumable driver is scripts/run_remaining_n35.py; its dry run
recognizes both completed jobs and launches nothing.70 tests pass. See
../REMAINING_N35.md. Earlier progress records below are historical.

# Current study status — first-pair tuning verified

BRCA and LUAD main seed1001,N35 A-only tuning are complete. All54 native
fit directories and both selection hashes were verified. No silver/E
independent outcome has been evaluated. Selected-setting all35-patient refit
support is implemented and tested (67 tests pass). The terminal refit command
also runs target-only pyHLicorn; these refits have not been launched by Codex.
See first_pair_tuning_verified_v1.json and ../OFFICE_N35_TUNING.md.
Earlier progress records below are historical.

# Current study status — 2026-11-19

Real N35 seed1001 internal executions completed for breast and lung: PRIOR,
SMALLREGNET, SIMPLE_RESIDUAL_SELECT and UNGATED_ADAPTER. Raw outputs are
preserved. This is a bounded execution check, not a completed comparison.
NetREX/target-only external runs and independent silver/E evaluation have not
run. Shared A-only paired tuning is implemented and tested;65 tests pass.
See n35_internal_execution_report_v1.json and ../OFFICE_N35_TUNING.md.
The methods working draft is manuscript/methods_working_draft.md; comparative
results, final refits, statistics, orthogonal validation and submission remain
incomplete. Long-run compute location is awaiting PI clarification.
Earlier dated records below are historical.

# Current study status — 2026-11-18

**Decoder update:** The investigation is resolved at the source-reference
stage: exact Gaussian ELBO expectation, profiled shared-noise updates and
the thesis's existing free encoder remove the large measured-TF decoder gap,
while preserving the biological decoder mask. All four corrected checkpoints
are registered;63 tests pass. See `decoder_resolution_v1.md`. No N35
comparison has run; remaining comparative protocol/tuning review is unchanged.
Earlier source-check status paragraphs below are historical.


All10 core WP1 networks are complete. Source-only VAE fits and the bounded
encoder diagnostic are now complete; no tumor adaptation or method evaluation
has run. The suite now passes58 tests. The PI-approved full predictive-variance gene
score is implemented; see `predictive_score_amendment_v1.md`. The source
mean-reconstruction caveat and remaining comparative-protocol review persist. No training job remains running.
Earlier dated implementation records below are retained as history.


All **10/10 core diagnostic jobs are complete**, including the BRCA normal
control and both LUAD seed2001 halves. `scripts/summarize_wp1.py --phase core`
revalidated raw hashes and matrix order. See `diagnostic_results_core.md` and
`next_stage_review.md`. No adaptation/comparator experiment has run. No new
inference is launched by this update. The 26-job plan below is historical.

Reference-node projection is now recorded in `manifests/adaptation_v1`.
The separately named `diagnostic_results_reference_nodes_v1.json` contains
recomputed descriptive scores on this restricted universe. The minimal L2
anchored solver and edge-addition control have synthetic tests; the project
suite passes 34 tests with four inherited NetREX matrix warnings. See
`adaptation_v1_spec.md` for implemented scope and remaining model/tuning review.
No comparative adaptation or study VAE fitting has run.

As of 2026-11-18, the thesis-aligned AE/VAE, proper shared-noise Gaussian
likelihood, common scoring and L2 integration are implemented. The suite passes
45 tests (four inherited NetREX warnings). Only tiny synthetic training checks
were run. See `reference_model_v1.md`; numerical run settings and comparator
validation remain before the N=35 pilot.

## Source-reference stage, 2026-11-18

The N35 preflight and four first-draw target-only input sets are prepared.
Four masked VAE references were fitted at1000 and10000 steps; two bounded
free-encoder diagnostics used normal-control references only. All attempts
and raw networks are preserved. Source QA found a training/scoring-path
mismatch and distinguishes observation from full predictive variance.
See `source_qa_review_v1.md` before comparative execution. No tumor adaptation
or silver/E method evaluation has run. No source training job remains running.
The project suite passes53 tests. The guarded first-draw runner is prepared;
the full tuned ten-draw comparative pilot is not complete or approved.

---

## Historical workflow record (superseded status)

# Active same-tissue diagnostic workflow

**Stopped by the PI:** all local queue, inference workers and finalizer processes
were terminated. Eight completed diagnostic networks and all partial attempts
are preserved. See `outputs/wp1_v2/batch/stopped_by_user.json`. Do not restart
locally without a new instruction; continuation is intended in the office.

Version 2 supersedes candidate v1. The same-tissue manifests and single pyHLicorn
configuration were frozen at commit `6e569fc` before diagnostic inference.
The PI's latest instruction excludes all cross-tissue work. Root `AGENTS.md`
and original-phenotype validation enforce this throughout the new workflow.

| Study | Reference donors | Tumor A | Tumor S | Tumor E |
|---|---:|---:|---:|---:|
| Female breast → female BRCA | 80 | 150 | 829 | 100 |
| Lung → LUAD | 266 | 150 | 263 | 100 |

The normal breast control has 30 reference, 35 adaptation and 15 evaluation
donors. The lung control has 216/35/15. Normal controls, scalers, feature
selection, target sets and all inferred networks remain within their own tissue.
The small breast control reference is an explicit limitation.

The first fixed 25-target breast reference shard completed in about 24 seconds,
with all 25 targets producing candidate models. It was a resource/execution
check, not an adaptation result. The full 26-job diagnostic workflow has begun:
two main priors, two tumor silver standards, twenty networks on five disjoint
silver half-splits per tissue, and two normal-control priors. No adaptation or
comparator study experiment runs in this phase.

Live status: `outputs/wp1_v2/batch/status.json`. Each raw job has its own
immutable attempt folder containing CLI logs, manifest/config/commit provenance,
full cooperative models, pairwise weights, output hashes and success/failure
metadata. The batch uses at most four jobs with four inference workers each.
Joblib worker-restart warnings are retained; successful output is not described
as warning-free. No scientific parameter changes in response to progress or
structural diagnostics.

The finite workflow's finalizer writes
`docs/wp1_v2/diagnostic_results.json` and `.md` only once all 26 jobs complete
and their hashes and matrix orders validate. If any job fails, it records the
failure instead of presenting a complete study. Prior AP_norm, split-half
repeatability and support/weight agreement are diagnostic silver-standard
measurements, not ground-truth or comparative adaptation success.

Twenty tests pass, including rejection of cross-tissue inputs, female-only BRCA
manifests, patient disjointness, immutable hashes and degenerate metric behavior.
Four inherited NetREX matrix-deprecation warnings remain in the test log.

The normal-control breast computation is slower than the larger-pool jobs
because its small cohort leaves a larger candidate search; elapsed time will
be recorded rather than changing the inference settings. The workflow may
therefore continue beyond an interactive chat turn.

After diagnostic completion, review reliability/headroom, finalize fair comparator
tuning and uncertainty feasibility, and apply the launch protocol's pre-comparison
gate. No publication claim is supported merely by completing inference.
