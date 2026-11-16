# Minimal path from WP0 to publication

These are proposed changes, not implemented scientific choices. The original
code remains available and unchanged. The audit supports a fresh experiment
package around tested components; it does not support blindly porting the old
paper or redesigning the neural architecture.

| Component | Decision | Evidence and minimum validation |
|---|---|---|
| Original networks/data/results | Retain immutable | SHA-256 inventory; separate supplementary stress-test workflow |
| Masked/free VAE modules | Retain mathematics under explicit version; refactor interface | Verify shape/order, mask gradients, train/eval sampling, analytic KL and reduction; approve noise-likelihood correction before claiming learned noise |
| `Decoder(R)` scorer | Retain as named measured-regulator residual | Compare against same downstream adapter with simple-prior residual and inferred-latent residual; validate input availability |
| Gene gate | Refactor after approved rule | Forced top-five fallback prevents abstention; test null/constant scores and no-change control |
| Anchored regression | Retain core objective; isolate solver | Tiny CPU objective checks versus closed-form ridge, fixed-column invariance, explicit add/delete support and sample-size scaling |
| Other estimator zoo | Archive; selectively retain supplementary variants | Avoid carrying every tuned/pruned variant into confirmatory analysis; verify equivalence before names such as xtune are used |
| Metric layer | Rewrite definitions and tests after WP1 decisions | Separate normalized support AP, signed final-weight correlation and ΔW correlation; constant/empty/all-positive truth, tied scores, prior identity and orientation tests |
| Notebook benchmark engine | Replace experiment orchestration | Truth-dependent universe, non-nested scores, N<=10 CV bypass and incomplete cache signatures |
| Network JSON projection | Refactor with provenance | Summed candidate weights are not a documented estimator; define deterministic cooperative-model-to-pairwise policy before new networks |
| January AE statistical helpers | Do not reuse inferential claims | Permutation invariant under row shuffling; passing test returns False; bootstrap scope lacks calibration evidence |
| NetREX-CF code/shim | Preserve for compatibility review | Mislabelled “NetREX”; broken namespace wiring; external-paper equivalence and tuning parity unverified |
| Old manuscripts | Preserve historical drafts; write new claims from evidence | Saved negative real results, inconsistent values, placeholder sections and causal/uncertainty overclaims |

## WP1 proposal for PI review

1. Establish a versioned repository and provenance system without ingesting large
   private/local expression archives into source control. Preserve original
   source hashes, dirty diff and network hashes. Obtain the original thesis for
   authoritative equation numbering and historical source recovery if available.
2. Audit same-tissue BRCA/LUAD datasets and sample-to-patient/donor mapping.
   Report actual eligible counts, tissue/sex/status, release, processing,
   covariates and access terms. Do not assume the UUID counts equal patients.
3. Freeze patient-disjoint normal reference and tumor A/S/E lists, normal negative
   control pools, seeds, paired draw IDs, overlap summaries and feasible N curve.
   N=35 stays primary in both tissues. Do not infer study networks beforehand.
4. Freeze the pyHLicorn commit and one inference config, feature/TF universe,
   ordering, normalization estimates, cooperative-to-pairwise conversion and
   any deterministic sample-size rule. Record input/config/output digests.
5. Generate only the approved prior, S silver standards, S split halves and
   corresponding A target-only controls after those manifests are frozen.
   Establish reliability/headroom criteria and prediction noninferiority margin
   before looking at adaptation outputs.
6. Review official 2018 NetREX implementation and tuning protocol. Evaluate
   NetREX-CF compatibility independently; do not equate the existing CF wrapper
   with NetREX. Match samples/universe/budget and document input exceptions.
7. Resolve exact AP_norm edge labels/universe, true ΔW definition, statistical
   intervals accounting for overlapping draws, multiplicity and silver-network
   variability. Freeze all definitions and tests with PI approval.

No universal numerical reliability cutoff, prediction margin, pool proportions
or seed list is invented in WP0. Those decisions need the feasibility evidence.

## Work after protocol approval

WP2: reproduce recoverable simulations, correct verified defects with versioned
amendments, and run indispensable VAE/simple-score, measured/inferred decoder,
gate and anchor ablations on identical draws. Fit preprocessing and scores
inside tuning folds. Keep the final evaluation network and E expression out
of model selection. Use a simple prior residual with exactly the same adapter
as the key check on the VAE's added value.

WP3: paired same-tissue comparisons with mandatory untouched prior, target-only
pyHLicorn, NetREX, simple-score adapter, ungated adapter and full SmallRegNet;
normal-to-normal negative controls. Preserve negative results. WP4: composition,
platform, orthogonal-support, prior corruption and model-misspecification checks.
WP5: five main figures if supported, manuscript, reproducible code/config/data
access release and journal eligibility verification. Claim success only under
the v4.1 N=35 two-tissue/two-comparator decision rule; otherwise report boundary
conditions for transfer.

## Gate and next PI action

The supplied [WP0 task](../smallregnet_launch_v4_1/WP0_AGENT_PROMPT.md) says:
“STOP after WP0. Do not start WP1 or implement architectural changes until the
PI explicitly authorizes them.” The supplied
[guardrails](../smallregnet_launch_v4_1/AGENTS.md) likewise require review.
This is a specific instruction in the user-designated launch specification,
not a separate request from the old manuscripts. WP0 is now complete. The next
decision is approval to begin **WP1 feasibility and protocol freezing**, with
the old positive manuscript claims quarantined pending fresh evidence.
