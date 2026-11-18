# N35 pilot preparation and source-only execution

2026-11-18. PI instruction: “ok let's go”, following the agreed small-cohort
plan. Proceed with preparation and source-reference fitting. No comparative
adaptation, silver-based method ranking or E prediction is launched here.

## Verified before fitting

`scripts/preflight_n35.py` verified frozen WP1 manifests, installed pyHLicorn
Python/native provenance, prior and source-input hashes, node lists, original
tissue/status/sex labels, patient disjointness and all 40 N35 draw manifests.
The deterministic report is `n35_preflight_v1.json`; no adaptation/evaluation
expression was loaded. Cache hashes are recorded for future input verification.
Reference sources: BRCA80, LUAD266; separate normal controls BRCA30, LUAD216.

Main studies each have ten distinct N35 patient subsets. Each normal-control
adaptation pool has exactly35 donors, so its ten N35 draw files represent one
unique donor set. Future execution must reuse one fit per normal control at
N35 and retain seed aliases, not run ten identical fits or pretend they are
independent replicates. There are22 unique tissue/study/draw combinations,
not40. Four separate reference models are required and reusable across draws.

The L2 solver now uses the exact patient-space/Woodbury solution when N<TF,
avoiding a large TF factorization per target. Tests compare it directly with
the original regulator-space system; no objective or scientific setting changes.

## Concrete settings prepared before any target outcome

`configs/n35_pilot_candidate_v1.json` records the source training settings and
candidate downstream protocol. Source fitting is masked VAE, conditional prior
variance .1 (prior_std=sqrt(.1)), observation_std initially .1 and learned,
1000 full-batch Adam steps at .001, beta linearly0→1 over200 steps, seed20261118,
float32 CPU with4 Torch threads. These are fixed implementation presets,
not evidence of optimal hyperparameters. The prior convention matches the
legacy epsilon-as-variance parameter; the likelihood is the corrected model.
No target outcome chooses or alters them.

Source-only fitting is implemented in `scripts/train_reference_v1.py`.
Each tissue/control has a separate immutable attempt with complete training
history, checkpoint, decoder weights, learned noise, hashes, settings and code
provenance. It reads only the appropriate normal-reference expression; A/S/E
expression is not read. A finite normal-reference fit is not a validation of
adaptation or a successful comparison.

Candidate first-draw preset: N35 seed1001 per tissue, optional additions ON,
untouched inferred reference as the common adaptation anchor, z=.5,
quadratic adaptive anchor gamma=.5 and strength_scale=.1; native NetREX2018
retention .75 and total-edge ratio1.2. All mandatory methods remain required.
These downstream choices are prepared for review, not executed by this source
training stage. The nine-setting adapter and NetREX grids are recorded before
any method ranking; no extra grid or alternative edge-mode sweep is launched.

## Validation contract work

`validation.py` implements deterministic patient-disjoint sex-stratified folds
and source-ID-selected hidden genes (threefold,20% hidden genes,seed20261118
in the preflight plan). It also implements the masked-target prediction rule
for a fixed training-fit native NetREX weighted matrix. Validation sample
scaling and TF activity inference use visible target genes ONLY; predictions
are inverse-transformed before common error scoring. The ridge penalty1 and
activity bound1 match native defaults. Tests verify the analytic prediction
and reject duplicate/zero-range inputs. Consensus ranks cannot substitute for
the fitted matrix in this internal validation extension.
The end-to-end tuning/target-only/immutable attempt runner still needs assembly
and synthetic integration checks before full comparative pilot execution.

49 project tests pass with four inherited NetREX numpy.matrix warnings.

## Required review before comparisons

The launch decision record §Execution authority says: “PI approves the frozen
benchmark_protocol.md before comparative adaptation experiments.” The active
WP1 amendment retains that gate. Source-only fitting is not a comparative run.
The concrete candidate still needs protocol sign-off, including the held-out
prediction tolerance, reliability interpretation and descriptive uncertainty
scope. The candidate does not license a confirmatory claim or justify dropping
lung, a comparator or an unfavorable result.
