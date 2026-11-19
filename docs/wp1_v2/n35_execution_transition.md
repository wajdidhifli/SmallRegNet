# N35 implementation transition

The PI instructed “go ahead let's finish this paper” after the corrected
reference stage and the stated plan to finish shared tuning and check one
fixed N35 draw per tissue. Record that instruction for the bounded internal
execution smoke only. This does not imply approval of all unresolved
confirmatory statistics, publication claims or unbounded external batches.

The smoke uses already frozen candidate-v4 seed1001, N35, breast/lung main
studies, unchanged registered source models and four internal methods. It
writes raw weights and selection metadata, computes no silver/E outcome and
cannot be reported as a completed comparative experiment. Original mandatory
NetREX2018 and target-only methods are not dropped; they remain explicit pending
external stages. Neither source choices nor the fixed nine-setting grids may
change in response to these outputs.

Shared tuning now recomputes scores/gates/anchor strengths within training
folds and selects on the same hidden validation genes/patient folds. Each tuned
adapter and NetREX receives nine configurations and three folds. Native NetREX
keeps its bootstrap/ranking implementation, estimating validation activities
and scaling from visible genes only. It never receives hidden validation target
values, silver edges or E expression. Ties use fixed grid order. Failure and
nonfinite errors fail the attempt rather than silently excluding candidates.
No final refit/evaluation is implied by a successful tuning-selection artifact.

The executable tuning command defaults to dry-run. A tuning job represents27
native fits, each with2 internal bootstraps; this cost must not be mistaken for
one native solve. Approval scopes are separate for the internal smoke, A-only
tuning and full first-draw execution. A smoke record cannot launch tuning or
external inference. Full ten-draw orchestration, final refits, independent
evaluation, statistical reporting and manuscript completion remain outstanding.
No confirmatory success is asserted from descriptive overlapping draws.
