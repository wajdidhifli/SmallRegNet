# Next stage after core WP1 diagnostics

2026-11-17. Preparation only; no comparative adaptation outputs exist.
Active scientific inputs remain configs/wp1_v2.json and committed manifests/wp1_v2.
This review does not approve a new threshold, model, comparator exception or run.

## Completed evidence

All ten core diagnostic networks are complete. The summary script revalidated
raw-output hashes and matrix order. Reports: diagnostic_results_core.json/.md.
BRCA prior-versus-silver AP_norm is 0.014469 and the single fixed split-half
symmetric AP_norm is 0.166073. LUAD values are 0.021599 and 0.049605.
Both prior scores are below the split-half reference; lung repeatability is
weaker. One half-split cannot establish variability across partitions.
The historical candidate's .10 reliability flag would flag lung, but was never
approved; it is not a new adopted rule or a reason to replace a tissue.

## Immediate engineering work

1. Write a compact, versioned specification for full SmallRegNet and its shared
   anchored adapter, starting from the audited legacy equations. Explicitly fix
   the observation-noise treatment, gate with a valid no-adaptation outcome,
   coefficient orientation and fitting objective. No architecture expansion.
2. Resolve NetREX2018's native requirement for at least one prior edge per TF.
   Actual main priors have 199/1257 unsupported TF columns for BRCA and 580/1222
   for LUAD (exact-zero column test). The current I/O adapter deliberately rejects
   these inputs. Silent filtering, artificial prior edges and a comparator-only
   universe change are unacceptable. Review a source-only policy and its effect
   on parity before approval; do not regenerate networks or change manifests now.
3. Specify the smallest valid non-oracle selection procedure for each method,
   with equal allowed search budgets. Neither silver edges nor E expression
   may select settings. Native NetREX latent activities require special care:
   scoring reconstructed targets that also estimated those activities is leakage.
4. Freeze a feasible descriptive pilot plan, held-out prediction definition and
   numeric margin, reliability/headroom interpretation, and the remaining
   NetREX-CF decision before comparative execution. Existing candidate proposals
   are historical proposals, not approved settings.

## Minimal execution after protocol approval

Start at N=35 using the ten already committed paired draws per tissue and the
mandatory prior, target-only, NetREX2018, residual-selection, ungated and full
SmallRegNet methods. A first-draw execution smoke check may precede the remaining
nine draws, with no outcome-dependent changes or claims. Keep breast/lung and
normal controls separate. Extend only to N=5/10/20/35 as already requested;
defer larger sizes and extra sweeps. Retain failures and warnings.

Treat overlapping-draw results as conditional descriptive evidence. The costly
2000-refit bootstrap in the historical candidate is not an approved requirement
and will not be launched. A confirmatory claim needs an approved patient-level
uncertainty plan; completing a pilot does not supply one.

The frozen installed pyHLicorn remains in use. The separately exported
performance patch is not adopted into this study. No long job is started by
this review. The next concrete deliverable is the model/comparator specification
and a reviewable protocol amendment, then PI sign-off before comparative runs,
as required by the launch decision record and active WP1 amendment.
