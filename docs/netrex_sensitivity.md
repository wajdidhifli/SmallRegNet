# Task 4 NetREX budget sensitivity

**Material-change gate triggered on 23 November 2026.** The single
prespecified draw was LUAD N=35, seed 1002. The archived fit used two
native bootstraps and a 1,000-iteration cap. The sensitivity fit used four
bootstraps and a 1,500-iteration cap. Both used the original solver,
identical adaptation input files, prior support, RNG seed, and selected
retention (0.6) and total-edge ratio (1.5). No tuning was repeated.

| Metric | Original budget | Increased budget | Difference |
|---|---:|---:|---:|
| Raw AP | 0.02563 | 0.02932 | +0.00369 |
| Normalized AP | 0.02358 | 0.02729 | **+0.00370** |
| AUROC | 0.57004 | 0.57393 | +0.00389 |
| Precision at K = 4,118 | 0.07819 | 0.08111 | +0.00291 |
| Wall time | 88.1 s | 186.1 s | +98.0 s |

The support Jaccard was **0.73646**, below the 0.90 criterion. Spearman
rank agreement on edges present in both consensuses was 0.85274. At the
original budget, NetREX was 0.000084 below frozen ungated SmallRegNet on
nAP. At the increased budget, it was **0.00362 above**. The nAP change,
support Jaccard, and margin reversal triggered the stop rule. The AUROC
and precision changes did not reach their respective practical margins.

The first two seeded bootstrap sampling sequences matched. Applying the
native two-bootstrap consensus to the first two measured bootstrap rankings
exactly reproduced the archived rank matrix. Bootstrap iterations were
231, 227, 234, and 214. All four stopped at the native objective criterion,
with absolute final changes of 0.972, 0.980, 0.940, and 0.976, respectively.
All four stopped below 1,000 iterations. The extra bootstraps therefore
explain the observed consensus change on this draw. The higher iteration
cap was unused.

NetREX tuning selected from the frozen retention and total-edge-ratio
grid using A-only validation. The final run applied the selected preset,
with native patient bootstrapping and within-bootstrap rank aggregation.
Consensus ranks were scored by their reciprocal, with unranked edges
scored zero. The silver standard was accessed only after fitting. This
single deliberately close draw establishes sensitivity to the bootstrap
budget on that draw. Whether the change generalizes requires a separate
review of scope and computation.

Artifacts: `outputs/netrex_budget_sensitivity_v1/LUAD_N35_seed1002/`.
Reproduction: `scripts/run_netrex_budget_sensitivity.py`.
