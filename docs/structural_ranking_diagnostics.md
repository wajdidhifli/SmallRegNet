# Structural ranking diagnostics at N=35

**Status: Task 1 reached the approved 1e-4 review gate.** The diagnostic used saved fits on previously examined cohorts. No refits were performed.

## Inputs and scoring

The registered node universes, saved model files, final fit receipts, and silver-standard hashes were verified. The frozen reference, A, S, and E donor pools were verified disjoint, and all 35-donor draws were verified against A and their frozen hashes. Full AP, AUROC, precision at K, and nAP reproduced the saved per-draw evaluations. NetREX scores matched reciprocal positive native ranks, with unranked pairs scored zero.

Silver labels and K were fixed throughout. Each signed score at or below a test threshold became exactly zero. The ordering of scores above the threshold was preserved. NetREX scores were retained on their native reciprocal-rank scale. For thresholded support comparisons with NetREX, the reference support changes with the threshold. The NetREX support itself remains defined by positive ranks.

## Paired nAP differences

Differences are ungated SmallRegNet minus the named comparator. The four values are given in seed order, 1001–1004.

| Tissue | Magnitude cutoff | Comparator | Paired differences | Mean ± SD | Median | Range | Wins / ties / losses |
|---|---|---|---|---:|---:|---|---|
| Breast | Full ranking | Prior | +0.00647, +0.00174, +0.00215, +0.00628 | +0.00416 ± 0.00256 | +0.00422 | +0.00174 to +0.00647 | 4/0/0 |
| Breast | Full ranking | NetREX | +0.01031, +0.00241, +0.00069, +0.00801 | +0.00535 ± 0.00455 | +0.00521 | +0.00069 to +0.01031 | 4/0/0 |
| Breast | 1e-6 | Prior | +0.00400, -0.00062, +0.00008, +0.00361 | +0.00177 ± 0.00238 | +0.00185 | -0.00062 to +0.00400 | 3/0/1 |
| Breast | 1e-6 | NetREX | +0.00783, +0.00004, -0.00139, +0.00535 | +0.00296 ± 0.00435 | +0.00269 | -0.00139 to +0.00783 | 3/0/1 |
| Breast | 1e-4 | Prior | +0.00400, -0.00062, -0.00022, +0.00361 | +0.00169 ± 0.00245 | +0.00170 | -0.00062 to +0.00400 | 2/0/2 |
| Breast | 1e-4 | NetREX | +0.00783, +0.00004, -0.00169, +0.00535 | +0.00288 ± 0.00446 | +0.00269 | -0.00169 to +0.00783 | 3/0/1 |
| Breast | 1e-2 | Prior | +0.00400, -0.00062, -0.00022, +0.00361 | +0.00169 ± 0.00245 | +0.00170 | -0.00062 to +0.00400 | 2/0/2 |
| Breast | 1e-2 | NetREX | +0.00783, +0.00004, -0.00169, +0.00535 | +0.00288 ± 0.00446 | +0.00269 | -0.00169 to +0.00783 | 3/0/1 |
| Lung | Full ranking | Prior | +0.01053, +0.01062, +0.01175, +0.01275 | +0.01141 ± 0.00105 | +0.01118 | +0.01053 to +0.01275 | 4/0/0 |
| Lung | Full ranking | NetREX | +0.00556, +0.00008, +0.00587, +0.00652 | +0.00451 ± 0.00298 | +0.00571 | +0.00008 to +0.00652 | 4/0/0 |
| Lung | 1e-6 | Prior | +0.00832, +0.00840, +0.00930, +0.01051 | +0.00913 ± 0.00102 | +0.00885 | +0.00832 to +0.01051 | 4/0/0 |
| Lung | 1e-6 | NetREX | +0.00334, -0.00214, +0.00342, +0.00428 | +0.00223 ± 0.00294 | +0.00338 | -0.00214 to +0.00428 | 3/0/1 |
| Lung | 1e-4 | Prior | +0.00760, +0.00766, +0.00853, +0.00980 | +0.00840 ± 0.00103 | +0.00809 | +0.00760 to +0.00980 | 4/0/0 |
| Lung | 1e-4 | NetREX | +0.00263, -0.00287, +0.00265, +0.00357 | +0.00149 ± 0.00294 | +0.00264 | -0.00287 to +0.00357 | 3/0/1 |
| Lung | 1e-2 | Prior | +0.00760, +0.00766, +0.00851, +0.00980 | +0.00839 ± 0.00102 | +0.00808 | +0.00760 to +0.00980 | 4/0/0 |
| Lung | 1e-2 | NetREX | +0.00263, -0.00287, +0.00262, +0.00357 | +0.00149 ± 0.00294 | +0.00263 | -0.00287 to +0.00357 | 3/0/1 |

## Microscopic coefficients and ties

Every new ungated edge counted at the original support threshold had magnitude in (1e-6, 1e-4]. None of those originally absent edges exceeded 1e-4. When support is redefined at 1e-4 for both the prior and the fitted network, each draw instead has one addition. It is a previously supported prior edge whose fitted weight crosses the higher cutoff. Before thresholding, each draw also had nonzero coefficients at or below 1e-6 on roughly 1.80 million prior-absent pairs in breast and 1.19 million in lung. Those tiny scores contributed to the full ranking even though the original support count excluded them. The per-draw data retain magnitude-bin counts, quantiles, and distinct score counts within each magnitude bin. The thresholded output retains exact-zero counts and tie-block details at K.

At full ranking, ungated AUROC exceeded both comparators on all eight draws. At 1e-4, its median AUROC advantage over the prior was approximately 0.00001 in each tissue, below the 0.010 margin. NetREX led on AUROC in all eight thresholded draws. At the original K, ungated precision matched the prior and was below NetREX in all eight full rankings.

## Decision

The full-ranking nAP advantage meets the practical margin and win rule versus the prior and NetREX in both tissues. At 1e-4, ungated SmallRegNet still meets the criterion against NetREX in both tissues and against the prior in lung. It misses the criterion against the breast prior (median +0.00170 and two wins). The cross-tissue claim of robustness to microscopic coefficients therefore fails the approved gate. The original result is reproducible and its interpretation must distinguish full ranking from thresholded support. The donor-pairing mechanism remains unevaluated.

Data: `outputs/n35_structural_diagnostics_v1/per_draw.csv` and `diagnostics.json`. Reproduction: `scripts/diagnose_structural_ranking.py`.

## Donor-pairing follow-up

After PI review of the 1e-4 gate, the five approved shuffles were run on all
eight draws. The results are in `outputs/n35_donor_pairing_v1/summary.md`,
with unrounded scores at both scales in `per_draw.csv`. The [scientific
decision](final_scientific_decision.md) records their interpretation separately
from the threshold diagnostic.
