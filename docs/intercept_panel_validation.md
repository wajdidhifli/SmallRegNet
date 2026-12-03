# Frozen panel validation of the intercept candidate

The independent unpenalized per-target intercept was evaluated on 48 frozen
tumor draws, four per sample size and tissue. The normal reference priors,
VAE checkpoints, expression transformations and donor partitions were fixed.
Anchor strength was selected using the original A-only patient folds,
hidden-target rule and grid. The eight N=35 fits replay the previously
selected Task 2 strengths and reproduce their structural and MSE endpoints.
Ridge, prior recalibration and intercept-only prediction reuse the existing
Task 3 results. The original adapter used archived coefficients for 30
draws. The 18 cluster repeats at N=5, 10 and 20 were reconstructed with the
original A-only procedure and checked against their archived full-ranking
and E MSE scores before applying the same threshold to both adapters.
The silver standard and held-out cohorts had been evaluated previously.

Structural endpoints are raw AP, nAP, AUROC and fractional Precision@K
using the prior support size as K. The 1e-4 analysis zeros the absolute
coefficients at or below that cutoff for both methods in each comparison.
Recalibration and intercept-only fits supply prediction endpoints. E MSE
is reported on source-standardized expression, both absolute and divided by
the intercept-only MSE for the same draw. Ensembling and new network inference
were outside this validation. Each table reports the median of four paired
differences and the number of positive differences. Positive favors the
intercept candidate.

## Intercept versus frozen adapter

| Tissue | N | Held-out relative MSE gain | Full nAP | nAP at 1e-4 | Full AUROC | AUROC at 1e-4 |
|---|---:|---:|---:|---:|---:|---:|
| BRCA | 5 | +20.0% (4/4) | +0.00154 (3/4) | +0.00144 (3/4) | -0.02412 (0/4) | +0.00000 (3/4) |
| BRCA | 10 | +15.8% (4/4) | +0.00766 (4/4) | +0.00722 (4/4) | +0.00198 (2/4) | +0.00001 (4/4) |
| BRCA | 20 | +19.2% (4/4) | +0.01480 (4/4) | +0.01366 (4/4) | +0.00853 (4/4) | +0.00001 (4/4) |
| BRCA | 35 | +20.0% (4/4) | +0.01619 (4/4) | +0.01343 (4/4) | +0.03035 (4/4) | +0.00001 (4/4) |
| BRCA | 50 | +19.7% (4/4) | +0.01813 (4/4) | +0.01486 (4/4) | +0.03523 (4/4) | +0.00001 (4/4) |
| BRCA | 100 | +21.4% (4/4) | +0.02319 (4/4) | +0.01843 (4/4) | +0.06056 (4/4) | +0.00001 (4/4) |
| LUAD | 5 | +26.6% (4/4) | +0.00143 (3/4) | +0.00141 (3/4) | -0.01695 (1/4) | +0.00001 (3/4) |
| LUAD | 10 | +28.4% (4/4) | +0.00386 (3/4) | +0.00338 (3/4) | -0.00497 (1/4) | +0.00001 (3/4) |
| LUAD | 20 | +31.6% (4/4) | +0.01316 (4/4) | +0.01141 (4/4) | +0.02476 (4/4) | +0.00001 (4/4) |
| LUAD | 35 | +31.8% (4/4) | +0.01980 (4/4) | +0.01715 (4/4) | +0.02810 (4/4) | +0.00002 (4/4) |
| LUAD | 50 | +33.0% (4/4) | +0.02716 (4/4) | +0.02336 (4/4) | +0.05391 (4/4) | +0.00002 (4/4) |
| LUAD | 100 | +33.7% (4/4) | +0.03604 (4/4) | +0.02896 (4/4) | +0.06811 (4/4) | +0.00002 (4/4) |

## Comparison with the prior and ridge

| Tissue | N | Prior full nAP | Prior nAP at 1e-4 | Ridge full nAP | Ridge nAP at 1e-4 | Ridge full AUROC | Ridge AUROC at 1e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BRCA | 5 | +0.00353 (3/4) | +0.00197 (3/4) | +0.01232 (4/4) | +0.01057 (4/4) | -0.02778 (0/4) | -0.08773 (0/4) |
| BRCA | 10 | +0.01001 (4/4) | +0.00771 (4/4) | +0.01622 (4/4) | +0.01393 (4/4) | -0.08772 (0/4) | -0.20238 (0/4) |
| BRCA | 20 | +0.01961 (4/4) | +0.01629 (4/4) | +0.02183 (4/4) | +0.01852 (4/4) | -0.09791 (0/4) | -0.24508 (0/4) |
| BRCA | 35 | +0.02054 (4/4) | +0.01513 (4/4) | +0.01945 (4/4) | +0.01425 (4/4) | -0.06146 (0/4) | -0.24563 (0/4) |
| BRCA | 50 | +0.02164 (4/4) | +0.01547 (4/4) | +0.02090 (4/4) | +0.01502 (4/4) | -0.04948 (0/4) | -0.25797 (0/4) |
| BRCA | 100 | +0.02755 (4/4) | +0.02018 (4/4) | +0.01236 (4/4) | +0.00499 (4/4) | -0.03660 (0/4) | -0.28208 (0/4) |
| LUAD | 5 | +0.00725 (4/4) | +0.00515 (4/4) | +0.01801 (4/4) | +0.01592 (4/4) | -0.03351 (0/4) | -0.09549 (0/4) |
| LUAD | 10 | +0.01292 (4/4) | +0.01031 (4/4) | +0.02206 (4/4) | +0.01945 (4/4) | -0.06760 (0/4) | -0.13327 (0/4) |
| LUAD | 20 | +0.02611 (4/4) | +0.02141 (4/4) | +0.02621 (4/4) | +0.02152 (4/4) | -0.09778 (0/4) | -0.22722 (0/4) |
| LUAD | 35 | +0.03106 (4/4) | +0.02525 (4/4) | +0.02001 (4/4) | +0.01427 (4/4) | -0.09650 (0/4) | -0.25294 (0/4) |
| LUAD | 50 | +0.03989 (4/4) | +0.03312 (4/4) | +0.01965 (4/4) | +0.01289 (4/4) | -0.07529 (0/4) | -0.26069 (0/4) |
| LUAD | 100 | +0.05020 (4/4) | +0.03970 (4/4) | +0.00138 (3/4) | -0.00913 (0/4) | -0.06698 (0/4) | -0.28728 (0/4) |

## Prediction controls

| Tissue | N | Prior | Ridge | Prior recalibration | Intercept-only |
|---|---:|---:|---:|---:|---:|
| BRCA | 5 | +50.6% (4/4) | -16.2% (0/4) | +19.5% (4/4) | -9.8% (0/4) |
| BRCA | 10 | +58.8% (4/4) | -10.8% (0/4) | +0.4% (3/4) | +0.5% (3/4) |
| BRCA | 20 | +63.3% (4/4) | -11.6% (0/4) | -0.0% (2/4) | +8.0% (4/4) |
| BRCA | 35 | +65.1% (4/4) | -17.8% (0/4) | +0.5% (4/4) | +11.4% (4/4) |
| BRCA | 50 | +66.2% (4/4) | -22.9% (0/4) | +1.8% (4/4) | +13.0% (4/4) |
| BRCA | 100 | +68.0% (4/4) | -30.0% (0/4) | +5.0% (4/4) | +16.9% (4/4) |
| LUAD | 5 | +45.1% (4/4) | -8.2% (0/4) | +21.1% (4/4) | -4.0% (0/4) |
| LUAD | 10 | +52.3% (4/4) | -5.1% (0/4) | +4.3% (3/4) | +3.0% (3/4) |
| LUAD | 20 | +56.8% (4/4) | -6.6% (0/4) | +0.5% (2/4) | +8.4% (4/4) |
| LUAD | 35 | +58.2% (4/4) | -21.3% (0/4) | -0.5% (0/4) | +9.8% (4/4) |
| LUAD | 50 | +59.7% (4/4) | -23.6% (0/4) | +1.0% (4/4) | +12.4% (4/4) |
| LUAD | 100 | +60.8% (4/4) | -32.4% (0/4) | +1.8% (4/4) | +14.0% (4/4) |

## Support and selected strengths

| Tissue | N | Selected strengths (four draws) | Prior-absent pairs above 1e-6 (range) | Largest new magnitude above 1e-6 | Prior edges lost at 1e-6 (range) |
|---|---:|---|---:|---:|---:|
| BRCA | 5 | 0.01 × 4 | 0–0 | — | 0–0 |
| BRCA | 10 | 0.001 × 3, 0.01 × 1 | 0–0 | — | 0–0 |
| BRCA | 20 | 0.001 × 4 | 0–0 | — | 0–0 |
| BRCA | 35 | 0.001 × 4 | 0–0 | — | 0–0 |
| BRCA | 50 | 0.0001 × 2, 0.001 × 2 | 0–67 | 2.30e-06 | 0–0 |
| BRCA | 100 | 0.0001 × 4 | 31–53 | 1.80e-06 | 0–1 |
| LUAD | 5 | 0.001 × 3, 0.01 × 1 | 0–0 | — | 0–0 |
| LUAD | 10 | 0.001 × 3, 0.01 × 1 | 0–0 | — | 0–0 |
| LUAD | 20 | 0.001 × 4 | 0–0 | — | 0–0 |
| LUAD | 35 | 0.001 × 4 | 0–0 | — | 0–0 |
| LUAD | 50 | 0.0001 × 4 | 9–19 | 2.01e-06 | 0–0 |
| LUAD | 100 | 0.0001 × 4 | 8–17 | 1.77e-06 | 0–0 |

No pair absent from the prior at 1e-6 exceeded 1e-4 in any intercept fit. The per-draw records distinguish these pairs from previously supported edges crossing a higher cutoff because their weights changed.

All endpoint values and support counts are in `outputs/final_intercept_validation_v1/per_draw_metrics.csv`. The companion `paired_differences.csv` and `paired_summary.csv` give effect sizes, sample SD, ranges and wins/ties/losses. The per-draw JSON records include selected strengths, A-only validation losses, source hashes and novel-weight magnitude quantiles.
