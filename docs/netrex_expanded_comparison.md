# Expanded NetREX budget comparison

Eight frozen N=35 tumor draws were evaluated. The original A-only-selected preset was reused for each draw with the same input files, upstream solver and RNG seed. The archived NetREX benchmark uses two bootstraps with a 1,000-iteration cap. The sensitivity analysis uses four with a 1,500-iteration cap. No settings were selected using S or E.

## Per-draw scores

| Tissue | Seed | nAP, NetREX 2 | nAP, NetREX 4 | nAP, frozen ungated | nAP, intercept | NetREX support Jaccard | Iterations in 4 bootstraps | NetREX seconds, 2 / 4 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| BRCA | 1001 | 0.00666 | 0.00739 | 0.01697 | 0.03392 | 0.790 | 256, 267, 295, 310 | 169.9 / 434.7 |
| BRCA | 1002 | 0.00984 | 0.01100 | 0.01225 | 0.02561 | 0.787 | 285, 269, 314, 284 | 168.2 / 445.1 |
| BRCA | 1003 | 0.01197 | 0.01110 | 0.01266 | 0.02987 | 0.808 | 269, 255, 292, 258 | 157.6 / 413.2 |
| BRCA | 1004 | 0.00877 | 0.00990 | 0.01679 | 0.03222 | 0.793 | 268, 282, 286, 321 | 167.1 / 398.6 |
| LUAD | 1001 | 0.01802 | 0.01856 | 0.02358 | 0.04291 | 0.840 | 230, 225, 228, 236 | 86.7 / 239.8 |
| LUAD | 1002 | 0.02358 | 0.02729 | 0.02367 | 0.04622 | 0.736 | 231, 227, 234, 214 | 88.1 / 186.1 |
| LUAD | 1003 | 0.01893 | 0.02161 | 0.02480 | 0.04507 | 0.813 | 240, 242, 256, 251 | 91.6 / 256.2 |
| LUAD | 1004 | 0.01928 | 0.01956 | 0.02580 | 0.04315 | 0.825 | 243, 246, 226, 238 | 97.7 / 209.2 |

## Approved nAP comparisons

Each cell gives the median paired nAP difference and wins out of four. Positive values favor the adapter. The approved rule requires a median of at least 0.002 and at least three wins per tissue.

The 1e-4 diagnostic sets signed-model coefficients at or below the threshold to zero by absolute magnitude. Native NetREX ranks, silver labels and the prior-sized edge budget are held fixed across the two score scales.

| Tissue | Adapter | NetREX budget | Full nAP difference | nAP difference at 1e-4 |
|---|---|---|---:|---:|
| BRCA | ungated | 2 bootstraps | +0.00521, 4/4 (meets) | +0.00269, 3/4 (meets) |
| BRCA | ungated | 4 bootstraps | +0.00422, 4/4 (meets) | +0.00170, 2/4 (misses) |
| BRCA | intercept | 2 bootstraps | +0.02068, 4/4 (meets) | +0.01526, 4/4 (meets) |
| BRCA | intercept | 4 bootstraps | +0.02055, 4/4 (meets) | +0.01513, 4/4 (meets) |
| LUAD | ungated | 2 bootstraps | +0.00571, 4/4 (meets) | +0.00264, 3/4 (meets) |
| LUAD | ungated | 4 bootstraps | +0.00410, 3/4 (meets) | +0.00103, 2/4 (misses) |
| LUAD | intercept | 2 bootstraps | +0.02438, 4/4 (meets) | +0.01920, 4/4 (meets) |
| LUAD | intercept | 4 bootstraps | +0.02352, 4/4 (meets) | +0.01771, 4/4 (meets) |

## Gate and reproducibility

- All eight comparisons crossed the support Jaccard gate of 0.90, including all seven additional draws. LUAD seed 1003 also crossed the nAP and AUROC margins, increasing by 0.00268 and 0.01107, respectively. The median nAP change was +0.00093 in breast (three increases) and +0.00161 in lung (four increases). Material flags are saved in `expanded_gate.json`.
- All 32 fits satisfied the native convergence rule in 214–321 iterations, below the original 1,000 cap. The first two bootstrap resampling sequences matched on all eight draws. The two-bootstrap consensus reproduced the archived ranks exactly on six. For seed 1001 in each tissue the ranks differed despite matching resamples. The available replay records retain the exact-match status for those draws and omit the number of differing cells. Both tissues show material support changes on draws with exact prefix reproduction. The impact of moving beyond four bootstraps remains open.
- `per_draw_comparison.csv` reports raw AP, nAP, AUROC, precision at the frozen prior edge budget, edge-support changes and runtime for each method.
- `support_stability.csv` reports all pairwise support Jaccard values and NetREX rank correlation on shared support. The frozen ungated and intercept selected-fit timings include discrepancy scoring and exclude tuning, scoring and I/O. Native NetREX timings include bootstrap ranking. The archived fits and the sensitivity fits were timed under different concurrency, so these are descriptive stage times.
- `paired_differences.csv` and `paired_summary.csv` report all draw-level and aggregate contrasts. Each replay directory contains convergence diagnostics and its saved consensus.

## Read-only investigation of the two replay discrepancies

The archived receipts verify the expression and binary-prior files consumed
by the replay. For both seed-1001 draws, the original seed, selected edge
settings and pinned upstream NetREX source match. The archived wrapper hash
matches Git commit `2dd491d`. Its numerical input handling matches the
replay wrapper, and the later optional TF-Gram kernel was disabled for the
replay. Native optimization resets both model matrices at the start of
each bootstrap. The replay reproduced the expected seeded draw sequence
for the first two outer resamples and their 40 inner ranking resamples.

Both archived logs show convergence for the first two bootstraps. Their
last progress displays were 25% and 26% of the 1,000 cap for BRCA, and 22%
and 22% for LUAD. Those rounded displays do not preserve exact iteration
counts. The corresponding replay fits took 256 and 267 iterations for
BRCA and 230 and 225 for LUAD. The 1,500 cap was never reached and the
native stopping tolerance is independent of the cap.

A plausible source is numerical sensitivity. NetREX uses a Sylvester solve
and hard edge selection by sorted coefficients. Small changes in linear
algebra can affect marginal edge selection or the ordering of near-tied
scores. The archived receipts omit thread settings, numerical-library
versions, per-bootstrap coefficients and ranks, and objective trajectories.
The replay receipts for seed 1001 also lack the reconstructed prefix
rank matrices. The artifacts cannot identify the exact cause or locate
the first divergence. No solver runs were needed for this investigation.
