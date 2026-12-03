# Task 2 controlled adapter comparison

The original ungated SmallRegNet and three independent variants were compared
on the eight frozen N=35 tumor draws. No combination was fitted. The
intercept leaves the original VAE-derived penalties in place and centers
predictors and targets inside each fit. The absent-edge variant uses the
constant denominator 1e-4 plus epsilon on edges absent at 1e-6. The
lower-grid variant changes only the candidate anchor strengths. All tuning
used the frozen A-only folds and hidden targets. Each final fit used all
adaptation donors. The archived baseline weights, validation losses, selected
strengths and held-out errors were reproduced.

Before the real-data fits, patient-space weights, intercepts and objective
values agreed with a direct coefficient-space solve at the approved
tolerances on synthetic inputs. The maximum absolute weight discrepancy
was 2.32e-12. Independent per-target tuning on just the held-out gene subset
was additionally checked against fitting all targets with the same objective
normalization. The final fits all solved for the complete network.

| Variant | Breast median relative MSE improvement | Lung median relative MSE improvement | Breast median full nAP change | Lung median full nAP change | Rule |
|---|---:|---:|---:|---:|---|
| Intercept | +20.04% | +31.85% | +0.01619 | +0.01980 | Meets the prediction rule without practical structural loss |
| Absent-edge penalty | +24.97% | +29.38% | +0.01071 | +0.01451 | Meets the numerical structural rule, with substantial densification |
| Lower strength grid | +8.11% | +9.13% | −0.00193 | +0.00043 | Fails the full-ranking structural-improvement rule |

All variants reduced MSE in all eight draws. Each intercept and absent-edge
fit also improved full-ranking nAP and AUROC over the original. The
intercept left full-ranking precision at K exactly unchanged. The
absent-edge penalty increased precision at K by medians of 0.00108 in breast
and 0.00085 in lung, below the 0.005 margin. The lower grid improved median
full-ranking AUROC by only 0.00705 in breast and 0.00606 in lung. Its
thresholded AUROC improved, while the thresholded nAP improvement over the
original met the rule only in lung. Every lower-grid draw selected 1e-7,
the new lower boundary. The intercept selected 0.001 on all eight draws
and the absent-edge penalty selected 0.0001 on all eight.

## Thresholded results and edge magnitudes

| Variant | Breast median change in nAP at 1e-4 | Lung median change in nAP at 1e-4 | Originally absent pairs above 1e-4 in breast | Originally absent pairs above 1e-4 in lung |
|---|---:|---:|---:|---:|
| Intercept | +0.01343 | +0.01715 | 0 | 0 |
| Absent-edge penalty | +0.01321 | +0.01744 | 1,349,577–1,365,090 | 915,865–925,245 |
| Lower strength grid | +0.00022 | +0.00288 | 337,206–379,245 | 268,723–286,264 |

Counts in the last two columns use absence from the original prior at
1e-6. The per-draw CSV also reports support, additions, and removals when
the same threshold is applied to both the prior and fitted network. A
previously supported edge moving above the higher cutoff can appear as an
addition under that second definition.

The intercept had zero originally absent pairs above 1e-6 in all eight
draws. It nevertheless improved thresholded nAP on all eight draws, both
against the original fit and against the thresholded prior, NetREX's native
ranking, and thresholded ridge. The median nAP differences versus the
thresholded prior were +0.01513 and +0.02525 in breast and lung. Thresholded
AUROC was practically similar to the original adapter and remained below
NetREX in both tissues.

With the relaxed absent-edge penalty, mean support density at 1e-4 rose
to 75.2% in breast and 76.9% in lung. The median magnitude of originally
absent coefficients above 1e-6 ranged from 2.42e-4 to 2.53e-4 in breast
and 2.73e-4 to 2.84e-4 in lung. The corresponding 90th percentiles were
below 0.0012. Pairwise Jaccard overlap of the new 1e-4 supports was
0.676–0.687 in breast and 0.717–0.736 in lung. This overlap occurs in
very dense supports. The ranking improvement survives the diagnostic
threshold, while selective or biologically substantive rewiring remains
unestablished.

The lower-grid variant enlarged support at 1e-4 to about 20.5% in breast
and 23.3% in lung. Its originally absent coefficients all remained below
1e-2. It moved toward a denser fit and improved prediction over the
original, while ridge still had lower mean MSE in both tissues. These
diagnostics do not establish convergence to target-only ridge.

See `outputs/final_task2_v1/per_draw_metrics.csv` for AP, nAP, AUROC,
precision at K, MSE, and support metrics. `paired_differences.csv` and
`paired_summary.csv` report all paired differences and their variability.
The per-draw JSON files retain validation scores, magnitudes, support at all
three thresholds and the new-edge masks at 1e-4. The numerical verification
receipt is `outputs/final_adapter_solver_check_v1.json`.
