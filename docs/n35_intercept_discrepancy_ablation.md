# Intercept-matched discrepancy ablation at N=35

The eight prerequisite fits reproduced the archived coefficient matrices exactly. All selected strengths, cross-validation losses, held-out MSE, support counts and archived full and 10⁻⁴ ranking metrics matched. The reproduced mean full-ranking nAP was 0.0304049961 in BRCA and 0.0443374805 in LUAD, which round to the published 0.03040 and 0.04434. After verification, the raw-residual and uniform-anchor controls each completed eight final refits.

All three methods used the original intercept-based solver and edge penalties. Raw residuals used the same masked decoder and historical squared-error numerator, with the variance denominator omitted. Both discrepancy methods used the existing log transformation. The uniform control used a single strength across genes. Each method selected its global strength by minimizing MSE over the identical three adaptation-only folds and 20% target subset. The frozen decoder and prior were reused. Silver-standard and evaluation donors supplied the final network-ranking and prediction metrics, respectively.

## Paired ranking results

Differences below are variance-scaled VAE minus the control, followed by the number of strict VAE wins out of four. The nAP margin is 0.002. The AUROC margin is 0.010. Practical gains and losses require the margin and at least three wins in the corresponding direction.

| Tissue | Control | Full nAP | nAP at 10⁻⁴ | Full AUROC |
|---|---|---:|---:|---:|
| BRCA | Raw residual | +0.00315 (4/4) | +0.00255 (4/4) | +0.00271 (3/4) |
| LUAD | Raw residual | −0.00201 (1/4) | −0.00233 (1/4) | −0.00525 (1/4) |
| BRCA | Uniform anchor | −0.00073 (1/4) | +0.00040 (2/4) | −0.02868 (0/4) |
| LUAD | Uniform anchor | −0.00679 (0/4) | −0.00392 (1/4) | −0.03727 (0/4) |

- **Variance scaling versus raw residuals.** Full-ranking nAP favored scaling in BRCA and raw residuals in LUAD. The LUAD full-ranking median crosses the practical margin by about 0.000013. Both tissue-specific directions held after suppressing coefficients at each of the three thresholds. Full-ranking AUROC was practically similar.
- **Gene-specific weighting versus uniform anchoring.** BRCA nAP was practically similar. LUAD nAP favored the uniform anchor for full and thresholded rankings. Full-ranking AUROC favored uniform anchoring in both tissues. All thresholded AUROC and Precision@K comparisons were practically similar. Full-ranking Precision@K was identical across the three formulations in each tissue.
- **Held-out expression.** The variance-scaled model had a median MSE excess of 1.84% in BRCA (uniform won 4/4) and 1.21% in LUAD (uniform won 3/4), relative to uniform MSE as prescribed by the paired rule. The analogous differences favoring raw residuals were 1.15% in BRCA (4/4) and 0.82% in LUAD (3/4, mixed under the 1% rule).
- **Support.** Variance scaling and uniform anchoring preserved the reference support at 10⁻⁶ in all eight draws. Raw residuals added 17–42 edges per breast draw and 0–26 per lung draw at that threshold, with a maximum magnitude of 2.22 × 10⁻⁶ across tissues. None of those additions survived 10⁻⁴. The higher thresholds also count existing coefficients that cross the cutoff.
- **Strength selection.** Variance scaling selected 0.001 in every draw. For each control, the selection was 0.0001 on seven draws and 0.001 on LUAD seed 1004. The boundary selections are reported as observed under the frozen grid.

All three intercept models improved full and 10⁻⁴-thresholded nAP and reduced held-out MSE relative to the original ungated no-intercept model on every draw. The comparison supports the practical value of intercept-based prior anchoring. Evidence of a cross-tissue ranking benefit from predictive-variance scaling or gene-specific weighting is absent in this experiment. These are descriptive comparisons on previously examined, shared evaluation cohorts. The primary formulation remains the prespecified comparison reference.

## Reproduction and artifacts

Run from the repository root with the existing SmallRegNet environment and frozen local artifacts.

```bash
python scripts/run_n35_intercept_discrepancy_ablation.py
python scripts/render_n35_intercept_discrepancy_ablation.py
```

The first runner checks all eight baseline fits before beginning either control. Pass `--verify-only` to stop after the baseline. The versioned configuration is `configs/n35_intercept_discrepancy_ablation_v1.json`. Outputs are in `outputs/n35_intercept_discrepancy_ablation_v1`. The baseline receipt records the reproduced scores and archive hashes. The per-draw JSON records validation losses and ranked-support diagnostics. The CSV outputs provide per-draw results, means and sample SDs, all paired differences and the paired decisions. The two LaTeX tables are included in the active manuscript.
