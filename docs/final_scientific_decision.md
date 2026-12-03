# SmallRegNet final scientific decision

**For PI review, 23 November 2026.** The approved benchmark and sensitivity
analyses are complete. The final recommendation follows the full intercept
panel and the bounded curated-support check. The frozen benchmark and the
accepted Task 1 and NetREX budget findings remain part of the record.

## Findings at the original Task 4 gate

The table below records the decision at the original gate. Its NetREX rows
refer to the frozen two-bootstrap comparison. The subsequent four-bootstrap
results and their effect on the thresholded claim appear below.

| Claim | Decision | Evidence |
|---|---|---|
| Original N=35 full-ranking nAP improves over the prior and NetREX in both tissues | Meets | Four wins against each comparator in each tissue. Median differences ranged from +0.00422 to +0.01118. |
| Original full-ranking AUROC improves over the prior and NetREX | Meets on the original scores | All eight draws favored ungated SmallRegNet against both comparators. At 1e-4 the advantage fell below the practical margin versus the prior and reversed versus NetREX. |
| Structural nAP advantage survives removing microscopic coefficients | Fails the cross-tissue rule | At 1e-4, breast versus prior was +0.00170 median with two wins. Lung versus prior and both comparisons with NetREX still met the approved rule. |
| Precision at the original prior edge budget improves | Fails | Full-ranking precision at K equaled the prior and trailed NetREX on all eight draws. |
| Donor pairing contributes to full-ranking agreement on this benchmark | Supported by the diagnostic | All 40 shuffled fits had lower full-ranking nAP than their matched original fit. The tissue-level median retained fractions were −2.383 for breast and −0.229 for lung, below the 0.50 warning criterion. |
| The fitted network demonstrates substantive regulatory rewiring | Not established | The shuffle tests the importance of donor alignment to the fitted ranking. All ungated edges originally absent at 1e-6 stayed at or below 1e-4. The structural benchmark is expression-derived. |
| Intercept improves prediction without practical structural loss | Meets | All eight N=35 draws show a prediction gain, with median relative MSE reductions of 20.04% in breast and 31.85% in lung. Full- and thresholded nAP improved. |
| Original prior wiring helps | Meets on the saved rewiring comparison | The original prior met both the final-ranking and gain criteria, as summarized in Task 3 below. |
| Original NetREX budget is stable on the focused LUAD draw | Fails | Higher budget improved nAP by +0.00370, support Jaccard was 0.73646, and the contrast reversed by +0.00362 in NetREX's favor. |

## Task 2. Controlled variants

- **Intercept.** Meets the approved rule. The unpenalized intercept improved
  prediction and nAP in every draw. Precision at K was unchanged on the
  full ranking. At 1e-4 it improved nAP on all eight draws against the
  thresholded prior and native NetREX ranking, while retaining zero
  originally absent edges above 1e-6. This supports reviewing the
  intercept as a separate candidate. Its mean MSE still exceeded dense
  ridge in both tissues.
- **Absent-edge penalty.** Meets the numerical performance rule. The
  nAP and AUROC gains persisted at 1e-4, and precision at K did not suffer
  a practical loss. At the same cutoff, the networks were about 75% dense
  in breast and 77% dense in lung. The overlap of additions across draws
  is substantial in absolute terms and accompanies very dense supports.
  These results do not establish stable, selective regulatory rewiring.
- **Lower strength grid.** Fails the full-ranking structural-improvement
  rule. Every draw selected the new minimum, 1e-7. Prediction improved
  over the original but remained worse than ridge by tissue mean.
  Thresholded AUROC improved relative to the original. Full-ranking nAP
  effects were mixed in breast and practically similar in lung.
  The fit became denser, with no evidence that it was equivalent to
  target-only regression.

The [adapter variant report](adapter_variant_comparison.md) gives the solver
verification, paired effects, selected strengths, effect sizes and edge
distributions. The variant results are exploratory evaluations on the
previously examined cohorts.

## Task 3. Regression controls

- **Small-cohort ranking.** At N=5, 10 and 20, original ungated SmallRegNet
  met the nAP margin versus dense ridge in both tissues and won all 24
  paired comparisons. Median nAP differences ranged from +0.00767 to
  +0.01079 in breast and +0.01584 to +0.01820 in lung. This is an
  endpoint-specific advantage. SmallRegNet did not meet the AUROC
  improvement rule against ridge at any of these sizes. Ridge met the
  reverse AUROC rule in five of the six tissue-by-size groups, with
  mixed results in breast at N=5.
- **Prior and NetREX.** Across N=5, 10 and 20, ungated nAP was greater
  than the prior on all 24 draws, but against the prior the practical
  improvement rule was met in breast only at N=20 and in lung at all
  three sizes. Against NetREX the cross-tissue nAP improvement rule
  was met at N=10. Full-ranking AUROC met the improvement rule against
  both the prior and NetREX at all three sizes in both tissues.
- **Prediction.** The original ungated adapter lowered MSE relative to
  the unchanged prior on all 48 draws. Ridge and intercept-only had
  lower MSE on all 48, and recalibration had lower MSE on 46.
  No sample size satisfies the cross-tissue prediction rule against
  both ridge and recalibration. Prediction and network ranking support
  different claims.
- **Threshold robustness.** The original N=35 breast-versus-prior
  failure stands. At 1e-4, the original met the nAP criterion against
  ridge in breast (+0.00253 median, three wins) and lost all four lung
  comparisons (−0.00339 median). Its low-N nAP advantage over ridge
  is a full-ranking finding. The approved threshold sensitivity was
  evaluated at N=35.
- **Prior wiring.** Reapplying the approved rules to the saved
  uniform-anchor rewiring control confirmed a benefit of the original
  prior. Median final nAP differences were +0.01173 in breast and
  +0.02279 in lung, with four wins in each. The gains measured from
  each starting point favored the original by medians of +0.00126
  and +0.00981, with three and four wins, respectively.

The sample-size summaries and per-draw records are in
`outputs/final_task3_v2/summary.md`, `per_draw_metrics.csv`,
`paired_differences.csv`, and `paired_summary.csv`. Phase 3 reused
previously scored pyHLicorn networks, with incomplete low-N observations
reported descriptively. The N=35 regression controls were verified using
the exact saved CSV inputs.

## Donor-pairing results

The full-ranking nAP gain denotes the adapted nAP minus the unchanged prior nAP evaluated on the same tissue-specific silver standard. The five fixed seeds were evaluated for each of the eight draws. Each permutation jointly moved TF rows within sex strata, separately in the training and validation partitions of every fold and independently in the final whole-A refit. The original unshuffled validation losses, selected strengths, and weights were reproduced as a check. No evaluation labels entered tuning and no held-out expression was used in the shuffle analysis.

| Tissue | Median original gain | Median of draw-wise median shuffled gains | Median retained fraction | Median after excluding original gains below 0.002 |
|---|---:|---:|---:|---:|
| Breast | +0.00422 | −0.00763 | −2.383 | −1.208 (3 draws) |
| Lung | +0.01118 | −0.00266 | −0.229 | −0.229 (4 draws) |

Negative retained fractions mean the shuffled score fell below the unchanged prior. This happened for 20 of 20 breast fits and 19 of 20 lung fits on the full ranking. Breast seed 1002 had a small positive original gain (0.00174), making its ratio sensitive to the denominator. Excluding that draw leaves the diagnostic conclusion intact. The spread in ratios makes the size of the retained fraction sensitive to the draw. The direction of the loss is consistent across all comparisons to the matched original.

At 1e-4, all 40 shuffled fits had nAP below both the matched original and the unchanged prior. The median draw-wise shuffled nAP gains were −0.00870 in breast and −0.00449 in lung. This corroborates the donor-pairing diagnostic at the supplementary threshold. It leaves the failed breast robustness criterion intact. AP and AUROC at each score scale are provided alongside nAP in the per-draw data.

## Interpretation

1. **Donor information.** Keeping donor-matched TF and target expression improved agreement with the silver-standard ranking relative to the specified shuffle. This is evidence that donor alignment matters under the adaptation procedure. The contrast does not identify which sources of donor-level covariation produced the gain.
2. **Numerical ranking.** The original full-ranking nAP advantage over the prior and NetREX is reproducible. Its size and consistency depend on how microscopic coefficients are treated, and it does not extend to a precision gain at the prior edge budget.
3. **Regulatory rewiring.** Neither result establishes biologically meaningful edge additions or causal network changes. The near-zero additions and the expression-derived evaluation target limit that interpretation.

See [structural diagnostics](structural_ranking_diagnostics.md) and `outputs/n35_donor_pairing_v1/summary.md` for per-draw gains, retained fractions, and threshold results. The accompanying `per_draw.csv` includes all AP, nAP, AUROC and precision scores, and the per-draw JSON files preserve permutation maps, A-only tuning losses and input hashes. The original fitted networks and manuscript were not modified.

## Task 4. NetREX material-change gate

On LUAD N=35 seed 1002, increasing the native budget from two bootstraps
and 1,000 iterations to four and 1,500 improved nAP from 0.02358 to
0.02729. The original NetREX score was slightly below the frozen
SmallRegNet score on that draw. The new NetREX score was higher by
0.00362. Support Jaccard was 0.73646. All four bootstraps converged below
the original iteration cap, and the first two reproduced the archived
consensus exactly. The change is attributable to the added bootstraps
for this fit. The overall benchmark has yet to be assessed at the
increased budget.

[NetREX sensitivity details](netrex_sensitivity.md)

**Recommendation.** Keep the independent intercept as the sole candidate
for validation. Its eight-draw N=35 prediction and ranking results
justify testing it across the frozen size panel. Adoption should wait for
that comparison and PI review of the comparator-budget sensitivity.
The existing intercept results concern adaptation of supported weights.

**Review gate.** Work stopped before Task 5 and before the broader
intercept fits. No manuscript edits or model adoption were made.

## Expanded NetREX comparison and PI review gate

The authorized four-bootstrap native NetREX comparison is complete for
all eight frozen N=35 tumor draws. Each fit reused its archived
A-only-selected setting and seed, with a 1,500-iteration cap. The
two-bootstrap results are preserved. This follow-up evaluates ranking
agreement on the same previously examined silver standards.

| Comparison against four-bootstrap NetREX | Breast median nAP difference (wins) | Lung median nAP difference (wins) |
|---|---:|---:|
| Frozen ungated, full ranking | +0.00422 (4/4) | +0.00410 (3/4) |
| Frozen ungated, 1e-4 | +0.00170 (2/4) | +0.00103 (2/4) |
| Exploratory intercept, full ranking | +0.02055 (4/4) | +0.02352 (4/4) |
| Exploratory intercept, 1e-4 | +0.01513 (4/4) | +0.01771 (4/4) |

The original ungated adapter meets the approved full-ranking nAP rule
in both tissues and misses the thresholded rule in both. The intercept
meets both nAP rules. Its full-ranking AUROC gains also clear the margin
in both tissues. At 1e-4, NetREX leads on AUROC in all eight draws.
NetREX leads at the prior-sized edge budget in all eight draws at both
score scales. The intercept's best-supported result is improved AP and
nAP agreement across the ranking. The precision result limits claims
about the top-ranked shortlist.

**Budget sensitivity triggered the stop rule.** Two- versus
four-bootstrap support Jaccard was 0.736–0.840 across the eight draws,
below the approved 0.90 limit in every draw. LUAD seed 1003 crossed
both metric-change margins for nAP (+0.00268) and AUROC (+0.01107) in
addition to the earlier material findings for LUAD seed 1002. All 32
native bootstrap fits converged below 1,000 iterations. The shared
two-bootstrap resampling sequence was verified in all eight draws and
reproduced the archived ranking exactly in six. The prefix rankings
differed for seed 1001 in both tissues, which limits attribution of
those differences to the additional bootstraps alone. The exact-prefix
draws independently establish support sensitivity to bootstrap budget.
The four-bootstrap benchmark is a stronger comparison and the effect
of further bootstraps remains unknown.

**Ridge and prediction at N=35.** Comparing existing matched Task 2
and Task 3 results, the intercept candidate exceeds ridge on nAP in all
eight draws, with breast and lung median gains of +0.01945 and +0.02001
on full rankings and +0.01425 and +0.01427 at 1e-4. Ridge leads on
AUROC and held-out prediction in all eight. Relative to ridge, the
candidate's median held-out MSE is 17.8% higher in breast and 21.3%
higher in lung. Against the frozen adapter, the candidate's median MSE
is 20.0% lower in breast and 31.8% lower in lung. Its median MSE
advantage versus prior recalibration stays within the 1% margin in
each tissue, and it beats intercept-only prediction in all eight
draws. These findings concern N=35. The previously approved
full-ranking low-N nAP finding for the frozen adapter remains distinct
from the pending broader intercept validation.

**Recommendation.** Retain the frozen benchmark and keep the intercept
as the sole candidate. The N=35 nAP gains against four-bootstrap NetREX
and ridge survive 1e-4, while broad structural superiority and
comparator stability remain unestablished. No originally absent edge
crossed 1e-6 in the intercept fits. The results support adaptation of
existing regulatory weights. The breast 1e-4 result for the original
adapter versus the prior remains a limitation.

The authorized stop for further NetREX budget sensitivity was applied
after the eight-draw comparison. Broader intercept fits and curated
interaction support await PI review. The manuscript and benchmark
models were preserved.

[Expanded NetREX report](netrex_expanded_comparison.md)

## Final approved activities

### NetREX replay audit

The accepted four-bootstrap results are a subsequent sensitivity analysis.
The read-only audit verified the archived inputs, solver hash, original
settings and matching seeded resamples. All affected runs converged below
the original cap. The archives do not contain per-bootstrap ranks,
coefficient or objective trajectories, or numerical-environment details
that could identify the first point of divergence. Numerical sensitivity
near hard edge-selection cutoffs is plausible. No further NetREX runs
were launched. [Replay audit](netrex_expanded_comparison.md#read-only-investigation-of-the-two-replay-discrepancies)

### Curated interaction support

All four methods exceeded the prespecified degree-aware CollecTRI
enrichment rule in both tissues at matched prior-sized budgets. The
intercept and prior shortlists were identical in all eight draws.
The original adapter replaced at most one edge per draw, and the
curated hit counts were identical for the prior and both adapter variants.
Neither variant cleared the practical margin against NetREX. This
bounded analysis supports plausibility of the shortlisted interactions
and cannot distinguish reweighting of the same edges.
[Curated interaction analysis](curated_interaction_support.md)

### Full frozen-panel intercept validation

All 48 draws were evaluated at N=5, 10, 20, 35, 50 and 100. The
comparison reused existing regression controls and evaluation cohorts.
Eighteen low-N cluster repeats had archived evaluation scores and no
local coefficient files. Their original weights were reconstructed
using the frozen A-only procedure, and the full-ranking metrics and
held-out MSE matched the archive before thresholded scoring. The full
panel remains a subsequent methodological investigation on previously
examined cohorts.

- **Against the frozen adapter.** The intercept reduced held-out MSE
  on all 48 draws. The tissue-by-size median reductions were 15.8–33.7%.
  It met the 0.002 nAP rule on the full and 1e-4 rankings in both tissues
  at every tested size from 10 through 100. Precision at K and
  thresholded AUROC were practically similar throughout. At N=5, nAP
  remained practically similar and full-ranking AUROC declined beyond
  the 0.010 loss margin in breast (−0.02412) and lung (−0.01695).
- **Against the unchanged prior.** The intercept met the full-ranking
  nAP rule at all tested sizes in both tissues. The thresholded nAP rule
  passed in 11 of the 12 tissue-by-size comparisons. At breast N=5 the
  thresholded median gain was +0.00197 with three wins, just below the
  0.002 margin. The frozen adapter's prior comparison remains in the
  record with its original interpretation.
- **Against dense ridge.** The intercept met the nAP rule on both
  rankings in both tissues at N=5, 10, 20, 35 and 50. At N=100 that
  pattern continued in breast. In lung, full-ranking nAP was
  practically similar and thresholded nAP favored ridge (−0.00913
  median for the intercept, zero wins). Ridge had lower held-out MSE
  and higher AUROC in every draw. At the prior-sized K, the intercept
  met the precision margin at N=5 and 10 in both tissues and at N=20
  in lung. Its precision advantage was size- and tissue-specific.
- **Prediction controls.** Intercept median MSE gains over prior
  recalibration met the 1% rule in both tissues at N=5, 50 and 100,
  and in lung at N=10. Recalibration and the intercept were practically
  similar in the remaining groups. Intercept-only prediction had lower
  MSE than the intercept candidate in all eight N=5 draws.
- **Support.** Every intercept fit at N≤35 had zero originally absent
  pairs above 1e-6. At N=50 and 100, some crossed 1e-6, with a maximum
  magnitude of 2.30e-6. Across all 48 draws, no originally absent pair
  crossed 1e-4. This pattern supports the interpretation of adaptation
  through reweighting existing regulatory edges.

[Intercept panel validation](intercept_panel_validation.md)

### Recommendation for PI decision

I recommend the unpenalized-intercept adapter as the final formulation
for the paper, with the frozen ungated adapter retained as the original
benchmark and ablation. At N=35 the candidate cleared the practical
prediction-improvement criterion against the original, and its nAP
advantage against ridge and four-bootstrap NetREX survived the 1e-4
diagnostic in both tissues. The full panel extends the practical nAP and
MSE gains against the frozen adapter to the five tested sizes from
N=10 through 100. The N=5 AUROC trade-off and weaker lung N=100 ridge
comparison bound that recommendation. The central claim is
prior-anchored weight adaptation and improved nAP agreement under
the tested small-cohort conditions. Relative predictive performance,
AUROC and the top-edge shortlist require their own claims.

The two final analyses and the read-only NetREX audit are complete.
The manuscript, original networks and benchmark remain preserved.
Implementation adoption and manuscript revision await the PI decision.
