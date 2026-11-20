# First independent reduced-pilot results

Four completed paired N35 draws per tissue, frozen before endpoint inspection.
This is descriptive evidence conditional on the current patients, reference,
silver estimate and four overlapping draws. Normal controls are not complete.
No inferential seed p-values, confirmatory intervals or superiority claim.
Raw per-draw results/evidence are outputs/n35_pilot_evaluation_v1/results.json;
all-method means are n35_pilot_results_v1.md. A visual summary is figure.png
in that evaluation output folder. No fitted model or hyperparameter changed.

## Findings

- Full SmallRegNet AP_norm: BRCA.015898 versus prior.015575 (difference+.000323);
  LUAD.026238 versus prior.027792 (difference-.001554). It beats NetREX in
  all4 breast draws but loses to it in all4 lung draws. The original
  both-tissue/both-comparator success criterion is not met by this pilot.
- Ungated adaptation has higher AP_norm and lower held-out expression MSE
  than full SmallRegNet in every retained draw in both tissues (8/8).
- Simple residual selection has higher mean AP_norm and lower mean E MSE
  than full SmallRegNet in both tissues. Full loses on AP in4/4 breast and
  3/4 lung draws; loses on E MSE in3/4 draws in each tissue. The pilot provides
  no demonstrated incremental benefit of the VAE-based selective score.
- Full SmallRegNet reduces held-out MSE relative to the untouched prior in
  every draw; mean reductions are39.0% breast and27.2% lung. Thus adaptation
  has useful predictive effects, but those improvements are not unique to
  the full method and cannot substitute for the structural primary endpoint.
- The full gate selects565–580/1983 breast targets and546–554/1912 lung targets
  in the retained draws, leaving most target rows at the prior. This suggests
  examining whether selective adaptation is too conservative for broad
  normal-to-tumor shifts. It does not prove a biological mechanism: independently
  selected regularization and expression/platform/composition effects also
  differ, and no matched-hyperparameter gate ablation has been run here.

## Recommendation

Do not spend the remaining ten-seed compute budget on the unchanged method
now. The pilot has answered the immediate feasibility question: the full
VAE/selective formulation is not the strongest observed method. Preserve and
report the negative finding instead of expanding to seek favorable seeds.

The smallest informative next work is the normal-control/internal-method
check and careful examination of the selection/anchor behavior, not a new
neural architecture or broad grid. Keep that explicitly diagnostic. Full
external-control fits, orthogonal evidence and an appropriate uncertainty
plan remain necessary for a mature publication; they are not assumed done.
If methods are revised using these findings, call subsequent reuse of S/E
exploratory and obtain fresh independent evidence for confirmation. A strictly
unchanged extension can be reported transparently alongside this initial pilot.
A boundary-conditions paper is a possible direction, not a guaranteed
publication from negative point estimates alone.
