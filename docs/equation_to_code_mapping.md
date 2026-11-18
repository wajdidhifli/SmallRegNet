# Equation-to-code mapping

**Update 2026-11-18:** The PI has now supplied the original master’s thesis.
See [the thesis alignment review](thesis_method_alignment.md) for verified
AE/VAE equations and page references. Statements below about the missing thesis
describe the historical WP0 audit.

No identifiable original student thesis was supplied. Equation numbering below
is **only** the sequential displayed equations in
`GRaPE_script/bioinformatics/main.tex`, not verified thesis numbering. The other
`legacy/paper` manuscript describes a different AE and contains placeholders.
An exact thesis mapping remains blocked until the original thesis is supplied.

`GRaPE/` means `/Users/wajdi.dhifli/Desktop/GitHub/GRaPE_script/`.

| Draft equation / symbol | File:function and source lines | Verified relation / discrepancy |
|---|---|---|
| Eq 1, x=zW+noise | `GRaPE/smallRegNet/src/simulation/simulation_data.py:98–123`, `targets_expression` | Target-by-regulator stored W is transposed in R@W.T; additive Gaussian noise |
| Eq 2, heterogeneous regulator variance | Same file `regulators_expression:71–95` | Per-regulator standard deviations drawn before Gaussian expression; check std vs variance parameterization in manuscript |
| H-LICORN-style simulation, no matching numbered equation | `GRaPE/smallRegNet/src/simulation/licorn_sim.py:39–84` | Sparse signed weights, correlated TF blocks, optional cooperative term; `coop_and=0` default is linear, not full cooperative inference |
| Eq 3, AE reconstruction + latent alignment | `GRaPE/smallRegNet/src/models/autoencoder.py:36–45,78–87`; `smallRegNet.py:184–229` | Masked sigmoid encoder and masked linear decoder; MSE alignment with measured R |
| Encoder mean, not separately numbered | `GRaPE/smallRegNet/src/models/variational_autoencoder.py:86–110,370–392` | Masked mean includes independent signed `fc_weight` and sigmoid gate; free mean has no prior support mask |
| Eq 4, decoder | Same file `SmallRegNetVAEDecoder.forward:141–151` | z@(W_dec*dec_mask), layout R×T; both VAE variants share masked decoder |
| Eq 5, conditional prior / ELBO | Same file `SmallRegNetVAE.elbo_loss:231–267`, free variant `443–462` | KL(q||N(R,epsilon I)); epsilon is variance; averages dimensions instead of summing; reconstruction is ordinary MSE |
| Observation variance σ_obs² | Same file `193,426` and losses above | Scalar initialized -4.6 in log-variance representation; absent from objective, no gradient; not learned or per-gene |
| Eq 6, perturbation score | `GRaPE/smallRegNet/src/perturbation.py:_score_vae:138–161` | Mean residual²/exp(log_sigma_obs), evaluated at measured R, not expectation under q(z|x) |
| Eq 7, log-score Z | `GRaPE/smallRegNet/src/finetune_en.py:_select_flagged:31–38` | Population std+epsilon; threshold 0.5 in real notebook, not draft 2.0; forced top-five fallback |
| Eq 8, selective adaptation loss | Same file `_fit_gradient_en:119–165`, `finetune_gradient_en:168–184` | Direct regression MSE + score-weighted adaptive elastic-net ΔW anchor; no ELBO; sum penalty versus mean data term |
| Eq 9, gradient selection mask | Same file `129–147,162–164` | Only flagged columns change; exact zero delta assembled for other columns; benchmark `_no_add` separately zeros new edges |
| Source/evaluation GRN projection | `GRaPE/result_real_data.ipynb`, cell 5 `build_W_from_licorn` | Sums coefficients across all candidate records; distributes complex coefficients equally; forces individual repressors negative; not a documented single-model extraction |
| AUPR_norm, unnumbered | `GRaPE/grn_compare.py:_aupr:85–90` | (AP−prevalence)/(1−prevalence), positives W_silver!=0, scores abs(W_after), full R×T universe |
| Figure r(ΔW), unnumbered | `GRaPE/grn_compare.py:_wcorr:93–96`; notebook cell 12 | Actual Pearson(W_after,W_silver) on abs(W_silver)>1e-6; not a delta correlation |
| Alternative delta recovery | `GRaPE/smallRegNet/src/smallRegNet.py:finetune_metrics:711–875` | Union prior/evaluation supports; change labels thresholded at evaluation-derived percentile; signed delta Pearson on selected changed edges; prior zero forced |
| Network density | `GRaPE/grn_compare.py:109–118` | abs(W)>1e-6; differs from exact nonzero AP labels; gains/losses same tolerance |
| Legacy AE separate objective | `legacy/grn_masked_autoencoder.py:290–367,749–867` | Reference reconstruction+regulator supervision; adaptation encoder/decoder deltas with L1 and no regulator supervision |

The statistically defensible implementation needs separately named support
recovery, final-weight agreement and delta-recovery endpoints. Exact choices
are WP1 protocol decisions, not corrections silently applied during WP0.
