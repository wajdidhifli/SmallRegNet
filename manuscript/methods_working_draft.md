# SmallRegNet: working methods draft

**Status: methods and study design only. Comparative experiments, uncertainty
analysis and orthogonal validation are incomplete. This is not a submission
manuscript and contains no claim of adaptation success.**

We study adaptation of normal-reference regulatory networks to small tumor
cohorts within the same tissue. Breast analyses use female GTEx donors and
female TCGA-BRCA tumors; lung analyses use GTEx lung and TCGA-LUAD with
sex-stratified cohort allocation. The main normal references contain80 breast
and266 lung donors. Tumor patients are partitioned into disjoint adaptation
(A), silver-standard (S) and evaluation (E) pools:150/829/100 for BRCA and
150/263/100 for LUAD. Same-tissue normal controls use separate reference,
adaptation and evaluation pools of30/35/15 breast and216/35/15 lung donors.
No network, normalization estimate or learned parameter is pooled across tissues.

Expression is analyzed on the log2(TPM+1) scale, with gene selection and
standardization fitted on the corresponding normal reference. Exact patient
identifiers, source URLs/releases, checksums, feature orders and preprocessing
parameters are versioned. Regulatory nodes are restricted prospectively to
TFs and targets incident to a reference edge with absolute weight greater
than1e-6. This retains1983 targets and1058 TFs for the main breast study and
1912 targets and642 TFs for lung. All methods and evaluation networks use
the same projected universe. Original inference outputs remain preserved.

Prior and silver networks use the frozen pyHLicorn implementation and settings
in configs/wp1_v2.json. Silver inference uses only S and is an expression-derived
reference, not biological ground truth. One predefined disjoint half-split of
S per tissue supplies descriptive reliability diagnostics; a single split
cannot characterize variation over patient partitions. Pairwise weights are
a deterministic projection of cooperative models, not an exact representation
of their nonlinear mechanisms. Target-only pyHLicorn uses only its A draw,
the full frozen inference universe and then the same reference-node projection.

The reference model has a Gaussian latent representation of TF activities,
p(z|R)=Normal(R,epsilon_prior^2 I), and a reference-masked linear Gaussian
decoder p(X|z)=Normal(z W^T,sigma_obs^2 I). A free linear mean encoder and
diagonal shared posterior variance define q(z|X). Decoder support remains
constrained by the reference network; free inverse-encoder connections do not
constitute new biological network edges. The conditional prior variance is.1.
Reference training maximizes an ELBO with beta annealing from0 to1 over200
steps, followed by beta1. Reconstruction expectation is integrated analytically
for the linear Gaussian decoder. Neural parameters use Adam at.001 for10000
full-batch CPU steps; the shared observation variance is updated to its exact
conditional optimum under that expected likelihood. Loss terms sum feature
dimensions and average patients. Source-only numerical and encoder-capacity
checks motivated this recipe before any tumor adaptation comparison.

The reference prediction conditions only on measured TF expression. Marginal
predictive gene variance is v_i=sigma_obs^2+epsilon_prior^2 sum_r W_ir^2.
The perturbation statistic is S_i=mean_patients[(X_i-Decoder(R)_i)^2]/v_i.
Target expression enters the residual, not inference of the latent state or
fitting of v_i at scoring time. This model-implied normalization does not by
itself establish calibrated gene-level tests, false-discovery control or
posterior uncertainty over edges. The deterministic AE and historical
observation-only score are distinct controls/ablations, not interchangeable
probabilistic models. Any AE/VAE comparison must match encoder freedom and
scoring path or identify those confounds.

Selected genes have population-Z standardized log1p scores above.5. Constant
scores select no genes; there is no forced top-k fallback. Adaptation minimizes
mean target reconstruction error plus a quadratic anchor to the untouched
projected prior. Gene-specific strength is mu_0/(log1p(S_i)+1e-8); coefficient
penalties include1/(abs(W0)^.5+1e-8). Nonselected target rows are unchanged
exactly. New edges between retained nodes are permitted by the specified
primary mode, subject to the anchor; no new nodes are introduced. An exact
patient-space solve is used when patients are fewer than TFs. Ungated adaptation
uses all targets with the same score/anchor family. The VAE-free residual
control uses raw prior residual MSE in the fixed source-standardized units,
with the same gate, strength mapping and adapter, without VAE-derived variances.

The primary target size is35, with ten originally frozen, paired A draws per tumor tissue. A compute-driven
amendment reduced the independently evaluated pilot to four completed paired
draws (seeds1001–1004) per tissue before endpoint inspection; the unpaired
completed breast seed1005 is preserved outside this balanced pilot.
The N35 normal-control A pool contains exactly35 donors, so its ten seed-labelled
files represent one unique cohort and are not ten replicates. Methods are the
untouched prior, target-only pyHLicorn, official NetREX2018, simple residual
selection, ungated adaptation and SmallRegNet. NetREX-CF remains conditional
supplementary work; it does not replace NetREX2018.

Tuning uses identical threefold patient splits and a source-ID-selected20%
hidden target set. Each tuned method has nine fixed configurations. Scores,
selection and anchors are recomputed using only training-fold A patients.
NetREX preserves native solver/bootstrap/rank code; validation activities and
sample scaling use visible genes only, followed by inverse transformation
before hidden-gene MSE scoring. Neither S nor E participates in selection.
Equal-error settings use fixed grid order. Failures and nonfinite fits are
retained rather than excluded by observed performance. The validation extension
is an internal model-selection procedure, not an invented native rank-based
expression predictor. Final fitted ranks are scored by inverse positive rank.

The primary structural endpoint is normalized average precision against the
projected S network, (AP-prevalence)/(1-prevalence), using absolute weighted
scores or inverse native ranks over the fixed TF-target universe. Positive
silver edges satisfy absolute weight>1e-6. Degenerate label sets are explicitly
undefined. Separate E prediction uses measured TF values and frozen source
preprocessing; native consensus ranks do not provide signed prediction weights.
Reconstruction and silver agreement do not demonstrate causal rewiring.

**To finish before publication:** complete expensive external/tuned fits and
final refits; lock remaining statistical and prediction-margin decisions before
independent method evaluation; report paired draw dependence, failures, source
and silver reliability limitations, normal controls and all method results;
perform essential ablations and orthogonal support checks; add verified
bibliographic citations, authorship, data/code availability and results-based
claims. Overlapping draw summaries are descriptive, not independent patient
confidence intervals. No confirmatory superiority is asserted here.
