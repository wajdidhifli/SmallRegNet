# Rewired-prior comparison

This secondary comparison was authorized after the main panel was evaluated.
It tests whether the placement of prior weights helps uniform-anchor
SmallRegNet on the four frozen N=35 tumor draws per tissue.

For each tissue, generate three fixed rewires (random seeds 3101–3103)
using ten accepted bipartite edge swaps per supported edge. A swap exchanges
two TF endpoints across distinct target genes, preserving the in-degree of
each target, the out-degree of each TF, and the signed weight multiset
within each target. Support uses the frozen 1e-6 threshold. Subthreshold
entries stay fixed. Each rewired prior is reused across the four draws.

Fit the same uniform-anchor adaptation to the original and rewired priors.
Tune each fit on the original three adaptation folds, hidden genes and
nine-value grid. Compute normalized AP against the same disjoint tumor
silver standard and its change from the corresponding starting prior.
Report held-out MSE and precision at the original prior edge budget as
secondary diagnostics. Show paired draw-level results, comparing the
original prior with the mean across rewires as well as retaining each
rewire's scores. The overlapping draws and three rewires support a
descriptive comparison.
