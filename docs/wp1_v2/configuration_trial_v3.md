# PI-requested configuration timing trial

The PI requested checking the current runs and trying min-coreg-support=.2,
max-coreg=3 and n-jobs=8. The existing v2 queue and its outputs stay unchanged.

Run only the first 25 source-defined targets, in fixed order, for breast main,
lung main and the slow breast normal control. All source patients, feature
selection, normalization, other inference parameters and software are frozen v2
inputs. Outputs use `outputs/configuration_trial_v3/`, separate from v2.

This is a small resource trial, not a silver-standard performance search or a
new comparative study. Wall times can differ with machine load; model counts
and runtime cannot establish better biological inference. A full switch would
require a prospective configuration amendment and consistent network generation.
