# Proposed settings: small source-only trial

Tested support .2, max-coreg3 and eight workers on the first25 frozen targets,
using the existing source pools and no silver-standard or adaptation outcomes.

| Source pool | Patients | Total wall time | Retained models | Effective workers |
|---|---:|---:|---:|---:|
| Female breast reference |80|10.75s|5890|8|
| Lung reference |266|3.04s|2062|8|
| Breast normal-control reference |30|272.52s|35196|8|

The earlier 25-target breast reference pilot under v2 took about24s, with four
workers and max-coreg2/support.1. That suggests a useful improvement for the
main breast source, but timings were not collected under identical machine load
or identical wrapper postprocessing. No controlled speedup factor is claimed.

The small breast normal control remains expensive despite its smaller candidate
count. Its target progress bar completed around31s, while the complete inference
fit took269.93s. Do not estimate total runtime from that progress bar alone.
Boundary ties retained35196 models for25 targets, far above100 per target.
No same-size completed v2 control pilot exists, so this does not establish that
the proposed control configuration is faster or slower than v2.

Conclusion: promising for the main references, not a uniform speed guarantee.
No biological accuracy, small-N reliability or full-network runtime conclusion
is established. All raw trial outputs are in `outputs/configuration_trial_v3/`;
full parameters, hashes and metadata are in `configuration_trial_v3_results.json`.
The original v2 queue was not changed and no new full batch was launched.
