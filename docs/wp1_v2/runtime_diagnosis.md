# Investigation of slow breast normal-control inference

The running v2 breast normal-control job uses30 source donors, roughly1250 TFs,
about1960 eligible targets and423850 mined candidate co-regulator sets. No run
or inference setting was changed during this investigation.

Observed facts:

- Four loky workers were each using about99–100% CPU. The parent waited for
  workers. This snapshot does not show a deadlock, idle CPU or a RAM-cap stall.
- Twelve worker-stop warnings were present. They must remain in the raw log;
  the log does not establish whether they reflect memory-growth recycling or
  another cause. They are not proof of out-of-memory failure.
- `core/hlicorn.py:315–322` wraps the input task generator in tqdm. Its count
  tracks dispatched tasks, not completed target fits.100% can precede completion
  of the last expensive tasks. Earlier chat ETAs based on this bar were unreliable.
- `core/oneGeneHlicorn.py:54–69` loops through the entire candidate collection
  for each target, using small NumPy operations for singleton/conjunction checks
  and constructing candidate-group arrays. Roughly1960×423850 is830million
  candidate-loop iterations, before considering activator×repressor pair scoring.
- The pair search has capacity `(n_act_groups+1)*(n_rep_groups+1)` per target;
  the global candidate count is not that Cartesian pair count.
- `nGRN=100` is a rank cutoff with ties, not a100-model work limit. All eligible
  pairs are ranked before retained models undergo OLS.
- A3-second macOS stack sample of one busy worker (pid56591) captured extensive
  Python/NumPy array allocation/copying as well as native pair scoring. This is
  a short sample of one phase/worker, not a full-run time attribution. The raw
  sample is `/private/tmp/smallregnet_worker_sample.txt` on this host.

The proposed .2/3/8 trial confirmed this is not solely a candidate-count issue:
the30-donor control retained35196 models for25 targets and took272.52s total.
Its input progress bar reached100% near31s, while the full fit took269.93s;
this is consistent with dispatched-task progress and a costly tail, not proof
that export consumed the difference. The test did not identify the precise
full-run bottleneck or establish a controlled speedup factor.

Recommended engineering work: profile and optimize exact candidate screening,
array/membership reuse and completed-task progress reporting in an isolated
pyHLicorn checkout. Preserve disjointness, support semantics, boundary ties,
coefficients and deterministic output ordering. Do not edit the installed
library while running workers may import it. Any optimized version needs
equivalence tests and new software provenance before use in this study.

No further full configuration batch was launched.
