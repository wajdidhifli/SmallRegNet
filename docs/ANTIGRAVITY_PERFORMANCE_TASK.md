# Bounded pyHLicorn performance investigation

Read SmallRegNet/AGENTS.md and docs/wp1_v2/runtime_diagnosis.md. The installed
pyHLicorn version is pinned at a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda.
An existing study run is active: do not modify its installed library or files.

Work in an isolated copy/branch of PyHLicorn, not the running installation.
Profile a tiny source/synthetic case first. Investigate repeated per-target
Python/NumPy candidate screening, allocation/membership reuse and native pair
scoring before selecting an optimization. Fix the input-dispatch progress bar
so it reflects completed work, preserving final output order.

Implement only an evidence-supported execution optimization. Do not change
support thresholds, max-coreg, disjointness, nGRN boundary ties, model ranking,
OLS/CV definitions, numerical precision or study inputs. Do not truncate tied
models to make it faster. Add differential tests against the pinned version:
same selected model identities/order and equivalent coefficients/scores.

No full networks, parameter sweeps, automatic installation, or study restarts.
Return the measured hotspot, patch/commit, test results and a small controlled
timing comparison. Mark anything not established rather than promising speed.
