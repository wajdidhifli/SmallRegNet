# Isolated pyHLicorn performance patch

Prepared 2026-11-17 against pyHLicorn commit
`a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda`.
Deliverable: `../patches/pyhlicorn_performance.patch`.
The installed package, upstream checkout, study settings and running jobs were not modified.
All 28 installed Python-file hashes and the native binary still match the recorded provenance.

## Changes

- Screen candidate regulator sets in bounded NumPy blocks instead of running several Python/NumPy calls per candidate. Preserve enumeration, support comparisons and diagnostic counts. RAM, disk and legacy iterators remain supported. Temporary-array block sizing uses an 8 MiB target per major array; this is not a bound on total process memory.
- Prepare sorted group memberships once per target and reuse views during both native pair-selection passes. Cache size scales with memberships, not the Cartesian product. Native code, tie retention and model feature ordering are unchanged.
- Advance the joblib progress bar using completed tasks. Preserve ordered results and existing dependency requirements.

No scientific parameters or fitting/scoring definitions change. No package installation has been performed.

## Validation

125 tests passed (84 existing tests and 41 added cases), including exact DataFrame equality against the pinned screening implementation for eight random seeds, four support thresholds, OLS and unfitted models, RAM and streaming inputs. Pair selection matches the pinned implementation across block sizes, shared regulators and rank limits, including boundary ties. Existing tests cover native scoring, bounded memory, disk candidate stores and parallel inference. An event-based test confirms progress advances when a later task completes while the first is blocked, with results still returned in input order.

The patch passes `patch --dry-run -p1` against the pinned archive. The new differential tests use `PYHLICORN_REFERENCE_ROOT`; without it those comparisons are explicitly skipped, while the progress test still runs.

## Timing

Median of three sequential invocations per case after a separate profiling invocation. Python 3.12.9, NumPy 2.0.2; `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The same native binary is used by both versions. Timing excludes fingerprinting; the source case includes loading into HLicorn, candidate mining, screening, ranking and OLS, with CSV loading outside the timer.

| Case | Pinned | Patched | Speed ratio |
|---|---:|---:|---:|
| Synthetic pair selection | 0.0150 s | 0.00219 s | 6.9× |
| Synthetic candidate screening and ranking | 0.0598 s | 0.00405 s | 14.8× |
| First frozen BRCA normal-control target, end to end | 2.048 s | 0.572 s | 3.6× |

All three cases have matching serialized output SHA-256 hashes across both versions and all repeats. The real-source target retains 734 models because boundary ties are preserved. DataFrame benchmark fingerprints serialize floats at 15 decimal places; the differential unit tests separately require exact equality.

These are small local measurements, with the existing study running in the background. They establish a performance improvement for the measured cases, not a full-network runtime estimate or biological improvement. No extra full-network experiment was launched. Binary profiler files remain local; readable profiles, timing JSON, test log and provenance are retained here.

## Reproduce locally

From SmallRegNet, using the already prepared isolated copies:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH=development/pyhlicorn_performance/optimized \
PYHLICORN_REFERENCE_ROOT=development/pyhlicorn_performance/baseline \
python -m pytest -q -p no:cacheprovider development/pyhlicorn_performance/optimized/tests

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python performance/benchmark_pyhlicorn.py \
  --package development/pyhlicorn_performance/optimized \
  --case source_one_gene --repeats 3 --out /private/tmp/patched_timing.json
```

Use `--package .../baseline` for the reference measurement; other cases are `pairs` and `screen`. Use a fresh output path to preserve earlier records. The source case requires the existing frozen BRCA normal-control input files.

To evaluate elsewhere, extract two checkouts of the pinned commit, build or copy the matching native extension into each, and apply the patch only to the candidate checkout with `patch -p1`. Point `PYTHONPATH` to that checkout and `PYHLICORN_REFERENCE_ROOT` to the unchanged reference. No new dependencies are required. Installing this patch for study inference would change the frozen software hashes and requires a prospective software/provenance amendment first; the current runner will correctly reject unrecorded changes.
