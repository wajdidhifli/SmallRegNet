# Comparator review for the new study

2026-11-16. No comparator study experiment has run; old numerical results are
irrelevant to this review.

## NetREX2018 — mandatory

Official [publication](https://www.nature.com/articles/s41467-018-06382-z)
and [NCBI source](https://github.com/ncbi/NetREX) identify the implementation.
Retrieved `NetREX.py` and README at exact commit
`6c1d5856498ca229a8a1a41206827b1439fdac3b`, rather than adopting the student's
CF implementation. Source hashes are in `software_provenance.json`.
Upstream files are held locally under ignored `external/netrex/`; no license
for redistributing those files is asserted by this project.

Inputs: target×sample expression (headerless TSV) and target×TF prior support
(labelled TSV), with exact target ordering agreement. Algorithm estimates latent
TF activities, so it does not use the observed TF mRNA covariates supplied to
the regression adapters. This is a documented method-specific input difference,
not permission to add external information. Give it the same target patients,
target/TF universe and binary support of the same normal prior.

Output: positive edge ranks, where1 is best and0 means no prediction. Structural
AP must score inverse positive rank; using abs(rank) would reverse quality.
Native rank consensus cannot be interpreted as signed regulatory weights.
Do not fabricate NetREX ΔW correlations or E predictions from rank output.

Compatibility work identified directly in source:

- `DataFrame.from_csv` is removed in current pandas; replace only the reader
  through a documented adapter, preserving header/index semantics.
- Uses `np.matrix` and `np.random.random_integers`; verify modern numerical
  equivalents without changing matrix multiplication/broadcasting.
- Every TF must have at least one prior edge. Select the source-defined
  prior-supported TF universe for **all methods** only if explicitly approved;
  otherwise a parity exception/adapter policy is required. Do not silently
  remove TFs only from the comparator or consult the silver network.
- Constructor internally min-max scales each sample across genes and builds a
  thresholded correlation Laplacian. Preserve and disclose native preprocessing;
  it uses that run's allowed input only, without S/E or joint-cohort fitting.
- Default total-edge setting is undefined when prior density<=.01. Pass an
  explicit prespecified `-t`; sparse normal-prior networks cannot rely on that
  upstream default branch.
- Upstream minimum iteration/objective tolerance depends on universe size;
  record it and all random seeds. Bootstrap rank aggregation is internal
  algorithm behavior, not patient uncertainty for the new study's contrasts.

Candidate tuning grid (.6/.75/.9 retention ×1/1.2/1.5 total-edge ratio) is nine
settings. No silver-standard or final-test score selects a setting. The shared
non-oracle validation contract must be implemented and approved before fits.
Pure in-sample NCA reconstruction on a held-out patient's own targets is not
independent held-out expression prediction. A checksum-pinned I/O subclass now
replaces only removed pandas readers, preserving upstream sample scaling and
all solver equations. A fabricated8-gene/2-TF/10-sample smoke test executes
three native solver iterations and verifies finite matrices; rank conversion
and checksum rejection are tested. This establishes runtime compatibility,
not equivalence against a historical supported environment or study performance.
The14-test suite passes with four inherited matrix-deprecation warnings.

## NetREX-CF2022 — conditional

The [authors' paper](https://www.nature.com/articles/s42003-022-04226-7)
and [official repository](https://github.com/EJIUB/NetREX_CF) describe gene×sample
expression and gene×TF prior matrices as the required inputs. The repository
allows a single prior and defines normalization to[0,1] before combining multiple
priors. Therefore it is compatible with this task in principle; missing ChIP
data alone is not an exclusion reason.

Proposed status: conditional supplementary comparator, pending verified source
snapshot, normalized prior-confidence policy, modern implicit factor orientation,
solver tests and a fair non-oracle tuning budget. The old shim's comments of
equivalence are not evidence of validation. If engineering or mathematical
compatibility fails, disclose the precise failure before adaptation rankings;
do not exclude the method because results are unfavorable. It cannot replace
mandatory NetREX2018.

No LIONESS/SSN, GENIE3/GRNBoost2, PANDA, survival predictors or single-cell
competitors were added.
