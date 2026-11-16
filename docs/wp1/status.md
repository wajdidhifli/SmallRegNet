# New study: WP1 status and review package

2026-11-16. The PI authorized proceeding with the new study in this chat.
Legacy results are archived and do not inform its scientific decisions.

Completed:

- Downloaded the1.32GB uniformly reprocessed public TCGA/GTEx expression archive,
  phenotype table, its processing metadata, GENCODEv23 identifier map and the
  official Lambertv1.01 human TF catalog. Recorded SHA-256 provenance.
- Extracted60498 genes for1271 breast/BRCA and779 lung/LUAD samples after
  deterministic donor selection. Source matrices are separate from legacy data.
- Prepared candidate A/S/E pools, normal reference and negative-control donor
  pools,120 main target draws,80 normal target draws and20 silver half-manifests,
  including all paired overlap summaries. One sample per patient/donor.
- Prepared source-only feature selection/scalers and four inference-input sets.
  No S/E gene selection or preprocessing fitting occurred.
- Implemented explicit AP_norm, signed delta and prediction metrics, ID/split
  validation, manifest preservation, isolated inference inputs, deterministic
  cooperative-model projection and a226-job inference plan.
- Ran14 meaningful tests successfully, including a checksum-pinned2018 NetREX
  I/O adapter and fabricated-data native solver smoke test; retained `tests.log`.
- Verified installed pyHLicorn source against its clean local commit; retrieved
  the original2018 NetREX source and reviewed CF task compatibility.
- Ran bounded source-only candidate profiling, without generating any GRN.

Main cohort feasibility:

| Tissue | Normal donors | A | S | E | N=35 feasible |
|---|---:|---:|---:|---:|---|
| Breast/BRCA |179|150|842|100|Yes|
| Lung/LUAD |266|150|263|100|Yes|

Two substantive findings require a concrete design review, not a blind sweep:

1. Breast normal donors are80 female/99 male; the BRCA tumors are overwhelmingly
   female. A female-only sensitivity is prepared, but choosing80 female normals
   for the main reference would change the reference-size and control tradeoffs.
2. The full expressed-TF/max-coreg3 candidate reaches the5-million profiling cap
   for breast before enumeration completes. Full inference is not yet shown
   computationally feasible. A bounded max-coreg2 alternative completes at
   419596 breast and85088 lung main-reference candidates, preserving all TFs.
   This is a resource proposal, not a silently changed inference configuration.
   No unapproved TF cap/support increase was applied.

The complete candidate design is in
[benchmark_protocol_candidate.md](benchmark_protocol_candidate.md), with exact
proposed metric definitions, pool sizes, normalization, pyHLicorn settings,
heuristic edge projection, numeric diagnostic rules and statistical plan.
It explicitly labels unapproved choices and remaining comparator/model work.

**WP1 is in progress, not complete.** No study GRNs, split-half structural
reliability estimates, prior-headroom results, comparative adaptation runs or
publication performance claims exist yet. The inference configuration has not
been falsely marked frozen/approved. Candidate manifests are versioned for
review and may not be used as approved inference manifests.

Recommended next action: resolve the breast sex policy and computationally
feasible inference universe/configuration, then approve and commit that exact
manifest/config version. Execute WP1 diagnostic networks, finalize comparator
and uncertainty feasibility, and obtain the protocol's required sign-off before
comparative adaptation experiments.

Reproduction commands from the project root:

```sh
python scripts/prepare_wp1.py --metadata-only --header-archive data/raw/TcgaTargetGtex_rsem_gene_tpm.gz
python scripts/plan_networks.py
python -m pytest -q
```

The first full extraction was `python scripts/prepare_wp1.py`; it deliberately
refuses to overwrite processed matrices. For full replay, use an isolated fresh
workspace with the same raw-file hashes. Public downloads are locally available
for research; no unrestricted redistribution rights are assumed. Cite the
original cohort/recompute and TF resources when releasing results.
