# WP0 experiment inventory

Paths prefixed `GRaPE/` are relative to the external `GRaPE_script` folder.
Full file paths, sizes and SHA-256 digests of 600 files are recorded in
`audit/file_manifest.csv`; this table summarizes their scientific roles.

| Artifact | Contents / availability | Provenance limits |
|---|---|---|
| `legacy/` | January AE, YAMLs, quick start, eight pytest functions, checkpoint, data scripts, paper | Different architecture from VAE notebook; no release lock or Git history in new workspace |
| `legacy/data/tcga_reference.csv` | Reduced pan-cancer expression table and dataset_info.json | Selection script randomly samples up to 1000 columns and selects variable genes globally; not BRCA/LUAD manifests |
| `legacy/data/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz` | Local Xena expression archive | Dataset basename available; release, checksums-at-download and cohort eligibility not certified |
| `GRaPE/matrices_expression_memoire/breast_regulators.csv` | 1554×1594; sample UUID rows | Patient mapping/status not established |
| `GRaPE/matrices_expression_memoire/breast_targets.csv` | 1554×18344 | Row IDs exactly align with regulator matrix; no missing entries or duplicate IDs/columns |
| Bladder regulator/target files in same directory | 436×1594 and 436×18344 | Same alignment/missingness checks pass; UUIDs identify samples, not verified distinct patients |
| `GRaPE/Breast_Bladder_GRNs/breast_GRN.json` | 545,199,882 bytes; metadata and candidate-model GRN records | Original inference commit/config, sample manifests, train/evaluation isolation absent from inspected metadata |
| `GRaPE/Breast_Bladder_GRNs/bladder_GRN.json` | 461,906,112 bytes; same schema | Kept immutable for WP0; “truth” legacy variable is an inferred silver standard |
| `GRaPE/tcga_matrices/` | Duplicate breast/bladder expression; normal and normal-log2 matrices; BRCA-normal expression/discretizations/metadata/TF and target lists | Local material for later feasibility review; not verified GTEx or a frozen same-tissue study |
| `GRaPE/result_real_data.ipynb` | Correct filename, singular `result`; deterministic seed9, VAE 800 epochs, source max1000, N=5/35/100 comparison | Mostly unexecuted/cleared cells; saved CSV/cache artifacts retained |
| `GRaPE/script_dhifli.ipynb` | Synthetic main notebook, 48 cells; 150 targets, 50 regulators, 1000 reference samples, seed9, 3000 epochs | Obsolete import paths; saved state and circular validation risks |
| `GRaPE/lecture_TCGA.ipynb` | Data exploration notebook | Not a frozen data processing pipeline |
| `GRaPE/tabs/results_real/` | Four CSV tables: score/shift, full recovery grid, N35 summary, μ ablation | No embedded input/commit hashes or resampling uncertainty |
| `GRaPE/cache/results_real/` | Four encoder/gate folders; CV-selection and dense delta pickle caches for each N/method | Delta files ~116 MB each; keys omit input/source hashes and seed; use local trusted files only |
| `GRaPE/figures/results_real/` | Four PDFs: score-vs-delta, encoder/gate AP and weight correlation, μ ablation | Plot label ΔW disagrees with actual final-weight metric |
| `GRaPE/logs/`, `training_logs/` | Simulation logs and event files | Not a complete command/config/data manifest |
| `GRaPE/bioinformatics/` | LaTeX draft, bibliography, PDFs | Not an identifiable original thesis; internally inconsistent headline numbers |
| `legacy/paper/` | Separate manuscript source/PDF and build files | Results placeholders; broad comparisons conflict with current scope |
| `GRaPE/netrex/` | CFNetREX code, implicit compatibility shim and real-data wrapper | No identified 2018 NetREX; interface/package wiring needs review |

The notebook constructs a common network space using *both* source and bladder
network memberships, then sums every candidate-model coefficient into a dense
pairwise matrix. Exact common ordering, matrix shape, record counts and densities
are in `audit/network_summary.json`: 1294 regulators × 11209 targets, prior
density .039721 and bladder density .052905, projected from 1,081,444 breast
and 991,365 bladder candidate records. This conversion is not equivalent to
choosing the best cooperative regulatory model per target. The original network
producer is not conclusively identified by available JSON alone; pyHLicorn
compatibility of schema does not establish historic provenance.

The existing normal-expression files do not establish that GTEx normal breast
and lung or TCGA-LUAD eligibility are available. WP1 must verify donor/sample
metadata, releases, harmonization, tissue identities, consent/access terms,
clinical covariates and licenses before use. Local filenames and download code
are evidence of availability, not evidence of redistribution permission.

## Installed pyHLicorn inventory

CLI provides expression CSV (genes×samples), TF/target lists, optional -1/0/1
discretization, sigma/support/co-regulator thresholds, candidate rank cutoff,
OLS or `--cv` scoring, jobs and memory budget, CSV/full-model JSON export.
Current CLI defaults include sigma1, supports .1/.1, max-coreg3, concordance1/3,
rank cutoff100, jobs8. These are **observed defaults, not approved study settings**.
No config or sample-dependent rule has been frozen for the new study.

The installed Python sources match the clean local source commit listed in
`audit/pyhlicorn_provenance.json`. Eleven test modules cover CLI/demo, regression,
bounded pairs/mining, model filtering, streaming, profiling, adaptive storage
and memory behavior. They were inventoried rather than running demo inference.
pyHLicorn's tests are not substitutes for study network provenance or split-half
reliability experiments.

No newly generated GRNs, A/S/E manifests, GTEx release, LUAD feasibility result,
orthogonal biological validation or publication-ready confirmatory result exists
in this audit. No source artifact was discarded.
