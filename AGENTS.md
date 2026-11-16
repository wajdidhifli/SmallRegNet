# SmallRegNet new-study instructions

- The PI requires **same-tissue transfers only**: GTEx breast to TCGA-BRCA and
  GTEx lung to TCGA-LUAD, including tissue-matched normal negative controls.
  Do not include or revive the legacy breast-to-bladder study.
- Current active specification: `configs/wp1_v2.json`,
  `docs/wp1_v2/amendment.md`, and committed `manifests/wp1_v2/`.
  Candidate v1 is historical and must not be used for new inference.
- BRCA is female-only in both reference and tumor cohorts. LUAD remains a
  separate, sex-stratified lung study. Do not pool samples, networks, scalers,
  or feature selection across tissues. Validate original phenotype labels.
- WP1 diagnostic inference is authorized and has started. The runner verifies
  committed manifest/config hashes and installed pyHLicorn source/binary hashes.
  Preserve raw outputs, failures, logs and provenance. Never overwrite them.
- The active batch is `scripts/run_wp1_batch.py`; progress is recorded in
  `outputs/wp1_v2/batch/status.json`. Check existing jobs before launching any
  duplicate. No automation or separate Codex chat is needed to monitor them.
- A/S/E patient pools are disjoint; S is used only for silver-standard diagnostics
  and evaluation, E only for final prediction evaluation. Never tune or filter
  on silver edges, E expression or orthogonal validation labels.
- Comparative adaptation remains gated by the v4.1 protocol review after WP1
  diagnostics. Do not claim confirmatory success from a pilot or from inferred
  silver-standard associations. NetREX2018 remains mandatory.
- Do not alter tissues, manifests, scientific parameters, definitions or criteria
  after inspecting adaptation outcomes. Record any prospective amendment.
- Source data and outputs are deliberately ignored by Git; retain content hashes
  and public source URLs. User originals under `legacy/` and `GRaPE_script/`
  remain preserved. Old numerical results are not new-study evidence.
