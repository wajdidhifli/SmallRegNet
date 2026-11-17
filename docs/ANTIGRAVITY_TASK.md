# Task for Antigravity: office execution readiness

Work in the SmallRegNet repository. Read root AGENTS.md and docs/OFFICE_RUN.md.

Goal: make the existing minimal diagnostic workflow ready for the actual office
machine. Do not redesign the study or build a new execution framework.

1. Inspect the target Python/pyHLicorn environment and existing runner. Check
   whether it already works before changing anything.
2. If a legitimate different-OS native build is blocked by Mac-specific binary
   hashes, make the smallest portability fix: retain the pinned pyHLicorn source
   checks and record/verify the office build's own provenance. Do not simply
   disable verification or change the inference implementation/version.
3. Keep immutable input/output checks and reuse completed jobs. Add only tests
   needed for any change, using tiny synthetic inputs.
4. Provide one office command and a short list of changed files/test results.

Constraints:
- Do not launch inference, restart stopped jobs, or download expression data.
- Do not modify frozen configs, patient manifests, tissues, seeds, gene/TF
  selection, metrics, comparators or inference parameters.
- Breast → breast and lung → lung only; female-only BRCA.
- Use the ten-job core phase. Six core jobs are complete; the other two completed
  networks outside that phase must also remain preserved.
- Work on a separate branch or provide a patch. Do not reset or overwrite
  another agent's work. Stop after this bounded portability task.

Return a brief handoff, including anything not tested on the actual office host.
