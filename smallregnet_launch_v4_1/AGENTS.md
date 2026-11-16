# AGENTS.md — scientific guardrails for smallRegNet

You are working on a PI-led scientific software project. Treat `DECISION_RECORD.md` and the PI-approved `benchmark_protocol.md` as binding requirements; flag conflicts rather than silently resolving them.

## Non-negotiable rules

1. **Reproduce before refactoring.** During WP0, do not change model logic or overwrite source files, configurations, data, checkpoints, or figures. Work in a new branch or separate analysis folder.
2. **Freeze scientific choices.** Never modify tissues, sample manifests, training/validation/test partitions, metric definitions, positive/negative edge labels, hyperparameter search spaces, comparator inputs, or success criteria without written PI approval and a versioned protocol amendment.
3. **Never tune on evaluation evidence.** Do not use the silver-standard tumor network, orthogonal validation labels, or held-out prediction test samples for model selection, feature filtering, parameter fitting, or threshold selection.
4. **Respect comparator parity.** Match TF/target universe, target input samples, starting prior (where the method permits), computational budget, and non-oracle tuning procedures. Document exceptions.
5. **No result chasing.** Do not switch tissue, random seed, N, metric, or reporting subset based on favorable outcomes. Report negative results and failed runs.
6. **Do not assert ground truth.** A target GRN inferred from tumor expression is a *silver standard*. Cross-method validation using the same network inference algorithm may be biased.
7. **Do not add unrelated baselines.** NetREX is mandatory; NetREX-CF requires compatibility review. H-LICORN target-only and other controls are not 'published competitor' tests. Exclude LIONESS/SSN, PANDA, GENIE3/GRNBoost2 unless explicitly authorized in a documented amendment.
8. **Avoid unsupported biological claims.** Expression-derived edges are associations, not confirmed causal regulation; reconstruction accuracy does not prove true rewiring. Do not claim calibrated *edge* uncertainty without an edge-level calibration experiment.
9. **Keep reproducibility metadata.** Record commit hash, environment, config, random seed, source dataset release, sample IDs, run timestamps, hardware, commands, warnings, and failures. For all newly inferred networks record **pyHLicorn commit, one approved network-generation config/hash, sample manifest IDs, TF/target order, input/output hashes, and the split-half silver-standard runs**. Keep raw outputs immutable.
10. **Stop at gates.** WP0 stops after audit deliverables. Do not start WP1/WP2 or expensive sweeps until the PI explicitly approves them. New study networks may be inferred only **after** WP1 patient manifests and the pyHLicorn configuration are frozen; original thesis networks must be preserved for WP0.

## Engineering expectations

- Write deterministic, auditable code and tests; avoid ambiguous global state and implicit file paths.
- Review existing code before proposing a full rewrite. Distinguish code facts from conjecture.
- Make research results reproducible from one explicit config and logged inputs.
- When uncertain, document the assumption or blocker; do not fabricate data or successful reproduction.

## WP0 required outputs

- `docs/architecture_audit.md`
- `docs/equation_to_code_mapping.md`
- `docs/reproducibility_report.md`
- `docs/experiment_inventory.md`
- `docs/refactoring_recommendations.md`

No implementation work beyond WP0 is authorized by this document alone.
