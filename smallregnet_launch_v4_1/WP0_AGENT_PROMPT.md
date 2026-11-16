# WP0 agent task — Audit the current smallRegNet repository

You are a senior scientific research software engineer supporting a PI-led gene regulatory network transfer-learning paper. The original thesis and repository are your source of truth for the implemented mathematics. Read `DECISION_RECORD.md`, `AGENTS.md`, and `benchmark_protocol.md` before touching any code.

## Goal

Establish whether the existing smallRegNet code implements the published-thesis equations correctly and reproduces the main simulation and real-data tables. Identify the *minimum* safe work required for a same-tissue normal -> tumor benchmark. **Do not redesign or refactor during this phase.**

## Actions

1. Inventory repository files, Git history/state, environment/dependencies, experiment scripts, checkpoints, input data (including availability/licensing), saved metrics and seeds.
2. Map source reference GRN construction, H-LICORN simulation, masked/free encoder, latent prior, decoder, observation noise, perturbation scoring, selective gene flagging, adaptive anchored updates and recovery metrics to thesis equations and code line locations.
3. Identify and reproduce the most important simulated and real-data headline numbers under saved configurations, where input data and compute permit. **Use the original saved thesis networks and do not regenerate or overwrite them during WP0.** Distinguish exact reproduction, approximate reproduction and not reproducible; report numerical tolerances and reasons.
4. Audit train/validation/test separation, leakage through preprocessing or inferred silver standards, oracle use of true W in tuning, prior-related circularity, random seeds, and consistency of negative/positive labels.
5. Investigate the use of `Decoder(r)` for cohort perturbation scoring versus `Decoder(mu_z(x))` for patient-level residuals; report whether intentional and mathematically justified, but **do not alter code**.
6. Audit `AUPR_norm`, `r(Delta W)`, density, Pearson edge agreement and other recovery metrics, including behavior for the unchanged prior and tied/no-edge predictions.
7. Check whether NetREX and NetREX-CF already exist in the repository and record their exact interfaces. Identify which H-LICORN inference implementation produced the original thesis networks, inventory the PI-maintained `pyHLicorn` implementation (including version, parameters, and existing tests), and assess **from artifacts/code** whether the original results can be reproduced. Do **not** regenerate the original networks, run new study network inference, or install new comparators during WP0.
8. Recommend retain/refactor/rewrite per module with concrete evidence, estimated test scope, and dependencies. Do not execute expensive sweeps.

## Deliverables

Write:
- `docs/architecture_audit.md` — architecture, module boundaries, math and correctness risks.
- `docs/equation_to_code_mapping.md` — equation number, symbol, file:function, code lines, differences.
- `docs/reproducibility_report.md` — command/environment/seed/result comparison, failures, reproducibility status.
- `docs/experiment_inventory.md` — datasets, cohorts, scripts, saved figures/tables, model checkpoints; original network artifacts and available `pyHLicorn` provenance.
- `docs/refactoring_recommendations.md` — priority fixes, missing tests and a minimal path to WP1.

Conclude with a short PI-facing summary containing: verified facts, serious blockers, safe reusable components, next recommended action, and any necessary PI decisions. **STOP after WP0. Do not start WP1 or implement architectural changes until the PI explicitly authorizes them.**
