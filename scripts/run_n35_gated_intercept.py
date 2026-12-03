"""Fit the historical VAE weight gate with an intercept for every target."""
import argparse

from run_n35_intercept_discrepancy_ablation import (
    BASELINE, CONFIG, ROOT, comparisons, csv_once, edge_changes, flatten,
    frozen_draws, json_once, np, pd, read_json, score, sha256, torch,
)
from run_final_adapter_regression import adapter
from smallregnet.adaptation import select_genes
from smallregnet.reference_models import full_predictive_gene_scores


METHOD = 'gated_intercept'
OUT = ROOT / 'outputs/n35_gated_intercept_v1'


def discrepancy(model, r, x, prior, settings, scoring):
    if scoring == 'reference-residual':
        scores = ((x - r @ prior.T)**2).mean(axis=0)
    else:
        scores = full_predictive_gene_scores(
            model, torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(x, dtype=torch.float32),
        ).cpu().numpy()
    selected = select_genes(scores, z_threshold=settings['z_threshold'])
    return np.log1p(scores) + settings['epsilon'], selected


def fit(r, x, prior, mu, selected, settings, *, target_count):
    weights = prior.copy()
    intercepts = x.mean(0) - r.mean(0) @ prior.T
    if selected.any():
        weights[selected], intercepts[selected] = adapter(
            r, x[:, selected], prior[selected], mu[selected], settings['adaptive_gamma'],
            settings['epsilon'], 'intercept', target_count=target_count,
        )
    return weights, intercepts


def tune(model, r, x, prior, folds, hidden, settings, *, scoring):
    assert settings['allow_new_edges']
    grid = settings['frozen_future_strength_grid']
    losses = np.zeros(len(grid))
    fold_counts = []
    for train, validation in folds:
        denom, selected = discrepancy(model, r[train], x[train], prior, settings, scoring)
        fold_counts.append(int(selected.sum()))
        for i, scale in enumerate(grid):
            weights, bias = fit(r[train], x[train][:, hidden], prior[hidden],
                                scale / denom[hidden], selected[hidden], settings,
                                target_count=x.shape[1])
            losses[i] += np.square(r[validation] @ weights.T + bias - x[validation][:, hidden]).sum()
    assert np.isfinite(losses).all()
    scale = grid[int(losses.argmin())]
    denom, selected = discrepancy(model, r, x, prior, settings, scoring)
    weights, bias = fit(r, x, prior, scale / denom, selected, settings, target_count=x.shape[1])
    np.testing.assert_array_equal(weights[~selected], prior[~selected])
    np.testing.assert_allclose(bias, (x - r @ weights.T).mean(0), rtol=1e-10, atol=1e-12)
    return weights, bias, scale, (losses / (len(r) * len(hidden))).tolist(), selected, fold_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scoring', choices=('vae', 'reference-residual'), default='vae')
    scoring = parser.parse_args().scoring
    if scoring == 'reference-residual':
        out = ROOT / 'outputs/n35_gated_reference_residual_intercept_v1'
        method = 'gated_reference_residual_intercept'
        gate_filename = 'SIMPLE_RESIDUAL_SELECT_selection.csv'
    else:
        out, method = OUT, METHOD
        gate_filename = 'SMALLREGNET_selection.csv'
    cfg = read_json(CONFIG)
    verification = ROOT / cfg['output'] / 'baseline_verification.json'
    baseline = read_json(verification)
    assert baseline['config_sha256'] == sha256(CONFIG) and baseline['archived_weights_exact']
    original = {(row['tissue'], row['seed']): row for row in baseline['results']}
    results = []
    for tissue, seed, provenance, training, (er, ex, labels, k), _ in frozen_draws(cfg):
        assert original[tissue, seed]['provenance'] == provenance
        weights, bias, scale, losses, selected, fold_counts = tune(*training, scoring=scoring)
        prior, settings = training[3], training[-1]
        archived = ROOT / f'outputs/n35_pairs_cap_refits_v1/{tissue}/main/seed{seed}/attempt_01'
        gate = archived / gate_filename
        assert sha256(gate) == read_json(archived / 'success.json')['output_hashes'][gate.name]
        np.testing.assert_array_equal(selected, pd.read_csv(gate)['selected'].to_numpy())
        metrics = {'full': score(weights, labels, k)}
        for cutoff in cfg['thresholds']:
            metrics[f'{cutoff:.0e}'] = score(np.where(abs(weights) > cutoff, weights, 0.), labels, k)
        result = dict(tissue=tissue, seed=seed, n=cfg['n'], method=method,
                      mse=float(np.square(ex - er @ weights.T - bias).mean()),
                      strength=scale, validation_mse=losses, structural=metrics,
                      edge_changes=edge_changes(prior, weights), provenance=provenance,
                      gate_z_threshold=settings['z_threshold'],
                      final_gated_targets=int(selected.sum()), total_targets=len(selected),
                      fold_gated_targets=fold_counts)
        results.append(result)
        print(f"{tissue} {seed}: nAP={metrics['full']['nAP']:.8f}, mu={scale:g}, "
              f"gated={selected.sum()}/{len(selected)}", flush=True)
    assert len(results) == len(original) == 8
    json_once(out / 'per_draw.json', dict(baseline_verification_sha256=sha256(verification),
                                         results=results))
    thresholds = cfg['thresholds']
    new_rows = [flatten(result, thresholds) for result in results]
    # Match primary-column ordering to the current experiment for reproducible CSVs.
    keys = list(new_rows[0])
    old_rows = [flatten(row, thresholds) for row in baseline['results']]
    old_rows = [{key: row[key] for key in keys} for row in old_rows]
    assert all(row['method'] == BASELINE for row in old_rows)
    csv_once(out / 'per_draw.csv', new_rows)
    reports = comparisons(old_rows + new_rows)
    for filename, report in zip(('aggregate', 'paired_per_draw', 'paired_summary'), reports, strict=True):
        csv_once(out / f'{filename}.csv', report)


if __name__ == '__main__':
    main()
