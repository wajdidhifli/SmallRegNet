"""Extend the frozen intercept-matched VAE versus uniform-anchor ablation."""
from collections import Counter

from run_n35_intercept_discrepancy_ablation import (
    BASELINE, ROOT, comparisons, csv_once, edge_changes, flatten, frozen_draws,
    json_once, np, read_json, score, sha256, uniform_anchor,
)
from run_final_adapter_regression import adapter, strengths, tune_adapter

CONFIG = ROOT / 'configs/uniform_anchor_size_panel_v1.json'
UNIFORM = 'uniform_intercept'


def evaluate(weights, bias, prior, er, ex, labels, k, thresholds):
    metrics = {'full': score(weights, labels, k)}
    for t in thresholds:
        metrics[f'{t:.0e}'] = score(np.where(abs(weights) > t, weights, 0.), labels, k)
    return dict(structural=metrics, mse=float(np.square(ex-er @ weights.T-bias).mean()),
                edge_changes=edge_changes(prior, weights))


def verify_primary(archive, primary, grid):
    assert primary['strength'] == archive['strength'] == grid[np.argmin(archive['validation_mse'])]
    np.testing.assert_allclose(primary['mse'], archive['mse'], rtol=1e-8, atol=1e-10)
    assert primary['edge_changes']['counts'] == archive['edge_changes']['counts']
    for actual, expected in [('full', 'full'), ('1e-04', 'threshold_1e-4')]:
        for metric in ('ap', 'nAP', 'auroc', 'precision_k'):
            np.testing.assert_allclose(primary['structural'][actual][metric],
                                       archive['structural'][expected][metric], rtol=1e-7, atol=1e-10)


def compare_draw(cfg, draw, archive_n35):
    tissue, seed, provenance, training, evaluation, path = draw
    model, r, x, prior, _, _, settings = training
    n = len(r)
    old = next(row for row in read_json(path)['results'] if row['method'] == 'intercept')
    grid = settings['frozen_future_strength_grid']
    if n == 35:
        primary, uniform = (archive_n35[tissue, seed, method] for method in (BASELINE, UNIFORM))
        assert primary['provenance'] == uniform['provenance'] == provenance
    else:
        def record(method, weights, bias, strength, losses):
            return dict(tissue=tissue, n=n, seed=seed, method=method, strength=strength,
                        validation_mse=losses, provenance=provenance,
                        **evaluate(weights, bias, prior, *evaluation, cfg['thresholds']))

        # Recover missing thresholded rankings at the archived strength without tuning again.
        scale = old['strength']
        w, b = adapter(r, x, prior, scale / strengths(model, r, x, settings['epsilon']),
                       settings['adaptive_gamma'], settings['epsilon'], 'intercept')
        primary = record(BASELINE, w, b, scale, old['validation_mse'])
        verify_primary(old, primary, grid)
        uniform = record(UNIFORM, *tune_adapter('intercept', *training, anchor_denominator=uniform_anchor))
    verify_primary(old, primary, grid)
    assert uniform['strength'] == grid[np.argmin(uniform['validation_mse'])]
    return [primary, uniform]


def write_reports(out, cfg, results, grid):
    scales = ('full', *(f'{t:.0e}' for t in cfg['thresholds']))
    fields = ['tissue', 'seed', 'n', 'method', 'mse', 'strength']
    fields.extend(f'{metric}_{scale}' for scale in scales for metric in ('ap', 'nAP', 'auroc', 'precision_k'))
    fields.extend(f'{key}_{t:.0e}' for t in cfg['thresholds'] for key in ('support', 'added', 'removed'))
    rows = []
    for result in results:
        row = flatten(result, cfg['thresholds'])
        rows.append({key: row[key] for key in fields})
    choices = []
    for row in rows:
        index = grid.index(row['strength'])
        choices.append({key: row[key] for key in ('tissue', 'n', 'seed', 'method', 'strength')}
                       | dict(grid_position=index+1,
                              boundary={0: 'lower', len(grid)-1: 'upper'}.get(index, 'interior')))
    csv_once(out / 'per_draw.csv', [row | dict(grid_position=c['grid_position'], boundary=c['boundary'])
                                   for row, c in zip(rows, choices, strict=True)])
    csv_once(out / 'hyperparameters_per_draw.csv', choices)
    counts, reports, grid_summary = Counter(), [[], [], []], []
    for choice in choices:
        counts[choice['tissue'], choice['n'], choice['method'], choice['boundary']] += 1
    for n in cfg['sizes']:
        scoped = [row for row in rows if row['n'] == n]
        assert len(scoped) == 16
        aggregate, pairs, summary = comparisons(scoped)
        for row in summary:
            margin = row['margin']
            row.update(practical_wins=None, practical_losses=None, practical_ties=None)
            if margin is not None:
                values = [p['primary_minus_control'] for p in pairs if all(
                    p[key] == row[key] for key in ('tissue', 'control', 'metric')
                )]
                assert len(values) == 4
                wins = sum(d >= margin for d in values)
                losses = sum(d <= -margin for d in values)
                row.update(practical_wins=wins, practical_losses=losses, practical_ties=len(values)-wins-losses)
        for accumulator, report in zip(reports, (aggregate, pairs, summary), strict=True):
            accumulator.extend(dict(n=n, **row) for row in report)
        for tissue in cfg['expected_mean_nAP']:
            for method in (BASELINE, UNIFORM):
                grid_summary.append(dict(tissue=tissue, n=n, method=method, draws=4,
                                         **{b: counts[tissue,n,method,b] for b in ('lower','interior','upper')}))
    for filename, rows in zip(('aggregate', 'paired_per_draw', 'paired_summary', 'hyperparameter_summary'),
                              (*reports, grid_summary), strict=True):
        csv_once(out / f'{filename}.csv', rows)


def main():
    panel = read_json(CONFIG)
    base_path = ROOT / panel['base_config']
    base = read_json(base_path)
    cfg = base | panel
    archive_path = ROOT / base['output'] / 'per_draw.json'
    cached = read_json(archive_path)
    assert cached['config_sha256'] == sha256(base_path)
    archive_n35 = {(r['tissue'], r['seed'], r['method']): r for r in cached['results'] if r['n'] == 35}
    out = ROOT / cfg['output']
    results = []
    for draw in frozen_draws(cfg):
        tissue, seed, provenance, training, _, _ = draw
        n = len(training[1])
        path = out / 'draws' / tissue / f'N{n}_seed{seed}.json'
        receipt = dict(config_sha256=sha256(CONFIG), base_config_sha256=sha256(base_path),
                       n35_ablation_sha256=sha256(archive_path), provenance=provenance)
        if path.exists():
            saved = read_json(path)
            assert all(saved[key] == value for key, value in receipt.items())
            pair = saved['results']
        else:
            pair = compare_draw(cfg, draw, archive_n35)
            json_once(path, receipt | dict(results=pair))
            print(f'{tissue} N={n} seed={seed} complete', flush=True)
        results.extend(pair)
    grid = read_json(ROOT / cfg['frozen_protocol'])['adaptation']['frozen_future_strength_grid']
    write_reports(out, cfg, results, grid)


if __name__ == '__main__':
    main()
