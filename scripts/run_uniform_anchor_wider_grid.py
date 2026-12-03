"""Add lower candidate strengths to both formulations on the frozen panel."""
from run_uniform_anchor_size_panel import (
    BASELINE, UNIFORM, ROOT, csv_once, evaluate, frozen_draws, json_once,
    np, read_json, sha256, strengths, uniform_anchor, write_reports,
)
from run_final_adapter_regression import adapter, adapter_validation_losses

CONFIG = ROOT / 'configs/uniform_anchor_wider_grid_v1.json'


def extend(draw, old, lower, original_grid, thresholds):
    _, _, _, training, evaluation, _ = draw
    model, r, x, prior, folds, hidden, settings = training
    anchor = uniform_anchor if old['method'] == UNIFORM else strengths
    grid = lower + original_grid
    old_losses = old['validation_mse']
    assert len(old_losses) == len(original_grid)
    assert old['strength'] == original_grid[int(np.argmin(old_losses))]
    added_losses = adapter_validation_losses('intercept', *training, lower, anchor_denominator=anchor)
    losses = (added_losses/(len(r)*len(hidden))).tolist() + old_losses
    assert np.isfinite(losses).all()
    strength = grid[int(np.argmin(losses))]
    result = old | dict(strength=strength, validation_mse=losses,
                        original_strength=old['strength'], refitted=strength != old['strength'])
    if result['refitted']:
        epsilon = settings['epsilon']
        w, b = adapter(r, x, prior, strength/anchor(model, r, x, epsilon),
                       settings['adaptive_gamma'], epsilon, 'intercept')
        result.update(evaluate(w, b, prior, *evaluation, thresholds))
    return result


def main():
    sensitivity = read_json(CONFIG)
    panel_path = ROOT / sensitivity['frozen_panel_config']
    panel = read_json(panel_path)
    base_path = ROOT / panel['base_config']
    cfg = read_json(base_path) | panel
    original = ROOT / panel['output']
    out = ROOT / sensitivity['output']
    grid = read_json(ROOT/cfg['frozen_protocol'])['adaptation']['frozen_future_strength_grid']
    lower = sensitivity['additional_strengths']
    assert sorted(set(lower)) == lower and 0 < min(lower) <= max(lower) < min(grid)
    results, changes = [], []
    for draw in frozen_draws(cfg):
        tissue, seed, provenance, training, _, _ = draw
        n = len(training[1])
        relative = f'draws/{tissue}/N{n}_seed{seed}.json'
        receipt = read_json(original/relative)
        assert receipt['config_sha256'] == sha256(panel_path)
        assert receipt['base_config_sha256'] == sha256(base_path)
        assert receipt['provenance'] == provenance
        old_pair = receipt['results']
        assert [(r['tissue'], r['n'], r['seed'], r['method']) for r in old_pair] == [
            (tissue, n, seed, method) for method in (BASELINE, UNIFORM)
        ]
        run_hashes = dict(config_sha256=sha256(CONFIG), frozen_fit_sha256=sha256(original/relative))
        dest = out/relative
        if dest.exists():
            saved = read_json(dest)
            assert all(saved[key] == value for key, value in run_hashes.items())
            pair = saved['results']
        else:
            pair = [extend(draw, old, lower, grid, cfg['thresholds']) for old in old_pair]
            json_once(dest, run_hashes | dict(results=pair))
            print(f"{tissue} N={n} seed={seed}: strengths {[r['strength'] for r in pair]}", flush=True)
        for old, new in zip(old_pair, pair, strict=True):
            changes.append(dict(tissue=tissue, n=n, seed=seed, method=new['method'],
                                original_strength=old['strength'], extended_strength=new['strength'],
                                refitted=new['refitted'], full_nap_change=new['structural']['full']['nAP']-
                                old['structural']['full']['nAP'], thresholded_nap_change=
                                new['structural']['1e-04']['nAP']-old['structural']['1e-04']['nAP'],
                                relative_mse_gain=1-new['mse']/old['mse']))
        results.extend(pair)
    assert len(results) == 96
    write_reports(out, cfg, results, lower + grid)
    csv_once(out/'changes_from_original_grid.csv', changes)


if __name__ == '__main__':
    main()
