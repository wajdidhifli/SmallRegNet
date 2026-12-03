"""Reproduce the frozen intercept benchmark, then isolate its anchoring mechanism."""
import argparse
from collections import defaultdict
from itertools import product
from statistics import mean, median, stdev

from run_intercept_validation import (
    ROOT, MARGINS, ReferenceVAE, archive_fit_inputs, assert_disjoint, assert_same_tissue,
    checked_weights, csv_once, edge_changes, hidden_gene_indices, json_once, np, pd,
    patient_folds, project_nodes, read_json, read_reports, registered_reference, sha256,
    source_standardized_input, successful_attempt, torch, tune_adapter, verify_frozen_inputs,
)
from diagnose_structural_ranking import score
from smallregnet.pairs_cap import draw_key
from validate_n35_adaptation import anchor_denominator, raw_residual_scores

CONFIG = ROOT / 'configs/n35_intercept_discrepancy_ablation_v1.json'
BASELINE = 'variance_intercept'
CONTROLS = ('raw_intercept', 'uniform_intercept')


def raw_anchor(model, r, x, epsilon):
    decoder = model.decoder_weight.detach() * model.support.T
    return anchor_denominator('raw', raw_residual_scores(r, x, decoder), epsilon)


def uniform_anchor(model, r, x, epsilon):
    return anchor_denominator('uniform', np.empty(x.shape[1]), epsilon)


def frozen_draws(cfg):
    protocol_path = ROOT / cfg['frozen_protocol']
    protocol = read_json(protocol_path)
    settings, adapt = protocol['reference_training'], protocol['adaptation']
    torch.set_num_threads(settings['torch_threads'])
    _, frozen = verify_frozen_inputs()
    reports = read_reports(ROOT / 'outputs/pairs_cap_panel_v1')
    nodes_index = read_json(ROOT / protocol['node_index'])['records']
    preflight = read_json(ROOT / 'docs/wp1_v2/n35_preflight_v4.json')
    rules = ROOT / 'docs/final_decision_rules.md'

    def frozen_csv(path):
        assert sha256(path) == frozen['files'][str(path.relative_to(ROOT))]
        return pd.read_csv(path)

    sizes = cfg.get('sizes', (cfg['n'],))
    for tissue in cfg['expected_mean_nAP']:
        prefix = f'{tissue}/main'
        base = ROOT / 'manifests/wp1_v2' / tissue
        entry = nodes_index[f'{prefix}/prior']
        node_path = ROOT / entry['manifest']
        assert sha256(node_path) == entry['sha256']
        nodes = read_json(node_path)
        prior_path = ROOT / nodes['source_prior']
        assert sha256(prior_path) == nodes['source_sha256']
        prior = project_nodes(pd.read_csv(prior_path, index_col=0), nodes).to_numpy()
        k = int((abs(prior) > 1e-6).sum())
        checkpoint = registered_reference(ROOT, protocol, prefix) / 'model.pt'
        model = ReferenceVAE(torch.tensor(prior, dtype=torch.float32), prior_std=settings['prior_std'],
                             observation_std=settings['initial_observation_std'],
                             encoder_mode=settings['encoder_mode'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval()
        pools = {name: frozen_csv(base / f'{name}.csv') for name in ('A', 'S', 'E', 'normal_reference')}
        for name, frame in pools.items():
            assert_same_tissue(frame, tissue, normal=name == 'normal_reference')
            assert tissue != 'BRCA' or frame.sex.eq('Female').all()
        assert_disjoint(pools)
        features = frozen_csv(base / 'features_main.csv')
        hidden = hidden_gene_indices(nodes['targets'], fraction=.2, seed=cfg['validation_seed'])
        cache_path = ROOT / f'data/processed/{tissue}_expression.npz'
        assert sha256(cache_path) == preflight['studies'][prefix]['expression_cache_sha256']
        with np.load(cache_path) as cache:
            expression = tuple(cache[key] for key in ('log2_tpm1', 'genes', 'samples'))

        def matrices(patients):
            frame = source_standardized_input(*expression, features, patients)
            return tuple(frame.loc[nodes[key]].T.to_numpy() for key in ('regulators', 'targets'))

        er, ex = matrices(pools['E'])
        for n, seed in product(sizes, cfg['seeds']):
            manifest = base / 'draws' / f'N{n}_seed{seed}.csv'
            draw = frozen_csv(manifest)
            assert_same_tissue(draw, tissue, normal=False)
            assert len(draw) == draw.patient_id.nunique() == n
            assert set(draw.sample_id) <= set(pools['A'].sample_id)
            assert tissue != 'BRCA' or draw.sex.eq('Female').all()
            published = reports[f'{prefix}/N{n}/seed{seed}']
            assert (published['N'], published['seed'], published['E_patients']) == (n, seed, len(ex))
            relative = f'{prefix}/{draw_key(n, seed)}'
            r, x = matrices(draw)
            folds = patient_folds(draw.patient_id, draw.sex, folds=3, seed=cfg['validation_seed'])
            fit = successful_attempt(ROOT / 'outputs/n35_pairs_cap_refits_v1' / relative)
            selection_provenance = {}
            if fit is not None:
                (r, x), meta = archive_fit_inputs(fit, published, draw, checkpoint, (r, x), nodes)
                np.testing.assert_array_equal(checked_weights(fit / 'PRIOR.csv', nodes), prior)
                selection = successful_attempt(ROOT / 'outputs/n35_pairs_cap_tuning_v1' / relative) / 'selection.json'
                assert sha256(selection) == meta['tuning_selection_sha256']
                selected = read_json(selection)
                assert selected['hidden_target_ids'] == [nodes['targets'][i] for i in hidden]
                for indices, archived_fold in zip(folds, selected['folds'], strict=True):
                    for idx, key in zip(indices, ('training_patients', 'validation_patients'), strict=True):
                        assert draw.patient_id.iloc[idx].tolist() == archived_fold[key]
                selection_provenance['frozen_fold_selection_sha256'] = sha256(selection)
            else:
                # The cluster repeats at low N retained evaluated results rather than local refits.
                assert n < 35
            silver_path = ROOT / published['silver']['path']
            assert sha256(silver_path) == published['silver']['sha256']
            labels = (abs(project_nodes(pd.read_csv(silver_path, index_col=0), nodes).to_numpy()) > 1e-6).ravel()
            archive = ROOT / cfg['archive'] / tissue / f'N{n}_seed{seed}.json'
            archived = read_json(archive)
            provenance = {
                'config_sha256': sha256(protocol_path), 'rules_sha256': sha256(rules),
                'draw_sha256': sha256(manifest), 'reference_sha256': sha256(checkpoint),
                'silver_sha256': sha256(silver_path), 'evaluation_sha256': sha256(base / 'E.csv'),
                'saved_refit_sha256': published['refit_success_sha256'],
            }
            assert all(archived['provenance'][key] == value for key, value in provenance.items())
            if n == 35:
                assert sha256(archive.with_suffix('.npy')) == archived['intercept_weights_sha256']
                provenance['archived_weights_sha256'] = archived['intercept_weights_sha256']
            provenance.update(archived_intercept_sha256=sha256(archive), **selection_provenance)
            yield (tissue, seed, provenance, (model, r, x, prior, folds, hidden, adapt),
                   (er, ex, labels, k), archive)


def run_fit(cfg, draw, method):
    tissue, seed, provenance, training, (er, ex, labels, k), archive = draw
    kwargs = {}
    if method in CONTROLS:
        kwargs['anchor_denominator'] = raw_anchor if method == 'raw_intercept' else uniform_anchor
    weights, bias, strength, losses = tune_adapter('intercept', *training, **kwargs)
    prior = training[3]
    mse = float(np.square(ex - er @ weights.T - bias).mean())
    thresholded = {
        f'{t:.0e}': score(np.where(abs(weights) > t, weights, 0.), labels, k)
        for t in cfg['thresholds']
    }
    metrics = {'full': score(weights, labels, k), **thresholded}
    changes = edge_changes(prior, weights)
    if method == BASELINE:
        old = next(row for row in read_json(archive)['results'] if row['method'] == 'intercept')
        assert strength == old['strength']
        for actual, expected in [(losses, old['validation_mse']), (mse, old['mse'])]:
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
        np.testing.assert_array_equal(weights, np.load(archive.with_suffix('.npy')))
        assert changes['counts'] == old['edge_changes']['counts']
        for scale, key in [('full', 'full'), ('1e-04', 'threshold_1e-4')]:
            for metric in ('ap', 'nAP', 'auroc', 'precision_k'):
                np.testing.assert_allclose(metrics[scale][metric], old['structural'][key][metric],
                                           atol=1e-10, rtol=1e-8)
    result = dict(tissue=tissue, seed=seed, n=cfg['n'], method=method, mse=mse, strength=strength,
                  validation_mse=losses, structural=metrics, edge_changes=changes, provenance=provenance)
    print(f"{tissue} {seed} {method}: nAP={metrics['full']['nAP']:.8f}, mu={strength:g}", flush=True)
    return result


def flatten(result, thresholds):
    row = {key: result[key] for key in ('tissue', 'seed', 'n', 'method', 'mse', 'strength')}
    for scale, values in result['structural'].items():
        for metric in ('ap', 'nAP', 'auroc', 'precision_k'):
            row[f'{metric}_{scale}'] = values[metric]
    for threshold in thresholds:
        for key, value in result['edge_changes']['counts'][str(threshold)].items():
            row[f'{key}_{threshold:.0e}'] = value
    return row


def comparisons(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['tissue'], row['method']].append(row)
    metrics = tuple(key for key in rows[0] if key not in ('tissue', 'seed', 'n', 'method'))
    aggregate, per_draw, summary = [], [], []
    for (tissue, method), group in grouped.items():
        for metric in metrics:
            values = [row[metric] for row in group]
            aggregate.append(dict(tissue=tissue, method=method, metric=metric, mean=mean(values),
                                  sd=stdev(values), minimum=min(values), maximum=max(values)))
        if method == BASELINE:
            continue
        for metric in (*metrics, 'relative_mse_gain'):
            margin = next((value for key, value in MARGINS.items()
                           if metric == key or metric.startswith(f'{key}_')), None)
            differences = []
            for primary, control in zip(grouped[tissue, BASELINE], group, strict=True):
                assert primary['seed'] == control['seed']
                diff = (1 - primary['mse'] / control['mse'] if metric == 'relative_mse_gain'
                        else primary[metric] - control[metric])
                differences.append(diff)
                per_draw.append(dict(tissue=tissue, control=method, seed=primary['seed'], metric=metric,
                                     primary_minus_control=diff))
            med = median(differences)
            pos, neg = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
            wins, losses = (neg, pos) if metric == 'mse' else (pos, neg)
            descriptive = metric == 'strength' or metric.startswith(('added_', 'removed_', 'support_'))
            within = sum(abs(d) <= margin for d in differences) if margin is not None else None
            decision = 'descriptive'
            if margin is not None:
                if med >= margin and wins >= 3:
                    decision = 'primary gain'
                elif med <= -margin and losses >= 3:
                    decision = 'primary loss'
                elif abs(med) <= margin and within >= 3:
                    decision = 'practically similar'
                else:
                    decision = 'mixed'
            summary.append(dict(tissue=tissue, control=method, metric=metric, median_difference=med,
                                mean_difference=mean(differences), sd_difference=stdev(differences),
                                minimum_difference=min(differences), maximum_difference=max(differences),
                                positive=pos, negative=neg, ties=len(differences)-pos-neg,
                                primary_wins=None if descriptive else wins,
                                primary_losses=None if descriptive else losses, margin=margin,
                                within_margin=within, decision=decision))
    return aggregate, per_draw, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Run only the eight required checks')
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    output = ROOT / cfg['output']
    draws = list(frozen_draws(cfg))
    baseline = [run_fit(cfg, draw, BASELINE) for draw in draws]
    observed = {
        tissue: mean(row['structural']['full']['nAP'] for row in baseline if row['tissue'] == tissue)
        for tissue in cfg['expected_mean_nAP']
    }
    assert {key: f'{value:.5f}' for key, value in observed.items()} == cfg['expected_mean_nAP']
    json_once(output / 'baseline_verification.json',
              dict(config_sha256=sha256(CONFIG), means=observed, archived_weights_exact=True, results=baseline))
    if args.verify_only:
        return
    results = baseline + [run_fit(cfg, draw, method) for method in CONTROLS for draw in draws]
    json_once(output / 'per_draw.json', dict(config_sha256=sha256(CONFIG), results=results))
    rows = [flatten(result, cfg['thresholds']) for result in results]
    csv_once(output / 'per_draw.csv', rows)
    for filename, report in zip(('aggregate', 'paired_per_draw', 'paired_summary'), comparisons(rows), strict=True):
        csv_once(output / f'{filename}.csv', report)


if __name__ == '__main__':
    main()
