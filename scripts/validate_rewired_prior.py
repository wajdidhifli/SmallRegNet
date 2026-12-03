"""Compare uniform-anchor adaptation from original and degree-matched priors."""
import json

import numpy as np
import pandas as pd

from validate_n35_adaptation import (
    ROOT, checked_weights, coefficients, edge_ranking_summary, json_once, sha256,
    source_standardized_input,
)
from smallregnet.node_universe import project_nodes


def rewire(prior, tolerance, seed):
    targets, tfs = np.where(np.abs(prior) > tolerance)
    weights = prior[targets, tfs]
    edges = set(zip(targets, tfs))
    subthreshold = set(zip(*np.where((prior != 0) & (np.abs(prior) <= tolerance))))
    rng = np.random.default_rng(seed)
    wanted = 10 * len(edges)
    accepted = 0
    for i, j in rng.integers(len(edges), size=(30 * wanted, 2)):
        a, b = targets[i], targets[j]
        u, v = tfs[i], tfs[j]
        if a == b or u == v or (a, v) in edges or (b, u) in edges:
            continue
        if (a, v) in subthreshold or (b, u) in subthreshold:
            continue
        edges.remove((a, u))
        edges.remove((b, v))
        edges.update(((a, v), (b, u)))
        tfs[i], tfs[j] = v, u
        accepted += 1
        if accepted == wanted:
            break
    if accepted != wanted:
        raise RuntimeError('Could not complete the prespecified edge swaps')

    supported = np.abs(prior) > tolerance
    rewired = np.where(supported, 0., prior)
    rewired[targets, tfs] = weights
    mask = np.abs(rewired) > tolerance
    for axis in (0, 1):
        np.testing.assert_array_equal(mask.sum(axis), supported.sum(axis))
    np.testing.assert_array_equal(np.sort(rewired, axis=1), np.sort(prior, axis=1))
    return rewired, float((mask & supported).sum() / supported.sum())


def fit_uniform(r, x, prior, folds, hidden, grid):
    loss = np.zeros(len(grid))
    for tr, va in folds:
        for index, strength in enumerate(grid):
            w, _ = coefficients('uniform', r[tr], x[tr][:, hidden],
                                prior[hidden], None, strength, x.shape[1])
            loss[index] += np.square(x[va][:, hidden] - r[va] @ w.T).sum()
    strength = grid[loss.argmin()]
    weights, _ = coefficients('uniform', r, x, prior, None, strength, x.shape[1])
    return weights, strength


def run():
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    grid = json.loads(config.read_text())['adaptation']['frozen_future_strength_grid']
    panel = ROOT/'outputs/pairs_cap_panel_v1/evaluation/results.json'
    reports = json.loads(panel.read_text())['results']
    known = pd.read_csv(ROOT/'outputs/n35_validation_v1/per_draw.csv')
    known = known.set_index(['tissue', 'seed', 'method'], verify_integrity=True)
    output = ROOT/'outputs/n35_rewired_prior_v1'
    for tissue in ('BRCA', 'LUAD'):
        base = ROOT/'manifests/wp1_v2'/tissue
        node_path = ROOT/'manifests/adaptation_pairs_cap_v1'/tissue/'main/nodes.json'
        nodes = json.loads(node_path.read_text())
        targets, tfs = nodes['targets'], nodes['regulators']
        tolerance = nodes['support_tolerance']
        evaluation = pd.read_csv(base/'E.csv')
        with np.load(ROOT/f'data/processed/{tissue}_expression.npz') as cache:
            expr = source_standardized_input(
                cache['log2_tpm1'], cache['genes'], cache['samples'],
                pd.read_csv(base/'features_main.csv'), evaluation)
        er, ex = expr.loc[tfs].T.to_numpy(), expr.loc[targets].T.to_numpy()

        first_prior = None
        for seed in range(1001, 1005):
            key = f'{tissue}/main/N35/seed{seed}'
            report = reports[key]
            rel = f'{tissue}/main/seed{seed}/attempt_01'
            fit = ROOT/'outputs/n35_pairs_cap_refits_v1'/rel
            assert sha256(fit/'success.json') == report['refit_success_sha256']
            start = json.loads((fit/'started.json').read_text())
            success = json.loads((fit/'success.json').read_text())
            assert sha256(fit/'PRIOR.csv') == success['output_hashes']['PRIOR.csv']
            job = start['target_job']
            manifest = ROOT/job['manifest']
            inputs = ROOT/job['inputs']/'expression.csv'
            assert sha256(manifest) == job['manifest_sha256']
            assert sha256(inputs) == job['input_hashes']['expression.csv']
            a = pd.read_csv(manifest)
            xdf = pd.read_csv(inputs, index_col=0)
            assert list(xdf.columns) == list(a.sample_id)
            assert not set(a.patient_id) & set(evaluation.patient_id)
            assert not set(a.patient_id) & set(pd.read_csv(base/'S.csv').patient_id)
            r, x = xdf.loc[tfs].T.to_numpy(), xdf.loc[targets].T.to_numpy()

            prior = checked_weights(fit/'PRIOR.csv', nodes)
            if first_prior is None:
                first_prior = prior
                priors = [('original', prior, 1.)]
                for shuffle_seed in (3101, 3102, 3103):
                    w, overlap = rewire(prior, tolerance, shuffle_seed)
                    priors.append((f'rewired_{shuffle_seed}', w, overlap))
            np.testing.assert_array_equal(first_prior, prior)
            k = int((np.abs(prior) > tolerance).sum())
            selection = ROOT/'outputs/n35_pairs_cap_tuning_v1'/rel/'selection.json'
            assert sha256(selection) == start['tuning_selection_sha256']
            tune = json.loads(selection.read_text())
            hidden = pd.Index(targets).get_indexer(tune['hidden_target_ids'])
            assert (hidden >= 0).all()
            folds = [
                tuple(np.flatnonzero(a.patient_id.isin(fold[field]))
                      for field in ('training_patients', 'validation_patients'))
                for fold in tune['folds']
            ]

            silver_path = ROOT/report['silver']['path']
            assert sha256(silver_path) == report['silver']['sha256']
            silver = project_nodes(pd.read_csv(silver_path, index_col=0), nodes).to_numpy()
            labels = (np.abs(silver) > tolerance).ravel()
            prevalence = labels.mean()
            rows = []
            for name, anchor, overlap in priors:
                w, strength = fit_uniform(r, x, anchor, folds, hidden, grid)
                start_ap = edge_ranking_summary(anchor, labels, k)['ap']
                metrics = edge_ranking_summary(w, labels, k)
                if name == 'original':
                    original = known.loc[(tissue, f'seed{seed}', 'uniform')]
                    np.testing.assert_allclose([metrics['ap'], strength], [original.ap, original.strength])
                rows.append({'prior': name, 'prior_support_overlap': overlap,
                             'strength': strength, 'baseline_ap_norm': (start_ap-prevalence)/(1-prevalence),
                             'ap_norm': (metrics['ap']-prevalence)/(1-prevalence),
                             'gain_ap_norm': (metrics['ap']-start_ap)/(1-prevalence),
                             'precision_k': metrics['precision_k'],
                             'mse': float(np.mean((ex-er@w.T)**2))})
            json_once(output/tissue/f'seed{seed}.json',
                      {'panel_sha256': sha256(panel), 'config_sha256': sha256(config), 'results': rows})
            print(key, flush=True)


if __name__ == '__main__':
    run()
