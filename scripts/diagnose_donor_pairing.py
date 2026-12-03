"""Task 1 only. Replay original A-only tuning and permute donor pairing."""
import json

import numpy as np
import pandas as pd
import torch

from diagnose_structural_ranking import ROOT, checked_weights, score, successful_attempt
from run_wp1_inference import verify_frozen_inputs
from smallregnet.adaptation import anchored_l2
from smallregnet.node_universe import project_nodes
from smallregnet.provenance import json_once, sha256
from smallregnet.reference_models import ReferenceVAE, full_predictive_gene_scores
from smallregnet.reference_registry import registered_reference

PERMUTATIONS = (4101, 4102, 4103, 4104, 4105)


def permute_rows(indices, sex, rng):
    """Return TF-row indices in target-row order, deranged within sex."""
    permuted = indices.copy()
    for label in np.unique(sex[indices]):
        positions = np.flatnonzero(sex[indices] == label)
        if len(positions) < 2:
            continue
        pool = indices[positions]
        candidate = rng.permutation(pool)
        while np.any(candidate == pool):
            candidate = rng.permutation(pool)
        permuted[positions] = candidate
    return permuted


def strengths(model, r, x, epsilon):
    scores = full_predictive_gene_scores(model, torch.as_tensor(r, dtype=torch.float32),
                                         torch.as_tensor(x, dtype=torch.float32)).cpu().numpy()
    return np.log1p(scores) + epsilon


def solve(r, x, prior, scale, denominator, cfg):
    return anchored_l2(r, x, prior, np.ones(len(prior), dtype=bool),
                       strength=scale/denominator, adaptive_gamma=cfg['adaptive_gamma'],
                       allow_new_edges=cfg['allow_new_edges'], epsilon=cfg['epsilon'])


def fit_draw(model, r, x, prior, folds, hidden, cfg, sex, patients, seed):
    grid = cfg['frozen_future_strength_grid']
    losses = np.zeros(len(grid))
    mapping = []

    def source_rows(rows, stream, partition):
        if seed is None:
            return rows
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
        permuted = permute_rows(rows, sex, rng)
        assert np.array_equal(sex[rows], sex[permuted])
        assert np.array_equal(np.sort(rows), np.sort(permuted))
        mapping.append({'partition': partition, 'pairs': [
            {'target_donor':patients[a], 'TF_donor':patients[b]}
            for a,b in zip(rows, permuted)
        ], 'unchanged_rows':int((rows == permuted).sum())})
        return permuted

    for fold, (train, val) in enumerate(folds):
        tr, vr = r[source_rows(train, 2*fold, f'fold_{fold}_training')], r[source_rows(val, 2*fold+1, f'fold_{fold}_validation')]
        denominator = strengths(model, tr, x[train], cfg['epsilon'])
        for index, scale in enumerate(grid):
            fitted = solve(tr, x[train], prior, scale, denominator, cfg)
            losses[index] += np.square(vr@fitted[hidden].T-x[val][:, hidden]).sum()
    losses /= sum(len(val) for _,val in folds)*len(hidden)
    selected = int(losses.argmin())
    rr = r[source_rows(np.arange(len(r)), 2*len(folds), 'whole_A')]
    weights = solve(rr, x, prior, grid[selected], strengths(model, rr, x, cfg['epsilon']), cfg)
    return weights, {'seed':seed, 'strength':grid[selected], 'validation_mse':losses.tolist(),
                     'mapping':mapping}


def main():
    _, frozen = verify_frozen_inputs()
    panel = ROOT/'outputs/pairs_cap_panel_v1/evaluation/results.json'
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    rules = ROOT/'docs/final_decision_rules.md'
    evaluated = json.loads(panel.read_text())
    assert sha256(config) == evaluated['config_sha256']
    cfg = json.loads(config.read_text())
    settings = cfg['reference_training']
    torch.set_num_threads(settings['torch_threads'])
    nodes_index = json.loads((ROOT/cfg['node_index']).read_text())['records']
    for tissue in ('BRCA', 'LUAD'):
        base = ROOT/'manifests/wp1_v2'/tissue
        pools = {}
        for name in ('normal_reference', 'A', 'S', 'E'):
            path = base/f'{name}.csv'
            assert sha256(path) == frozen['files'][str(path.relative_to(ROOT))]
            pools[name] = set(pd.read_csv(path).patient_id)
        assert sum(map(len,pools.values())) == len(set.union(*pools.values()))
        entry = nodes_index[f'{tissue}/main/prior']
        path = ROOT/entry['manifest']
        assert sha256(path) == entry['sha256']
        nodes = json.loads(path.read_text())
        ref = registered_reference(ROOT, cfg, f'{tissue}/main')/'model.pt'
        for draw_seed in range(1001,1005):
            report = evaluated['results'][f'{tissue}/main/N35/seed{draw_seed}']
            rel = ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{draw_seed}'
            fit = successful_attempt(rel)
            receipt = fit/'success.json'
            assert sha256(receipt) == report['refit_success_sha256']
            hashes = json.loads(receipt.read_text())['output_hashes']
            for name in ('started.json','PRIOR.csv','UNGATED_ADAPTER.csv'):
                assert sha256(fit/name) == hashes[name]
            meta = json.loads((fit/'started.json').read_text())
            assert sha256(ref) == meta['reference_checkpoint_sha256']
            job = meta['target_job']
            selection = successful_attempt(ROOT/'outputs/n35_pairs_cap_tuning_v1'/tissue/'main'/f'seed{draw_seed}')/'selection.json'
            assert sha256(selection) == meta['tuning_selection_sha256']
            tuned = json.loads(selection.read_text())
            path = ROOT/job['manifest']
            assert sha256(path) == job['manifest_sha256'] == frozen['files'][job['manifest']]
            donors = pd.read_csv(path)
            patients, sex = donors.patient_id.to_numpy(), donors.sex.to_numpy()
            assert len(set(patients)) == 35 and set(patients) <= pools['A'] and donors.sex.notna().all()
            expression = ROOT/job['inputs']/'expression.csv'
            assert sha256(expression) == job['input_hashes']['expression.csv']
            data = pd.read_csv(expression,index_col=0)
            assert data.columns.tolist() == donors.sample_id.tolist()
            r,x = (data.loc[nodes[key]].T.to_numpy() for key in ('regulators','targets'))
            patient_index = pd.Index(patients)
            folds = [tuple(patient_index.get_indexer(fold[key]) for key in ('training_patients','validation_patients'))
                     for fold in tuned['folds']]
            for tr,va in folds:
                assert np.array_equal(np.sort(np.concatenate((tr,va))), np.arange(len(patients)))
            assert np.array_equal(np.sort(np.concatenate([va for _,va in folds])), np.arange(len(patients)))
            hidden = pd.Index(nodes['targets']).get_indexer(tuned['hidden_target_ids'])
            assert (hidden >= 0).all()
            prior = checked_weights(fit/'PRIOR.csv', nodes)
            original = checked_weights(fit/'UNGATED_ADAPTER.csv', nodes)
            model = ReferenceVAE(torch.tensor(prior,dtype=torch.float32), prior_std=settings['prior_std'],
                                 observation_std=settings['initial_observation_std'], encoder_mode=settings['encoder_mode'])
            model.load_state_dict(torch.load(ref,map_location='cpu',weights_only=True))
            model.eval()
            inputs = (model,r,x,prior,folds,hidden,cfg['adaptation'],sex,patients)
            replay, baseline = fit_draw(*inputs, None)
            method = 'UNGATED_ADAPTER'
            assert baseline['strength'] == tuned['adapter_strengths'][method]
            np.testing.assert_allclose(baseline['validation_mse'], tuned['validation_mse'][method], rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(replay, original, rtol=1e-8, atol=1e-10)
            shuffles = [fit_draw(*inputs, seed) for seed in PERMUTATIONS]

            # Read evaluation labels only after selecting and fitting every permutation.
            silver = ROOT/report['silver']['path']
            assert sha256(silver) == report['silver']['sha256']
            labels = (np.abs(project_nodes(pd.read_csv(silver,index_col=0),nodes).to_numpy()) > 1e-6).ravel()
            k = int((np.abs(prior)>1e-6).sum())

            def metrics(weights):
                full = score(weights,labels,k)
                cut = score(np.where(np.abs(weights)>1e-4,weights,0.),labels,k)
                return {'full': full, 'threshold_1e-4':cut}

            prior_scores, original_scores = metrics(prior), metrics(original)
            for name, values in [('PRIOR',prior_scores),(method,original_scores)]:
                saved = next(m for m in report['methods'] if m['method']==name)
                np.testing.assert_allclose(values['full']['nAP'],saved['silver_ap_norm'],atol=1e-14)
            prior_ap = prior_scores['full']['nAP']
            gain = original_scores['full']['nAP']-prior_ap
            rows = []
            for weights, record in shuffles:
                record['metrics'] = metrics(weights)
                record['gain'] = record['metrics']['full']['nAP']-prior_ap
                record['retained_gain'] = record['gain']/gain if gain>0 else None
                rows.append(record)
            output = ROOT/'outputs/n35_donor_pairing_v1'/tissue/f'seed{draw_seed}.json'
            json_once(output, {'draw_seed':draw_seed, 'rules_sha256':sha256(rules), 'panel_sha256':sha256(panel),
                              'refit_success_sha256':sha256(receipt), 'tuning_selection_sha256':sha256(selection),
                              'prior':prior_scores, 'original':original_scores, 'original_gain':gain,
                              'shuffles':rows})
            print(tissue, draw_seed, 'original gain', round(gain,6),
                  'median retained', round(float(np.median([q['retained_gain'] for q in rows])),4), flush=True)


if __name__ == '__main__':
    main()
