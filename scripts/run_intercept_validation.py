"""Evaluate the standalone intercept candidate on the frozen tumor panel."""
import csv
import io
import json
import os
from statistics import mean, median, stdev

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
import torch

from run_final_adapter_regression import (
    ROOT, ReferenceVAE, adapter, checked_weights, edge_changes, hidden_gene_indices, patient_folds,
    project_nodes, read_reports, registered_reference, sha256, source_standardized_input, strengths,
    structural, successful_attempt, tune_adapter, verify_frozen_inputs, verify_solver,
)
from smallregnet.cohorts import assert_disjoint, assert_same_tissue
from smallregnet.pairs_cap import draw_key
from smallregnet.provenance import json_once, write_once

OUT = ROOT / 'outputs/final_intercept_validation_v1'
SIZES = (5, 10, 20, 35, 50, 100)
MARGINS = {'nAP': .002, 'auroc': .010, 'precision_k': .005, 'relative_mse_gain': .01}


def read_json(path):
    return json.loads(path.read_text())


def csv_once(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_once(path, stream.getvalue())


def compare_archived(metrics, prediction, published):
    checks = [(metrics['full']['nAP'], published['silver_ap_norm']), (prediction, published['E_mse'])]
    checks += [(metrics['full'][key], published[key]) for key in ('ap', 'auroc', 'precision_k') if key in published]
    np.testing.assert_allclose(*zip(*checks), rtol=1e-7, atol=1e-10)


def archive_fit_inputs(fit, published, draw, model_path, pairs, nodes):
    receipt = fit / 'success.json'
    assert sha256(receipt) == published['refit_success_sha256']
    hashes = read_json(receipt)['output_hashes']
    for name in ('started.json', 'PRIOR.csv', 'UNGATED_ADAPTER.csv'):
        assert sha256(fit / name) == hashes[name]
    meta = read_json(fit / 'started.json')
    assert sha256(model_path) == meta['reference_checkpoint_sha256']
    job = meta['target_job']
    path = ROOT / job['inputs'] / 'expression.csv'
    assert sha256(path) == job['input_hashes']['expression.csv']
    saved = pd.read_csv(path, index_col=0)
    assert saved.columns.tolist() == draw.sample_id.tolist()
    cached = tuple(saved.loc[nodes[key]].T.to_numpy() for key in ('regulators', 'targets'))
    for left, right in zip(pairs, cached):
        np.testing.assert_allclose(left, right, atol=1e-12)
    return cached, meta


def evaluate():
    _, frozen = verify_frozen_inputs()
    config = ROOT / 'configs/n35_pairs_cap_followup_v1.json'
    cfg = read_json(config)
    settings = cfg['reference_training']
    adapt = cfg['adaptation']
    assert adapt['allow_new_edges']
    torch.set_num_threads(settings['torch_threads'])
    json_once(OUT / 'solver_check.json', verify_solver())
    preflight = read_json(ROOT / 'docs/wp1_v2/n35_preflight_v4.json')
    entries = read_json(ROOT / cfg['node_index'])['records']
    reports = read_reports(ROOT / 'outputs/pairs_cap_panel_v1')
    config_hash = sha256(config)
    rules_hash = sha256(ROOT / 'docs/final_decision_rules.md')

    def read_frozen(path):
        assert sha256(path) == frozen['files'][str(path.relative_to(ROOT))]
        return pd.read_csv(path)

    for tissue in ('BRCA', 'LUAD'):
        base = ROOT / 'manifests/wp1_v2' / tissue
        entry = entries[f'{tissue}/main/prior']
        node_path = ROOT / entry['manifest']
        assert sha256(node_path) == entry['sha256']
        nodes = read_json(node_path)
        prior_path = ROOT / nodes['source_prior']
        assert sha256(prior_path) == nodes['source_sha256']
        prior = project_nodes(pd.read_csv(prior_path, index_col=0), nodes).to_numpy()
        k = int((abs(prior) > 1e-6).sum())
        model_path = registered_reference(ROOT, cfg, f'{tissue}/main') / 'model.pt'
        model_hash = sha256(model_path)
        model = ReferenceVAE(torch.tensor(prior, dtype=torch.float32), prior_std=settings['prior_std'],
                             observation_std=settings['initial_observation_std'],
                             encoder_mode=settings['encoder_mode'])
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        model.eval()
        pools = {name: read_frozen(base / f'{name}.csv') for name in ('A', 'E', 'S', 'normal_reference')}
        for name, frame in pools.items():
            assert_same_tissue(frame, tissue, normal=name == 'normal_reference')
            assert tissue != 'BRCA' or frame.sex.eq('Female').all()
        assert_disjoint(pools)
        features = read_frozen(base / 'features_main.csv')
        hidden = hidden_gene_indices(nodes['targets'], fraction=.2, seed=20261118)
        registered_silver = reports[f'{tissue}/main/N35/seed1001']['silver']
        silver_path = ROOT / registered_silver['path']
        assert sha256(silver_path) == registered_silver['sha256']
        labels = (abs(project_nodes(pd.read_csv(silver_path, index_col=0), nodes).to_numpy()) > 1e-6).ravel()
        prior_metrics = structural(prior, labels, k)
        cache_path = ROOT / f'data/processed/{tissue}_expression.npz'
        assert sha256(cache_path) == preflight['studies'][f'{tissue}/main']['expression_cache_sha256']

        def matrices(cache, patients):
            data = source_standardized_input(cache['log2_tpm1'], cache['genes'], cache['samples'], features, patients)
            return tuple(data.loc[nodes[key]].T.to_numpy() for key in ('regulators', 'targets'))

        with np.load(cache_path) as cache:
            er, ex = matrices(cache, pools['E'])
            prior_mse = float(np.square(ex-er@prior.T).mean())
            for n in SIZES:
                for seed in range(1001, 1005):
                    manifest = base / 'draws' / f'N{n}_seed{seed}.csv'
                    draw = read_frozen(manifest)
                    assert_same_tissue(draw, tissue, normal=False)
                    assert len(draw) == draw.patient_id.nunique() == n
                    assert set(draw.sample_id) <= set(pools['A'].sample_id)
                    published = reports[f'{tissue}/main/N{n}/seed{seed}']
                    assert published['silver'] == registered_silver and published['E_patients'] == len(ex)
                    assert (published['N'], published['seed']) == (n, seed)
                    comparators_path = ROOT / f'outputs/final_task3_v2/{tissue}/N{n}_seed{seed}.json'
                    comparators = read_json(comparators_path)
                    provenance = {key: comparators[key] for key in (
                        'config_sha256', 'rules_sha256', 'draw_sha256', 'reference_sha256',
                        'silver_sha256', 'evaluation_sha256', 'saved_refit_sha256',
                    )}
                    assert list(provenance.values()) == [
                        config_hash, rules_hash, sha256(manifest), model_hash, registered_silver['sha256'],
                        sha256(base / 'E.csv'), published['refit_success_sha256'],
                    ]
                    assert (comparators['tissue'], comparators['n'], comparators['seed']) == (tissue, n, seed)
                    provenance['regression_controls_sha256'] = sha256(comparators_path)
                    destination = OUT / tissue / f'N{n}_seed{seed}.json'
                    if destination.is_file():
                        previous = read_json(destination)
                        assert previous['provenance'] == provenance
                        if n == 35:
                            assert sha256(destination.with_suffix('.npy')) == previous['intercept_weights_sha256']
                        continue
                    r,x = matrices(cache, draw)
                    fold = patient_folds(draw.patient_id, draw.sex, folds=3, seed=20261118)
                    relative = f'{tissue}/main/{draw_key(n, seed)}'
                    fit = successful_attempt(ROOT / 'outputs/n35_pairs_cap_refits_v1' / relative)
                    if fit is not None:
                        (r,x), meta = archive_fit_inputs(fit, published, draw, model_path, (r,x), nodes)
                        np.testing.assert_array_equal(checked_weights(fit / 'PRIOR.csv', nodes), prior)
                        selection = successful_attempt(ROOT / 'outputs/n35_pairs_cap_tuning_v1' / relative) / 'selection.json'
                        assert sha256(selection) == meta['tuning_selection_sha256']
                        selected = read_json(selection)
                        assert selected['hidden_target_ids'] == [nodes['targets'][i] for i in hidden]
                        for indices, previous in zip(fold, selected['folds'], strict=True):
                            for idx, key in zip(indices, ('training_patients', 'validation_patients'), strict=True):
                                assert draw.patient_id.iloc[idx].tolist() == previous[key]
                        original = checked_weights(fit / 'UNGATED_ADAPTER.csv', nodes)
                        original_strength = selected['adapter_strengths']['UNGATED_ADAPTER']
                    else:
                        # Low-N cluster repeats retained only evaluated scores locally.
                        original,_,original_strength,_ = tune_adapter('original',model,r,x,prior,fold,hidden,adapt)
                    saved_methods = {row['method']:row for row in published['methods']}
                    original_mse = float(np.square(ex-er@original.T).mean())
                    original_metrics = structural(original, labels, k)
                    compare_archived(original_metrics, original_mse, saved_methods['UNGATED_ADAPTER'])
                    compare_archived(prior_metrics, prior_mse, saved_methods['PRIOR'])

                    if n == 35:
                        task2_path = ROOT / f'outputs/final_task2_v1/{tissue}/N35_seed{seed}.json'
                        task2 = read_json(task2_path)
                        assert task2['saved_refit_sha256'] == published['refit_success_sha256']
                        assert task2['config_sha256'] == config_hash
                        saved = next(row for row in task2['results'] if row['method'] == 'intercept')
                        alpha, losses = saved['strength'], saved['validation_mse']
                        denom = strengths(model,r,x,adapt['epsilon'])
                        weights,bias = adapter(r,x,prior,alpha/denom,adapt['adaptive_gamma'],adapt['epsilon'],'intercept')
                    else:
                        weights,bias,alpha,losses = tune_adapter('intercept',model,r,x,prior,fold,hidden,adapt)
                    mse = float(np.square(ex-er@weights.T-bias).mean())
                    metrics = structural(weights, labels, k)
                    changes = edge_changes(prior, weights)
                    controls = {row['method']: row for row in comparators['results']}
                    result = {'provenance':provenance,'tissue':tissue,'n':n,'seed':seed,
                              'original_source':'saved network' if fit else 'A-only reconstruction checked against archived scores',
                              'results':[
                                  {'method':'intercept','mse':mse,'strength':alpha,'validation_mse':losses,
                                   'structural':metrics,'edge_changes':changes},
                                  {'method':'original','mse':original_mse,'strength':original_strength,
                                   'structural':original_metrics,'edge_changes':edge_changes(prior,original)},
                                  {'method':'prior','mse':prior_mse,'structural':prior_metrics},
                                  *(controls[name] for name in ('ridge','recalibration','intercept_only')),
                              ]}
                    if n == 35:
                        for scale in metrics:
                            np.testing.assert_allclose(
                                [metrics[scale][key] for key in ('ap','nAP','auroc','precision_k')],
                                [saved['structural'][scale][key] for key in ('ap','nAP','auroc','precision_k')],
                                rtol=1e-7, atol=1e-10,
                            )
                        np.testing.assert_allclose(mse, saved['mse'], rtol=1e-8, atol=1e-10)
                        weight_path = destination.with_suffix('.npy')
                        weight_path.parent.mkdir(parents=True, exist_ok=True)
                        if weight_path.exists():
                            np.testing.assert_array_equal(np.load(weight_path), weights)
                        else:
                            with weight_path.open('xb') as handle:
                                np.save(handle, weights)
                        result['intercept_weights_sha256'] = sha256(weight_path)
                        result['task2_sha256'] = sha256(task2_path)
                    json_once(destination, result)
                    print(f'{tissue} N={n} seed={seed} complete', flush=True)


def summarize():
    metrics, differences, groups = [], [], {}
    for tissue in ('BRCA','LUAD'):
        for n in SIZES:
            for seed in range(1001,1005):
                record = read_json(OUT / tissue / f'N{n}_seed{seed}.json')
                methods = {row['method']: row for row in record['results']}
                intercept = methods['intercept']
                ids = dict(tissue=tissue,n=n,seed=seed)
                mse0 = methods['intercept_only']['mse']
                for name, row in methods.items():
                    for scale, scores in (row.get('structural') or {'prediction_only':{}}).items():
                        edges = row.get('edge_changes', {}).get('counts', {})
                        metrics.append(ids | dict(
                            method=name,scale=scale,strength=row.get('strength'),mse=row['mse'],
                            mse_relative_to_intercept_only=row['mse']/mse0,
                            **{key:scores.get(key) for key in ('ap','nAP','auroc','precision_k')},
                            **{f'{key}_{tolerance}':edges.get(tolerance,{}).get(key)
                               for tolerance in ('1e-06','0.0001','0.01')
                               for key in ('support','added','removed')},
                        ))
                    if name == 'intercept':
                        continue
                    paired = [('prediction','relative_mse_gain',1-intercept['mse']/row['mse'])]
                    for scale,scores in row.get('structural',{}).items():
                        paired.extend((scale,metric,intercept['structural'][scale][metric]-scores[metric])
                                      for metric in ('ap','nAP','auroc','precision_k'))
                    for scale,metric,value in paired:
                        differences.append(ids | dict(comparator=name,scale=scale,metric=metric,difference=value))
                        groups.setdefault((tissue,n,name,scale,metric),[]).append(value)
    summary = []
    for (tissue,n,comparator,scale,metric), values in groups.items():
        assert len(values) == 4
        med = median(values)
        wins = sum(value > 0 for value in values)
        losses = sum(value < 0 for value in values)
        margin = MARGINS.get(metric)
        rule = ''
        if margin is not None:
            rule = ('gain' if med >= margin and wins >= 3 else
                    'loss' if med <= -margin and losses >= 3 else
                    'practically similar' if abs(med) <= margin and sum(abs(v) <= margin for v in values) >= 3
                    else 'mixed')
        summary.append(dict(tissue=tissue,n=n,comparator=comparator,scale=scale,metric=metric,mean=mean(values),
                            sd=stdev(values),median=med,min=min(values),max=max(values),
                            wins=wins,ties=4-wins-losses,losses=losses,margin=margin,rule=rule))
    csv_once(OUT / 'per_draw_metrics.csv',metrics)
    csv_once(OUT / 'paired_differences.csv',differences)
    csv_once(OUT / 'paired_summary.csv',summary)


if __name__ == '__main__':
    evaluate()
    summarize()
