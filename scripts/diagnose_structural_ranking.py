"""Rescore frozen N=35 tumor networks at the PI-approved thresholds."""
import csv
from pathlib import Path
import json

import numpy as np
import pandas as pd

from evaluate_pairs_cap_followup import ROOT, successful_attempt
from evaluate_n35_pilot import checked_weights
from smallregnet.metrics import edge_ranking_summary
from smallregnet.netrex import rank_scores
from smallregnet.node_universe import project_nodes
from smallregnet.provenance import json_once, sha256, write_once


def score(weights, labels, k):
    result = edge_ranking_summary(weights, labels, k)
    result['nAP'] = (result['ap'] - result['prevalence']) / (1 - result['prevalence'])
    flat = np.abs(weights).ravel()
    cut = np.partition(flat, flat.size-k)[-k]
    _, counts = np.unique(flat[flat > 0], return_counts=True)
    result.update(
        zeros=int((flat == 0).sum()), positive_tie_groups=int((counts > 1).sum()),
        largest_positive_tie=int(counts.max()) if counts.size else 0,
        cutoff=float(cut), ties_at_cutoff=int((flat == cut).sum()),
        above_cutoff=int((flat > cut).sum()),
    )
    return result


def main():
    panel = ROOT/'outputs/pairs_cap_panel_v1/evaluation/results.json'
    outputs = ROOT/'outputs/n35_structural_diagnostics_v1'
    reports = json.loads(panel.read_text())['results']
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    assert sha256(config) == json.loads(panel.read_text())['config_sha256']
    cfg = json.loads(config.read_text())
    nodes_index = json.loads((ROOT/cfg['node_index']).read_text())['records']
    published = pd.read_csv(ROOT/'outputs/n35_validation_v1/per_draw.csv').set_index(['tissue','seed','method'])
    rows, magnitude_rows = [], []
    for tissue in ('BRCA', 'LUAD'):
        record = nodes_index[f'{tissue}/main/prior']
        node_file = ROOT/record['manifest']
        assert sha256(node_file) == record['sha256']
        nodes = json.loads(node_file.read_text())
        silver_record = reports[f'{tissue}/main/N35/seed1001']['silver']
        silver_path = ROOT/silver_record['path']
        assert sha256(silver_path) == silver_record['sha256']
        labels = (np.abs(project_nodes(pd.read_csv(silver_path,index_col=0), nodes).to_numpy()) > 1e-6).ravel()
        for seed in range(1001,1005):
            report = reports[f'{tissue}/main/N35/seed{seed}']
            assert silver_record == report['silver']
            fit = successful_attempt(ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{seed}')
            receipt = fit/'success.json'
            assert sha256(receipt) == report['refit_success_sha256']
            output_hashes = json.loads(receipt.read_text())['output_hashes']
            assert sha256(fit/'PRIOR.csv') == output_hashes['PRIOR.csv']
            prior = np.abs(checked_weights(fit/'PRIOR.csv', nodes))
            k = int((prior>1e-6).sum())
            for method_record in report['methods']:
                method = method_record['method']
                path = fit/f'{method}.csv'
                assert sha256(path) == output_hashes[path.name]
                weights = checked_weights(path, nodes)
                magnitude = np.abs(weights)
                native = method == 'NETREX2018'
                if native:
                    path_native = fit/'netrex_native/native_ranks.csv'
                    assert sha256(path_native) == output_hashes['netrex_native/native_ranks.csv']
                    ranks = checked_weights(path_native, nodes)
                    np.testing.assert_allclose(weights, rank_scores(ranks), rtol=1e-12, atol=1e-15)
                else:
                    added = magnitude[(prior <= 1e-6) & (magnitude > 0)]
                    bins = (0, 1e-6, 1e-4, 1e-2, float('inf'))
                    counts = [int(((added > a) & (added <= b)).sum()) for a,b in zip(bins,bins[1:])]
                    magnitude_rows.append({
                        'tissue':tissue, 'seed':seed, 'method':method,
                        **dict(zip(('up_to_1e6','up_to_1e4','up_to_1e2','above_1e2'),counts)),
                        'positive_bin_unique_scores': [int(np.unique(added[(added > a)&(added <= b)]).size)
                                                        for a,b in zip(bins,bins[1:])],
                        'quantiles_0_10_50_90_100': np.quantile(added[added>1e-6],[0,.1,.5,.9,1]).tolist()
                        if (added>1e-6).any() else [],
                    })
                for threshold in (None, 1e-6, 1e-4, 1e-2):
                    scores = magnitude if native or threshold is None else np.where(magnitude > threshold, magnitude, 0.)
                    metrics = score(scores, labels, k)
                    if threshold is None:
                        saved = published.loc[(tissue,f'seed{seed}',method)]
                        np.testing.assert_allclose(
                            [metrics['ap'],metrics['auroc'],metrics['precision_k'],metrics['nAP']],
                            [saved.ap,saved.auroc,saved.precision_k,method_record['silver_ap_norm']], atol=1e-14)
                    cutoff = 1e-6 if threshold is None else threshold
                    ref_support = prior > cutoff
                    support = magnitude > (0 if native else cutoff)
                    rows.append({'tissue':tissue,'seed':seed,'method':method,'threshold':threshold,
                                 'support':int(support.sum()),'added':int((support&~ref_support).sum()),
                                 'removed':int((ref_support&~support).sum()),
                                 'positive_scores_collapsed':int(((magnitude>0)&(scores==0)).sum()),
                                 **metrics})
    json_once(outputs/'diagnostics.json', {'panel_sha256':sha256(panel), 'rows':rows, 'added_magnitudes':magnitude_rows})
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_once(outputs/'per_draw.csv', buffer.getvalue())


if __name__ == '__main__':
    main()
