"""Report four-way, draw-matched NetREX and SmallRegNet comparisons."""
import csv
import io
from itertools import combinations
import json
import os
from statistics import mean, median, stdev
import time

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
import pandas as pd
import torch

from run_final_adapter_regression import (
    ROOT, ReferenceVAE, adapter, checked_weights, registered_reference, score, sha256,
    strengths, structural, successful_attempt,
)
from smallregnet.netrex import rank_scores
from smallregnet.node_universe import project_nodes
from smallregnet.provenance import json_once, write_once

METRICS = ('ap','nAP','auroc','precision_k')


def csv_once(path, rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_once(path,stream.getvalue())


def refit_adapter(model, r, x, prior, scale, variant, cfg):
    start=time.monotonic()
    denom=strengths(model,r,x,cfg['epsilon'])
    weights,_=adapter(r,x,prior,scale/denom,cfg['adaptive_gamma'],cfg['epsilon'],variant)
    return weights,time.monotonic()-start


def main():
    out=ROOT/'outputs/netrex_budget_sensitivity_v1'
    panel=ROOT/'outputs/pairs_cap_panel_v1/evaluation/results.json'
    config=ROOT/'configs/n35_pairs_cap_followup_v1.json'
    reports=json.loads(panel.read_text())
    assert sha256(config)==reports['config_sha256']
    cfg=json.loads(config.read_text())
    node_index=json.loads((ROOT/cfg['node_index']).read_text())['records']
    model_settings=cfg['reference_training']
    torch.set_num_threads(model_settings['torch_threads'])
    metrics,stability,comparisons=[],[],[]
    material=[]
    non_exact_prefixes=[]
    for tissue in ('BRCA','LUAD'):
        node_record=node_index[f'{tissue}/main/prior']
        node_path=ROOT/node_record['manifest']
        assert sha256(node_path)==node_record['sha256']
        nodes=json.loads(node_path.read_text())
        reference=registered_reference(ROOT,cfg,f'{tissue}/main')/'model.pt'
        for seed in range(1001,1005):
            report=reports['results'][f'{tissue}/main/N35/seed{seed}']
            fit=successful_attempt(ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{seed}')
            receipt=fit/'success.json'
            assert sha256(receipt)==report['refit_success_sha256']
            hashes=json.loads(receipt.read_text())['output_hashes']
            for name in ('started.json','PRIOR.csv','UNGATED_ADAPTER.csv','netrex_native/native_ranks.csv','netrex_native/success.json'):
                assert sha256(fit/name)==hashes[name]
            meta=json.loads((fit/'started.json').read_text())
            assert sha256(reference)==meta['reference_checkpoint_sha256']
            input_file=ROOT/meta['target_job']['inputs']/'expression.csv'
            assert sha256(input_file)==meta['target_job']['input_hashes']['expression.csv']
            xdf=pd.read_csv(input_file,index_col=0)
            r,x=(xdf.loc[nodes[key]].T.to_numpy() for key in ('regulators','targets'))
            prior=checked_weights(fit/'PRIOR.csv',nodes)
            model=ReferenceVAE(torch.tensor(prior,dtype=torch.float32),
                               prior_std=model_settings['prior_std'],
                               observation_std=model_settings['initial_observation_std'],
                               encoder_mode=model_settings['encoder_mode'])
            model.load_state_dict(torch.load(reference,map_location='cpu',weights_only=True))
            model.eval()
            task2_path=ROOT/f'outputs/final_task2_v1/{tissue}/N35_seed{seed}.json'
            task2=json.loads(task2_path.read_text())
            assert task2['saved_refit_sha256']==sha256(receipt)
            assert task2['config_sha256']==sha256(config)
            starting={m['method']:m for m in task2['results']}
            check_path=out/f'{tissue}_N35_seed{seed}'
            runtime_path=out/'adapter_refit_checks'/tissue/f'seed{seed}.json'
            if runtime_path.is_file():
                runtime=json.loads(runtime_path.read_text())
                assert runtime['task2_sha256']==sha256(task2_path)
            else:
                runtime={'task2_sha256':sha256(task2_path)}
            # Score the reference, both saved NetREX ranks, the frozen
            # SmallRegNet network, and a replay of the selected intercept fit.
            silver_record=report['silver']
            silver_path=ROOT/silver_record['path']
            assert sha256(silver_path)==silver_record['sha256']
            labels=(abs(project_nodes(pd.read_csv(silver_path,index_col=0),nodes).to_numpy())>1e-6).ravel()
            prior_support=abs(prior)>1e-6
            k=int(prior_support.sum())
            old=project_nodes(pd.read_csv(fit/'netrex_native/native_ranks.csv',index_col=0),nodes).to_numpy()
            new=checked_weights(check_path/'native_ranks.csv',nodes)
            budget=json.loads((check_path/'results.json').read_text())
            assert budget['shared_bootstrap_rng_matches']
            if not budget['two_bootstrap_prefix_exact_rank_match']:
                non_exact_prefixes.append(dict(tissue=tissue,seed=seed,
                    changed_rank_cells=budget.get('prefix_changed_rank_cells'),
                    changed_support_cells=budget.get('prefix_changed_support_cells'),
                    nAP_difference=budget.get('prefix_nAP_difference')))
            for variant in ('original','intercept'):
                w,elapsed=refit_adapter(model,r,x,prior,starting[variant]['strength'],variant,cfg['adaptation'])
                if variant=='original':
                    frozen=checked_weights(fit/'UNGATED_ADAPTER.csv',nodes)
                    np.testing.assert_allclose(w,frozen,rtol=1e-7,atol=1e-10)
                    w=frozen
                else:
                    own=structural(w,labels,k)
                    for scale,point in own.items():
                        np.testing.assert_allclose([point[k] for k in METRICS],
                                                   [starting[variant]['structural'][scale][k] for k in METRICS],
                                                   rtol=1e-7,atol=1e-10)
                    candidate=w
                runtime.setdefault(f'{variant}_selected_fit_seconds',elapsed)
            json_once(runtime_path,runtime)
            matrices={'netrex_2':old,'netrex_4':new,'ungated':frozen,'intercept':candidate}
            full={
                'netrex_2':score(rank_scores(old),labels,k),
                'netrex_4':score(rank_scores(new),labels,k),
                'ungated':starting['original']['structural']['full'],
                'intercept':starting['intercept']['structural']['full'],
            }
            thresholded={
                **{name:full[name] for name in ('netrex_2','netrex_4')},
                'ungated':starting['original']['structural']['threshold_1e-4'],
                'intercept':starting['intercept']['structural']['threshold_1e-4'],
            }
            support={name:abs(m)>(0 if name.startswith('netrex') else 1e-6) for name,m in matrices.items()}
            for key,budget_key in [('netrex_2','baseline'),('netrex_4','increased_budget')]:
                np.testing.assert_allclose([full[key][m] for m in METRICS],[budget[budget_key][m] for m in METRICS],atol=1e-14)
            timed={
                'netrex_2':(budget['baseline_seconds'],'archived native fit, including bootstrap ranking'),
                'netrex_4':(budget['increased_budget_seconds'],'native fit including bootstrap ranking, concurrent batch except focused draw'),
                'ungated':(runtime['original_selected_fit_seconds'],'selected adapter refit and discrepancy scoring'),
                'intercept':(runtime['intercept_selected_fit_seconds'],'selected adapter refit and discrepancy scoring'),
            }
            for name,row in full.items():
                present=support[name]
                seconds,scope=timed[name]
                metrics.append(dict(tissue=tissue,seed=seed,method=name,
                                    **{m:row[m] for m in METRICS},
                                    **{f'{m}_at_1e-4':thresholded[name][m] for m in METRICS},
                                    edge_count=int(present.sum()),
                                    edges_added_vs_prior=int((present&~prior_support).sum()),
                                    edges_removed_vs_prior=int((~present&prior_support).sum()),
                                    seconds=seconds,runtime_scope=scope))
            for a,b in combinations(matrices,2):
                one,two=support[a],support[b]
                stability.append(dict(tissue=tissue,seed=seed,method=a,comparator=b,
                                      support_jaccard=float((one&two).sum()/(one|two).sum()),
                                      common_support_spearman=budget['common_support_spearman'] if (a,b)==('netrex_2','netrex_4') else None))
            comparisons.append(dict(tissue=tissue,seed=seed,method='netrex_4',comparator='netrex_2',
                                    scale='full',**{m:full['netrex_4'][m]-full['netrex_2'][m] for m in METRICS}))
            for scale, scores in (('full',full),('threshold_1e-4',thresholded)):
                comparisons.append(dict(tissue=tissue,seed=seed,method='intercept',comparator='ungated',
                                        scale=scale,**{m:scores['intercept'][m]-scores['ungated'][m] for m in METRICS}))
            for variant in ('ungated','intercept'):
                for comparator in ('netrex_2','netrex_4'):
                    for scale in ('full','threshold_1e-4'):
                        values=full[variant] if scale=='full' else thresholded[variant]
                        comparisons.append(dict(tissue=tissue,seed=seed,method=variant,comparator=comparator,
                                               scale=scale,**{m:values[m]-full[comparator][m] for m in METRICS}))
            if budget['material_change']:
                material.append(dict(tissue=tissue,seed=seed,flags=budget['material_flags']))
    csv_once(out/'per_draw_comparison.csv',metrics)
    csv_once(out/'support_stability.csv',stability)
    csv_once(out/'paired_differences.csv',comparisons)
    summary=[]
    groups={}
    for row in comparisons:
        key=tuple(row[field] for field in ('tissue','method','comparator','scale'))
        groups.setdefault(key,[]).append(row)
    for (tissue,method,comparator,scale), selected in groups.items():
        assert len(selected)==4
        for metric in METRICS:
            diffs=[r[metric] for r in selected]
            wins=sum(d>0 for d in diffs)
            middle=median(diffs)
            summary.append(dict(tissue=tissue,method=method,comparator=comparator,scale=scale,metric=metric,
                                mean=mean(diffs),sd=stdev(diffs),median=middle,min=min(diffs),max=max(diffs),
                                wins=wins,ties=sum(d==0 for d in diffs),losses=sum(d<0 for d in diffs),
                                nap_criterion_met=(middle>=.002 and wins>=3) if metric=='nAP' else None))
    csv_once(out/'paired_summary.csv',summary)
    json_once(out/'expanded_gate.json',{'material_draws':material,
                                      'non_exact_prefixes':non_exact_prefixes,
                                      'further_material_draws':[r for r in material if (r['tissue'],r['seed'])!=('LUAD',1002)]})
    for row in summary:
        if row['metric']=='nAP':
            print(row)
    print('Material budget sensitivity by draw:',material)


if __name__=='__main__':
    main()
