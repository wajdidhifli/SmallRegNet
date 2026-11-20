"""Evaluate frozen completed paired draws; no fitting, tuning or selection."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once,write_once
from smallregnet.metrics import normalized_ap,prediction_nmse,delta_correlation
from smallregnet.node_universe import project_nodes
from smallregnet.network_inputs import source_standardized_input
from smallregnet.cohorts import assert_same_tissue,assert_disjoint


def checked_weights(path,nodes):
    w=pd.read_csv(path,index_col=0)
    if w.index.tolist()!=nodes['targets'] or w.columns.tolist()!=nodes['regulators']:
        raise ValueError(f'Wrong final node order: {path}')
    if not np.isfinite(w.to_numpy()).all():raise ValueError('Nonfinite final weights')
    return w.to_numpy()


def main():
    cp=ROOT/'configs/n35_pilot_evaluation_v1.json';cfg=json.loads(cp.read_text())
    frozen=json.loads((ROOT/cfg['freeze_index']).read_text());nodes_index=json.loads((ROOT/cfg['node_index']).read_text())
    def frozen_file(path):
        if sha256(ROOT/path)!=frozen['files'][path]:raise ValueError(f'Changed frozen input: {path}')
    # All fitting evidence is checked BEFORE opening independent endpoint values.
    evidence={}
    for tissue in cfg['tissues']:
        for seed in cfg['seeds']:
            folder=ROOT/'outputs/n35_refits_v1'/tissue/'main'/f'seed{seed}/attempt_01'
            success=json.loads((folder/'success.json').read_text());start=json.loads((folder/'started.json').read_text())
            if start['config_sha256']!=sha256(ROOT/cfg['training_config']):raise ValueError('Training configuration changed')
            job=start['target_job']
            if (job['tissue'],job['study'],job['seed'],job['N'])!=(tissue,'main',seed,35):raise ValueError('Wrong fitting draw')
            frozen_file(job['manifest'])
            for name,digest in success['output_hashes'].items():
                if sha256(folder/name)!=digest:raise ValueError(f'Changed raw output: {folder/name}')
            for method in cfg['methods']:
                if not (folder/(method+'.csv')).exists():raise ValueError('Missing method')
            evidence[f'{tissue}/{seed}']={'directory':str(folder.relative_to(ROOT)),'success_sha256':sha256(folder/'success.json')}
    batch=json.loads((ROOT/'outputs/wp1_v2/batch/status.json').read_text());report={}
    preflight=json.loads((ROOT/'docs/wp1_v2/n35_preflight_v4.json').read_text())
    for tissue in cfg['tissues']:
        node_file=ROOT/nodes_index['records'][f'{tissue}/main/prior']['manifest']
        if sha256(node_file)!=nodes_index['records'][f'{tissue}/main/prior']['sha256']:raise ValueError('Changed nodes')
        nodes=json.loads(node_file.read_text());base=f'manifests/wp1_v2/{tissue}'
        pools={}
        for name in ['normal_reference','A','S','E']:
            path=f'{base}/{name}.csv';frozen_file(path);pools[name]=pd.read_csv(ROOT/path)
            assert_same_tissue(pools[name],tissue,normal=name=='normal_reference')
            if tissue=='BRCA' and not pools[name].sex.eq('Female').all():raise ValueError('BRCA sex policy violated')
        assert_disjoint(pools)
        silver_folder=ROOT/batch['jobs'][f'{tissue}/main/silver']['output']
        silver_success=json.loads((silver_folder/'success.json').read_text())
        if sha256(silver_folder/'weights.csv')!=silver_success['output_hashes']['weights.csv']:raise ValueError('Changed silver network')
        silver=project_nodes(pd.read_csv(silver_folder/'weights.csv',index_col=0),nodes).to_numpy()
        feature_path=f'{base}/features_main.csv';frozen_file(feature_path)
        features=pd.read_csv(ROOT/feature_path)
        cache=ROOT/f'data/processed/{tissue}_expression.npz'
        if sha256(cache)!=preflight['studies'][f'{tissue}/main']['expression_cache_sha256']:raise ValueError('Changed expression cache')
        with np.load(cache) as data:
            expr=source_standardized_input(data['log2_tpm1'],data['genes'],data['samples'],features,pools['E'])
        r=expr.loc[nodes['regulators']].T.to_numpy();x=expr.loc[nodes['targets']].T.to_numpy()
        rows=[]
        for seed in cfg['seeds']:
            folder=ROOT/evidence[f'{tissue}/{seed}']['directory']
            prior=checked_weights(folder/'PRIOR.csv',nodes)
            for method in cfg['methods']:
                w=checked_weights(folder/(method+'.csv'),nodes)
                row={'seed':seed,'method':method,**normalized_ap(w,silver,cfg['support_tolerance'])}
                if method=='NETREX2018':row.update(E_mse=None,r_delta=None,prediction_status='native_rank_only')
                else:row.update(E_mse=prediction_nmse(r,x,w,np.ones(len(nodes['targets']))),
                                r_delta=delta_correlation(w,prior,silver)['r_delta'],prediction_status='observed_TF_only')
                rows.append(row)
        summary={}
        for method in cfg['methods']:
            group=[v for v in rows if v['method']==method]
            summary[method]={}
            for metric in ['ap_norm','E_mse']:
                values=[v[metric] for v in group if v[metric] is not None]
                summary[method][metric]=None if not values else {'mean':float(np.mean(values)),'min':float(min(values)),'max':float(max(values))}
        contrasts={}
        for comparator in ['PRIOR','NETREX2018','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER']:
            diffs=[]
            for seed in cfg['seeds']:
                a=next(v for v in rows if v['seed']==seed and v['method']=='SMALLREGNET')
                b=next(v for v in rows if v['seed']==seed and v['method']==comparator)
                diffs.append(None if a['ap_norm'] is None or b['ap_norm'] is None else a['ap_norm']-b['ap_norm'])
            contrasts[comparator]={'paired_AP_norm_differences':diffs,'mean':None if None in diffs else float(np.mean(diffs))}
        report[tissue]={'rows':rows,'summary':summary,'contrasts':contrasts,'E_patients':len(pools['E']),
                        'silver_sha256':sha256(silver_folder/'weights.csv'),'E_manifest_sha256':sha256(ROOT/f'{base}/E.csv')}
    out=ROOT/'outputs/n35_pilot_evaluation_v1';out.mkdir(parents=True,exist_ok=True)
    json_once(out/'results.json',{'evaluation_config_sha256':sha256(cp),'scope':'descriptive_4_paired_draw_pilot_normal_controls_missing',
                               'fitting_evidence':evidence,'tissues':report})
    lines=['# N35 descriptive pilot: four paired draws','','No confirmatory inference; normal controls remain missing. AP uses an inferred silver standard.','',
           '| Tissue | Method | Mean AP_norm | Mean E MSE |','|---|---|---:|---:|']
    for tissue,v in report.items():
        for method,s in v['summary'].items():
            def fmt(a):return 'unavailable' if a is None else f"{a['mean']:.6f}"
            lines.append(f"| {tissue} | {method} | {fmt(s['ap_norm'])} | {fmt(s['E_mse'])} |")
    write_once(ROOT/'docs/wp1_v2/n35_pilot_results_v1.md','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
