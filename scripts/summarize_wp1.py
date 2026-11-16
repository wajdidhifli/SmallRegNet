"""Summarize completed frozen diagnostics; no adaptation selection or claims."""
import json
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once,write_once
from smallregnet.diagnostics import agreement
from smallregnet.metrics import normalized_ap
from smallregnet.workflow import diagnostic_jobs


def completed(job):
    base=ROOT/'outputs/wp1_v2'/job['cancer']/job['study']/job['job']/'shards_2000/shard_0000'
    for path in sorted(base.glob('attempt_*'),reverse=True):
        if (path/'success.json').exists():
            meta=json.loads((path/'success.json').read_text())
            for name,digest in meta['output_hashes'].items():
                if sha256(path/name)!=digest:raise ValueError(f'Changed raw output: {path/name}')
            features=pd.read_csv(ROOT/job['features'])
            targets=features.loc[features.role=='target','gene_id'].tolist()
            tfs=features.loc[features.role=='TF','gene_id'].tolist()
            w=pd.read_csv(path/'weights.csv',index_col=0)
            if w.index.tolist()!=targets or w.columns.tolist()!=tfs:raise ValueError('Network order differs from frozen feature universe')
            return w.to_numpy(),{'output':str(path.relative_to(ROOT)),**meta}
    return None,None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['core','full'],default='core')
    args=parser.parse_args()
    plan=diagnostic_jobs(json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text()),args.phase)
    matrices={};evidence={};missing=[]
    for job in plan:
        key='/'.join([job['cancer'],job['study'],job['job']])
        matrix,meta=completed(job)
        if matrix is None:missing.append(key)
        else:matrices[key]=matrix;evidence[key]=meta
    print(f'Complete: {len(matrices)}/{len(plan)}; missing: {missing}',flush=True)
    if missing:return
    results={}
    for cancer in ['BRCA','LUAD']:
        prior=matrices[f'{cancer}/main/prior'];silver=matrices[f'{cancer}/main/silver']
        halves=[]
        for seed in ([2001] if args.phase=='core' else range(2001,2006)):
            halves.append({'seed':seed,**agreement(matrices[f'{cancer}/main/silver_seed{seed}_half1'],
                                                 matrices[f'{cancer}/main/silver_seed{seed}_half2'])})
        values=[r['symmetric_ap_norm'] for r in halves if r['symmetric_ap_norm'] is not None]
        prior_score=normalized_ap(prior,silver)
        results[cancer]={'prior_vs_silver':prior_score,'prior_silver_agreement':agreement(prior,silver),
            'split_halves':halves,'median_split_half_ap_norm':float(np.median(values)) if values else None,
            'q25_split_half_ap_norm':float(np.quantile(values,.25)) if values else None,
            'repeatability_reference_minus_prior':float(np.median(values)-prior_score['ap_norm']) if values and prior_score['ap_norm'] is not None else None,
            'interpretation':'descriptive reliability reference, not a mathematical ceiling or independent biological replicates'}
    report={'status':'WP1_diagnostics_only_no_adaptation_results','phase':args.phase,'results':results,'evidence':evidence,
            'caveats':['Silver standards are inferred associations, not biological ground truth',
                      'Shared inference algorithm can bias agreement',
                      'Overlapping half-splits are not independent patient studies',
                      'Cooperative-to-pairwise projection is a prespecified heuristic']}
    suffix='_core' if args.phase=='core' else ''
    json_once(ROOT/f'docs/wp1_v2/diagnostic_results{suffix}.json',report)
    lines=['# Same-tissue WP1 diagnostic results','','No comparative adaptation has run. These are silver-standard reliability and prior-headroom diagnostics.','',
           '| Study | Prior AP_norm | Median split-half AP_norm | Q25 split-half AP_norm | Repeatability reference minus prior |',
           '|---|---:|---:|---:|---:|']
    def fmt(v):return 'undefined' if v is None else f'{v:.6f}'
    for cancer,r in results.items():
        lines.append(f"| {cancer} | {fmt(r['prior_vs_silver']['ap_norm'])} | {fmt(r['median_split_half_ap_norm'])} | {fmt(r['q25_split_half_ap_norm'])} | {fmt(r['repeatability_reference_minus_prior'])} |")
    lines+=['','Raw outputs and their hashes are retained in `diagnostic_results.json`. No headroom criterion, tissue or method is changed in response to these values.']
    write_once(ROOT/f'docs/wp1_v2/diagnostic_results{suffix}.md','\n'.join(lines)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
