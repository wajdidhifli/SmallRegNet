"""One small, source-only timing trial of the PI's proposed settings.

Never modifies the frozen v2 config, current queue, or existing results.
"""
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once,write_once
from smallregnet.cohorts import assert_same_tissue
from run_wp1_inference import verify_snapshot


def trial_parameters(baseline,trial):
    changes=trial['pyhlicorn']
    if changes!={'min_coreg_support':.2,'max_coreg':3,'n_jobs':8}:
        raise ValueError('Only the three PI-proposed settings are authorized for this trial')
    if trial['target_count']!=25:raise ValueError('Trial is limited to 25 fixed targets')
    return {**baseline,**changes}


def main():
    cfg,_=verify_snapshot()
    config_path=ROOT/'configs/wp1_v3_trial.json'
    committed=subprocess.check_output(['git','show','HEAD:configs/wp1_v3_trial.json'],cwd=ROOT)
    if hashlib.sha256(committed).hexdigest()!=sha256(config_path):raise ValueError('Trial settings must be committed')
    trial=json.loads(config_path.read_text());params=trial_parameters(cfg['pyhlicorn'],trial)
    plan=json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
    rows=[]
    for cancer,study in trial['jobs']:
        job=next(j for j in plan if j['cancer']==cancer and j['study']==study and j['job']=='prior')
        manifest=pd.read_csv(ROOT/job['manifest']);assert_same_tissue(manifest,cancer,normal=True)
        inputs=ROOT/job['inputs']
        for name,digest in job['input_hashes'].items():
            if sha256(inputs/name)!=digest:raise ValueError('Frozen source input changed')
        targets=(inputs/'targets.txt').read_text().splitlines()[:25]
        dest=ROOT/'outputs/configuration_trial_v3'/cancer/study
        if dest.exists():raise FileExistsError(f'Trial already exists: {dest}')
        dest.mkdir(parents=True)
        write_once(dest/'targets.txt','\n'.join(targets)+'\n')
        cmd=[shutil.which('pyhlicorn'),'--expr',str(inputs/'expression.csv'),'--disc',str(inputs/'discrete.csv'),
            '--tf',str(inputs/'tfs.txt'),'--targets',str(dest/'targets.txt'),
            '--min-gene-support',str(params['min_gene_support']),'--min-coreg-support',str(params['min_coreg_support']),
            '--max-coreg',str(params['max_coreg']),'--search-thresh',str(params['search_thresh']),
            '--n-grn',str(params['n_grn']),'--n-jobs',str(params['n_jobs']),'--memory-budget',params['memory_budget'],
            '--out-csv',str(dest/'models.csv'),'--out-json',str(dest/'network.json.gz'),'--compact-json']
        json_once(dest/'started.json',{'started_utc':datetime.now(timezone.utc).isoformat(),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'config_sha256':sha256(config_path),'source_manifest_sha256':sha256(ROOT/job['manifest']),
            'source_input_hashes':job['input_hashes'],'target_order':targets,'parameters':params,'command':cmd,
            'interpretation':'Source-only runtime trial; machine load may differ from earlier timings'})
        start=time.monotonic()
        with (dest/'cli.log').open('x') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-start
        if result.returncode:
            json_once(dest/'failure.json',{'returncode':result.returncode,'seconds':elapsed})
            raise RuntimeError(f'Trial failed; evidence retained at {dest}')
        with gzip.open(dest/'network.json.gz','rt') as handle:raw=json.load(handle)
        row={'cancer':cancer,'study':study,'patients':len(manifest),'targets':len(targets),'seconds':elapsed,
             'retained_models':len(raw['GRN']),'metadata':raw.get('metadata',{}),
             'output_hashes':{p.name:sha256(p) for p in sorted(dest.iterdir()) if p.is_file()}}
        json_once(dest/'success.json',row)
        rows.append(row)
        print(cancer,study,f'{elapsed:.2f} seconds',f'{len(raw["GRN"])} retained models',flush=True)
    json_once(ROOT/'docs/wp1_v2/configuration_trial_v3_results.json',{'scope':trial['scope'],'results':rows,
        'caveat':'Different wall times do not establish biological accuracy or small-N reliability; no existing run was changed'})


if __name__=='__main__':main()
