"""Execute committed, same-tissue-only WP1 diagnostics through the pinned CLI.

Raw target-shard attempts are immutable. No adaptation/comparator method runs.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.cohorts import assert_same_tissue,assert_disjoint
from smallregnet.provenance import sha256,json_once,write_once
from smallregnet.network_inputs import project_best_candidates


def now():return datetime.now(timezone.utc).isoformat()


def verify_frozen_inputs():
    paths=['configs/wp1_v2.json','manifests/wp1_v2/freeze_index.json','docs/wp1_v2/diagnostic_plan.json']
    for name in paths:
        committed=subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)
        if hashlib.sha256(committed).hexdigest()!=sha256(ROOT/name):
            raise ValueError(f'Inference requires committed unchanged input: {name}')
    cfg=json.loads((ROOT/paths[0]).read_text())
    index=json.loads((ROOT/paths[1]).read_text())
    if cfg['status']!='WP1_diagnostic_inference_authorized' or cfg['cross_tissue_transfers_allowed']:
        raise ValueError('Unapproved or cross-tissue configuration')
    if cfg['comparative_adaptation_authorized']:
        raise ValueError('This runner implements WP1 diagnostics only')
    if sha256(ROOT/paths[0])!=index['config_sha256']:raise ValueError('Config hash differs from manifest freeze')
    for name,digest in index['files'].items():
        if sha256(ROOT/name)!=digest:raise ValueError(f'Changed manifest: {name}')
    return cfg,index


def verify_snapshot(allow_record=False,provenance_path=None):
    cfg,index=verify_frozen_inputs()
    prov_file=Path(provenance_path) if provenance_path else (ROOT/'docs/wp1/software_provenance.json')
    expected=json.loads(prov_file.read_text())['pyhlicorn']
    if cfg['pyhlicorn']['commit']!=expected['commit']:raise ValueError('Unreviewed pyHLicorn commit')
    import pyhlicorn
    installed=Path(pyhlicorn.__file__).resolve().parent
    for row in expected['files']:
        p=installed/Path(row['file']).relative_to('pyhlicorn')
        if sha256(p)!=row['installed_sha256']:raise ValueError(f'Installed pyHLicorn changed: {p}')
    c_src=installed/'cpylibs/comblicorn.c'
    c_hash='8455a064409485b6ef61d2c9a07c953258bc66001654e813253b923ab1fef58e'
    if not c_src.exists() or sha256(c_src)!=c_hash:
        raise ValueError(f'Installed pyHLicorn native C source missing or changed: {c_src}')
    from pyhlicorn.cpylibs import comblicorn
    native_binary=Path(comblicorn.__file__).resolve()
    rel_native=str(native_binary.relative_to(installed))
    bin_digest=sha256(native_binary)
    known_native=dict(expected.get('native_files',{}))
    office_prov_path=prov_file.parent/'office_software_provenance.json'
    if office_prov_path.exists():
        office_prov=json.loads(office_prov_path.read_text())
        known_native.update(office_prov.get('native_files',{}))
    if rel_native in known_native:
        if bin_digest!=known_native[rel_native]:
            raise ValueError(f'Installed native pyHLicorn binary changed: {native_binary}')
    else:
        if not allow_record:
            raise ValueError(
                f'Installed native pyHLicorn binary not in verified build provenance: {rel_native} ({bin_digest}). '
                'Run with allow_record=True, scripts/run_wp1_batch.py, or scripts/record_office_provenance.py'
            )
        import platform
        res=np.zeros(1,dtype=np.float64);ia=np.zeros(1,dtype=np.int32);ir=np.zeros(1,dtype=np.int32)
        res,ia,ir=comblicorn.combLicorn(np.array([1,0],dtype=np.int32),1,
                                        np.array([0,1],dtype=np.int32),1,
                                        np.array([1,-1],dtype=np.int32),2,res,ia,ir)
        if not (len(res)==1 and res[0]==0.0 and ia[0]==1 and ir[0]==1):
            raise ValueError('Installed native pyHLicorn binary failed functional sanity check')
        record={
            'recorded_utc':now(),
            'platform':platform.platform(),
            'python':sys.version,
            'pyhlicorn_commit':cfg['pyhlicorn']['commit'],
            'c_source_sha256':c_hash,
            'native_files':{rel_native:bin_digest}
        }
        office_prov_path.write_text(json.dumps(record,indent=2)+'\n')
        print(f'Recorded verified host native build provenance: {rel_native} ({bin_digest})',flush=True)
    return cfg,index


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cancer',choices=['BRCA','LUAD'])
    p.add_argument('--study',default='main',choices=['main','normal_control'])
    p.add_argument('--job',default='prior')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shard-size',type=int,default=25)
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--record-provenance',action='store_true',help='Record and verify host native build provenance from pinned sources')
    args=p.parse_args()
    if args.record_provenance:
        verify_snapshot(allow_record=True)
        print('Verified and recorded host native build provenance.',flush=True)
        return
    if not args.cancer:
        p.error('--cancer is required when not using --record-provenance')
    cfg,index=verify_snapshot()
    plan=json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
    jobs=[j for j in plan if j['cancer']==args.cancer and j['study']==args.study and j['job']==args.job]
    if len(jobs)!=1:raise ValueError('Unknown or ambiguous frozen diagnostic job')
    job=jobs[0]
    if job['job']!='prior' and job['study']!='main':raise ValueError('Unsupported control job')
    manifest=pd.read_csv(ROOT/job['manifest'])
    assert_same_tissue(manifest,args.cancer,normal=args.job=='prior')
    if args.cancer=='BRCA' and not manifest.sex.eq('Female').all():raise ValueError('BRCA sex-matching violated')
    base=ROOT/'manifests/wp1_v2'/args.cancer
    pools={name:pd.read_csv(base/(name+'.csv')) for name in ['A','S','E','normal_reference']}
    assert_disjoint(pools)
    if args.job.startswith('silver') and not set(manifest.patient_id).issubset(set(pools['S'].patient_id)):
        raise ValueError('Silver-standard job has patients outside S')
    inputs=ROOT/job['inputs']
    for name,digest in job['input_hashes'].items():
        if sha256(inputs/name)!=digest:raise ValueError(f'Changed inference input: {name}')
    columns=pd.read_csv(inputs/'expression.csv',nrows=0).columns.tolist()[1:]
    if columns!=manifest.sample_id.tolist():raise ValueError('Expression order differs from frozen manifest')
    targets=(inputs/'targets.txt').read_text().splitlines()
    regulators=(inputs/'tfs.txt').read_text().splitlines()
    if args.shard_size<1 or args.shard<0:raise ValueError('Positive shard size and nonnegative shard required')
    selected=targets[args.shard*args.shard_size:(args.shard+1)*args.shard_size]
    if not selected:raise ValueError('Shard outside target universe')
    dest=ROOT/'outputs/wp1_v2'/args.cancer/args.study/args.job/f'shards_{args.shard_size}'/f'shard_{args.shard:04d}'/f'attempt_{args.attempt:02d}'
    if dest.exists():raise FileExistsError(f'Raw attempt already exists: {dest}')
    dest.mkdir(parents=True)
    write_once(dest/'targets.txt','\n'.join(selected)+'\n')
    params=cfg['pyhlicorn']
    cmd=[shutil.which('pyhlicorn'),'--expr',str(inputs/'expression.csv'),'--disc',str(inputs/'discrete.csv'),
         '--tf',str(inputs/'tfs.txt'),'--targets',str(dest/'targets.txt'),
         '--min-gene-support',str(params['min_gene_support']),'--min-coreg-support',str(params['min_coreg_support']),
         '--max-coreg',str(params['max_coreg']),'--search-thresh',str(params['search_thresh']),
         '--n-grn',str(params['n_grn']),'--n-jobs',str(params['n_jobs']),'--memory-budget',params['memory_budget'],
         '--out-csv',str(dest/'models.csv'),'--out-json',str(dest/'network.json.gz'),'--compact-json']
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    start=time.monotonic()
    record={'started_utc':now(),'freeze_commit':commit,'command':cmd,'job':job,
            'config_sha256':sha256(ROOT/'configs/wp1_v2.json'),'manifest_index_sha256':sha256(ROOT/'manifests/wp1_v2/freeze_index.json'),
            'shard':args.shard,'shard_size':args.shard_size,'target_order':selected,'TF_order':regulators,
            'seed':cfg['partition_seed'],'inference_seed_note':'OLS and fixed mining are deterministic; no CLI stochastic inference seed',
            'python':sys.version,'environment_threads':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']}}
    json_once(dest/'started.json',record)
    with (dest/'cli.log').open('x') as log:
        result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        json_once(dest/'failure.json',{'finished_utc':now(),'returncode':result.returncode,'seconds':time.monotonic()-start})
        raise RuntimeError(f'pyHLicorn failed; retained evidence: {dest}')
    import gzip
    with gzip.open(dest/'network.json.gz','rt') as handle:raw=json.load(handle)
    weights=project_best_candidates(raw['GRN'],selected,regulators)
    weights.to_csv(dest/'weights.csv')
    completion={'finished_utc':now(),'seconds':time.monotonic()-start,'targets':len(selected),'TFs':len(regulators),
                'retained_models':len(raw['GRN']),'nonzero_edges':int((weights.abs().to_numpy()>1e-6).sum()),
                'missing_target_models':sorted(set(selected)-{r['Target'] for r in raw['GRN']}),
                'output_hashes':{f.name:sha256(f) for f in sorted(dest.iterdir()) if f.is_file()}}
    json_once(dest/'success.json',completion)
    print(json.dumps({'output':str(dest),**completion},indent=2))


if __name__=='__main__':main()
