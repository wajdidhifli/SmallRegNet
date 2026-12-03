"""Sequential resumable N35 A-only fitting. No silver/E evaluation or monitoring service."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.pairs_cap import EXTENDED_SIZES
from smallregnet.provenance import sha256,json_once
from smallregnet.reference_registry import registered_reference


def jobs():
    return [(t,'main',s) for s in range(1001,1011) for t in ['BRCA','LUAD']]+[(t,'normal_control',1001) for t in ['BRCA','LUAD']]


def latest_attempt(base):
    attempts=sorted(base.glob('attempt_*'),key=lambda p:int(p.name.split('_')[-1]))
    return attempts[-1] if attempts else base/'attempt_01'


def complete(folder,kind,config_hash,reference_hash,selection_hash=None,expected_job=None,*,n=35):
    if not folder.exists():return False
    if not (folder/'success.json').exists():
        raise ValueError(f'Incomplete attempt preserved: {folder}. Do not retry blindly; inspect failure/logs first.')
    start=json.loads((folder/'started.json').read_text());success=json.loads((folder/'success.json').read_text())
    if start['config_sha256']!=config_hash or start['reference_checkpoint_sha256']!=reference_hash:
        raise ValueError(f'Configuration/reference mismatch: {folder}')
    if expected_job is not None:
        job=start['job'] if kind=='tuning' else start['target_job']
        if (job['tissue'],job['study'],job['seed'])!=expected_job or job['N'] != n:
            raise ValueError('Existing attempt belongs to another tissue/study/draw')
    if kind=='tuning':
        if sha256(folder/'selection.json')!=success['selection_sha256']:raise ValueError('Changed selection')
        for native in folder.glob('fold_*/netrex_*/success.json'):
            for name,digest in json.loads(native.read_text())['output_hashes'].items():
                if sha256(native.parent/name)!=digest:raise ValueError('Changed native tuning output')
        if len(list(folder.glob('fold_*/netrex_*/success.json')))!=27:raise ValueError('Missing native fits')
    else:
        if start.get('tuning_selection_sha256')!=selection_hash:raise ValueError('Refit not bound to current selection')
        for name,digest in success['output_hashes'].items():
            if sha256(folder/name)!=digest:raise ValueError(f'Changed refit output: {name}')
        for name in ['PRIOR','SMALLREGNET','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER','NETREX2018','HLICORN_TARGET_ONLY']:
            if name == 'HLICORN_TARGET_ONLY' and n in (5, 10, 20, *EXTENDED_SIZES) and start.get('target_only_omitted_for_runtime'):
                continue
            if not (folder/(name+'.csv')).exists():raise ValueError('Incomplete method set')
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--netrex-workers',type=int,default=1,choices=range(1,10),metavar='1–9')
    parser.add_argument('--normal-controls-only',action='store_true',help='Run the two unique normal-control draws')
    a=parser.parse_args()
    cfgfile=ROOT/'configs/n35_pilot_candidate_v4.json';cfg=json.loads(cfgfile.read_text());digest=sha256(cfgfile)
    references={f'{t}/{s}':sha256(registered_reference(ROOT,cfg,f'{t}/{s}')/'model.pt') for t in ['BRCA','LUAD'] for s in ['main','normal_control']}
    for tissue,study,seed in jobs():
        if a.normal_controls_only and study != 'normal_control':
            continue
        tuning=latest_attempt(ROOT/'outputs/n35_tuning_v1'/tissue/study/f'seed{seed}')
        refit=latest_attempt(ROOT/'outputs/n35_refits_v1'/tissue/study/f'seed{seed}')
        rh=references[f'{tissue}/{study}']
        tuned=complete(tuning,'tuning',digest,rh,expected_job=(tissue,study,seed))
        selection=sha256(tuning/'selection.json') if tuned else None
        fitted=complete(refit,'refit',digest,rh,selection,expected_job=(tissue,study,seed)) if refit.exists() else False
        print(f'{tissue}/{study}/seed{seed}: tuning={"complete" if tuned else "pending"}, refit={"complete" if fitted else "pending"}',flush=True)
        if not a.execute:continue
        plan=ROOT/('docs/wp1_v2/n35_target_only_plan_v1.json' if seed==1001 else f'docs/wp1_v2/n35_target_only_plan_seed{seed}_v1.json')
        def run(argv):subprocess.run([sys.executable,*argv],cwd=ROOT,check=True)
        if not plan.exists():run(['scripts/prepare_n35_target_inputs.py','--seed',str(seed)])
        if not tuned:
            run(['scripts/tune_n35_draw.py','--tissue',tissue,'--study',study,'--seed',str(seed),'--execute',
                 '--approval','docs/wp1_v2/n35_A_tuning_authorization_v1.json','--netrex-workers',str(a.netrex_workers)])
            if not complete(tuning,'tuning',digest,rh,expected_job=(tissue,study,seed)):raise RuntimeError('Tuning did not complete')
        selection=sha256(tuning/'selection.json')
        if not fitted:
            run(['scripts/run_n35_execution_check.py','--tissue',tissue,'--study',study,'--seed',str(seed),
                 '--tuned-selection',str(tuning),'--approval','docs/wp1_v2/n35_planned_refits_authorization_v1.json'])
            if not complete(refit,'refit',digest,rh,selection,expected_job=(tissue,study,seed)):raise RuntimeError('Refit did not complete')
    print('All requested N35 fits complete.' if a.execute else 'Dry run only; no fits launched.',flush=True)


if __name__=='__main__':main()
