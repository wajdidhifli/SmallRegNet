"""Execute one frozen N35 A-only tuning job; default is an inexpensive dry run."""
import argparse
import json
from pathlib import Path
import sys
import traceback
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once
from smallregnet.reference_registry import registered_reference
from smallregnet.reference_models import ReferenceVAE
from smallregnet.netrex import fit_candidate
from smallregnet.tuning import tune_draw
from run_n35_execution_check import require_approval
from run_wp1_inference import verify_snapshot


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tissue',choices=['BRCA','LUAD'],required=True)
    p.add_argument('--study',choices=['main','normal_control'],default='main')
    p.add_argument('--approval',type=Path)
    p.add_argument('--seed',type=int,choices=range(1001,1011),default=1001)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args()
    config_path=ROOT/'configs/n35_pilot_candidate_v4.json'
    cfg=json.loads(config_path.read_text())
    print('One N35 draw: 9 configurations x 3 shared patient folds per tuned method; NetREX uses 2 native bootstraps per fit.',flush=True)
    if not a.execute:
        print('Dry run only. No model fits, silver/E access or output changes.');return
    require_approval(a.approval,config_path,'N35_A_only_tuning');verify_snapshot()
    if a.study=='normal_control' and a.seed!=1001:
        raise ValueError('N35 control draws are identical: reuse seed1001; do not fit duplicate donors')
    plan_file=ROOT/('docs/wp1_v2/n35_target_only_plan_v1.json' if a.seed==1001 else f'docs/wp1_v2/n35_target_only_plan_seed{a.seed}_v1.json')
    if not plan_file.exists():
        raise FileNotFoundError(f'Prepare frozen inputs first: python scripts/prepare_n35_target_inputs.py --seed {a.seed}')
    plan=json.loads(plan_file.read_text())
    job=next(j for j in plan['jobs'] if (j['tissue'],j['study'])==(a.tissue,a.study))
    inputs=ROOT/job['inputs']
    for name,digest in job['input_hashes'].items():
        if sha256(inputs/name)!=digest:raise ValueError('Changed draw input')
    if sha256(ROOT/job['manifest'])!=job['manifest_sha256']:raise ValueError('Changed draw manifest')
    nodes=json.loads((ROOT/'manifests/adaptation_v1'/a.tissue/a.study/'nodes.json').read_text())
    prior=pd.read_csv(ROOT/nodes['source_prior'],index_col=0).loc[nodes['targets'],nodes['regulators']]
    expr=pd.read_csv(inputs/'expression.csv',index_col=0)
    manifest=pd.read_csv(ROOT/job['manifest']).set_index('sample_id').loc[expr.columns]
    source=registered_reference(ROOT,cfg,f'{a.tissue}/{a.study}')
    recipe=cfg['reference_training'];torch.set_num_threads(recipe['torch_threads'])
    model=ReferenceVAE(torch.tensor(prior.to_numpy(),dtype=torch.float32),prior_std=recipe['prior_std'],
        observation_std=recipe['initial_observation_std'],encoder_mode=recipe['encoder_mode'])
    model.load_state_dict(torch.load(source/'model.pt',map_location='cpu',weights_only=True));model.eval()
    if a.attempt<1:raise ValueError('Positive attempt required')
    dest=ROOT/'outputs/n35_tuning_v1'/a.tissue/a.study/f'seed{a.seed}/attempt_{a.attempt:02d}'
    dest.mkdir(parents=True,exist_ok=False)
    json_once(dest/'started.json',{'config_sha256':sha256(config_path),'approval_sha256':sha256(a.approval),
        'job':job,'scope':'A_only_selection_no_silver_or_E','reference_checkpoint_sha256':sha256(source/'model.pt')})
    try:
        def native(training,support,**kw):
            fold=kw.pop('fold');candidate=kw.pop('candidate')
            result=fit_candidate(training,support,upstream_path=ROOT/cfg['netrex']['source'],
                workdir=dest/f'fold_{fold:02d}/netrex_{candidate:02d}',iterations=cfg['netrex']['iterations'],
                seed=cfg['netrex']['seed']+fold,**kw)
            print(f'Completed NetREX fold {fold+1}/3, setting {candidate+1}/9',flush=True)
            return result
        result=tune_draw(model,expr.loc[nodes['regulators']].T.to_numpy(),expr.loc[nodes['targets']].T.to_numpy(),
            prior.to_numpy(),manifest.patient_id.to_numpy(),manifest.sex.to_numpy(),nodes['targets'],nodes['regulators'],
            config=cfg,netrex_fit=native)
        json_once(dest/'selection.json',result)
        json_once(dest/'success.json',{'selection_sha256':sha256(dest/'selection.json'),
            'note':'Selection only; final refits and independent evaluation remain separate'})
    except BaseException:
        json_once(dest/'failure.json',{'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
