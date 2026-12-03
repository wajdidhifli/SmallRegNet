"""Execute one frozen N35 A-only tuning job; default is an inexpensive dry run."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once
from smallregnet.reference_registry import registered_reference
from smallregnet.netrex import run_validation_candidate
from smallregnet.pairs_cap import SAMPLE_SIZES, draw_key, draw_plan


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tissue',choices=['BRCA','LUAD'],required=True)
    p.add_argument('--study',choices=['main','normal_control'],default='main')
    p.add_argument('--approval',type=Path)
    p.add_argument('--seed',type=int,choices=range(1001,1011),default=1001)
    p.add_argument('--pairs-cap',action='store_true',help='Use the separate pairs-cap reference models')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--netrex-workers',type=int,default=1,choices=range(1,10),
                   metavar='1–9',help='Independent NetREX settings run concurrently within each fold')
    p.add_argument('--n', type=int, choices=SAMPLE_SIZES, default=35)
    a=p.parse_args()
    if a.n != 35 and not a.pairs_cap:
        p.error('Smaller draws use the pairs-cap workflow')
    config_path=ROOT/'configs'/('n35_pairs_cap_followup_v1.json' if a.pairs_cap else 'n35_pilot_candidate_v4.json')
    cfg=json.loads(config_path.read_text())
    print(f'One N={a.n} draw: 9 configurations x 3 shared patient folds per tuned method; NetREX uses 2 native bootstraps per fit.',flush=True)
    if not a.execute:
        print('Dry run only. No model fits, silver/E access or output changes.');return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from contextlib import nullcontext
    import torch
    from run_n35_execution_check import require_approval
    from run_wp1_inference import verify_snapshot, verify_frozen_inputs
    from smallregnet.reference_models import ReferenceVAE
    from smallregnet.tuning import tune_draw

    approval = require_approval(a.approval, config_path, 'N35_A_only_tuning')
    if a.pairs_cap and (a.seed not in approval.get('allowed_seeds', [])
                        or a.n not in approval.get('allowed_sizes', [35])
                        or ('allowed_draws' in approval and
                            [a.tissue, a.study, a.n, a.seed] not in approval['allowed_draws'])):
        raise ValueError('Draw outside this follow-up stage')
    _, frozen = verify_frozen_inputs() if a.pairs_cap else verify_snapshot()
    if a.n == 35 and a.study=='normal_control' and a.seed!=1001:
        raise ValueError('N35 control draws are identical: reuse seed1001; do not fit duplicate donors')
    plan_file=draw_plan(ROOT, a.n, a.seed)
    if not plan_file.exists():
        raise FileNotFoundError(f'Prepare frozen inputs first: python scripts/prepare_n35_target_inputs.py --seed {a.seed}')
    plan=json.loads(plan_file.read_text())
    job=next(j for j in plan['jobs'] if (j['tissue'],j['study'])==(a.tissue,a.study))
    inputs=ROOT/job['inputs']
    for name,digest in job['input_hashes'].items():
        if sha256(inputs/name)!=digest:raise ValueError('Changed draw input')
    expected = ROOT/'manifests/wp1_v2'/a.tissue/('draws' if a.study=='main' else 'normal_draws')/f'N{a.n}_seed{a.seed}.csv'
    if (job['N'] != a.n or job['seed'] != a.seed or ROOT/job['manifest'] != expected or sha256(expected) != job['manifest_sha256']
            or sha256(expected) != frozen['files'][str(expected.relative_to(ROOT))]):
        raise ValueError('Changed draw manifest')
    node_index = json.loads((ROOT/cfg['node_index']).read_text())
    record = node_index['records'][f'{a.tissue}/{a.study}/prior']
    node_path = ROOT/record['manifest']
    if sha256(node_path) != record['sha256']:
        raise ValueError('Changed node manifest')
    nodes = json.loads(node_path.read_text())
    if sha256(ROOT/nodes['source_prior']) != nodes['source_sha256']:
        raise ValueError('Changed source prior')
    prior=pd.read_csv(ROOT/nodes['source_prior'],index_col=0).loc[nodes['targets'],nodes['regulators']]
    expr=pd.read_csv(inputs/'expression.csv',index_col=0)
    manifest=pd.read_csv(expected)
    from smallregnet.cohorts import assert_same_tissue
    assert_same_tissue(manifest,a.tissue,normal=a.study=='normal_control')
    if (len(manifest)!=a.n or manifest.patient_id.duplicated().any()
            or manifest.sample_id.tolist()!=expr.columns.tolist()
            or (a.tissue=='BRCA' and not manifest.sex.eq('Female').all())):
        raise ValueError('Unexpected draw cohort or expression order')
    source=registered_reference(ROOT,cfg,f'{a.tissue}/{a.study}')
    recipe=cfg['reference_training'];torch.set_num_threads(recipe['torch_threads'])
    model=ReferenceVAE(torch.tensor(prior.to_numpy(),dtype=torch.float32),prior_std=recipe['prior_std'],
        observation_std=recipe['initial_observation_std'],encoder_mode=recipe['encoder_mode'])
    model.load_state_dict(torch.load(source/'model.pt',map_location='cpu',weights_only=True));model.eval()
    if a.attempt<1:raise ValueError('Positive attempt required')
    dest=ROOT/'outputs'/('n35_pairs_cap_tuning_v1' if a.pairs_cap else 'n35_tuning_v1')/a.tissue/a.study/draw_key(a.n, a.seed)/f'attempt_{a.attempt:02d}'
    dest.mkdir(parents=True,exist_ok=False)
    json_once(dest/'started.json',{'config_sha256':sha256(config_path),'approval_sha256':sha256(a.approval),
        'netrex_workers':a.netrex_workers,
        'numeric_thread_environment':{name:os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS')},
        'job':job,'scope':'A_only_selection_no_silver_or_E','reference_checkpoint_sha256':sha256(source/'model.pt')})
    try:
        pool = (ProcessPoolExecutor(max_workers=a.netrex_workers, mp_context=multiprocessing.get_context('spawn'))
                if a.netrex_workers > 1 else nullcontext())
        with pool as executor:
            def native_batch(training, support, requests):
                payloads = []
                for request in requests:
                    options = dict(request)
                    fold = options.pop('fold')
                    candidate = options.pop('candidate')
                    options.update(upstream_path=ROOT/cfg['netrex']['source'],
                                   workdir=dest/f'fold_{fold:02d}/netrex_{candidate:02d}',
                                   iterations=cfg['netrex']['iterations'], seed=cfg['netrex']['seed']+fold)
                    payloads.append((training, support, options))
                def log(request):
                    print(f"Completed NetREX fold {request['fold']+1}/3, setting {request['candidate']+1}/9",flush=True)

                if executor is None:
                    for request, payload in zip(requests, payloads, strict=True):
                        result = run_validation_candidate(payload)
                        log(request)
                        yield result
                    return

                futures = {executor.submit(run_validation_candidate, payload): i
                           for i, payload in enumerate(payloads)}
                ordered = [None] * len(payloads)
                try:
                    for future in as_completed(futures):
                        i = futures[future]
                        ordered[i] = future.result()
                        log(requests[i])
                finally:
                    for future in futures:
                        future.cancel()
                yield from ordered


            result=tune_draw(model,expr.loc[nodes['regulators']].T.to_numpy(),expr.loc[nodes['targets']].T.to_numpy(),
                prior.to_numpy(),manifest.patient_id.to_numpy(),manifest.sex.to_numpy(),nodes['targets'],nodes['regulators'],
                config=cfg,netrex_batch=native_batch)
        json_once(dest/'selection.json',result)
        json_once(dest/'success.json',{'selection_sha256':sha256(dest/'selection.json'),
            'note':'Selection only; final refits and independent evaluation remain separate'})
    except BaseException:
        json_once(dest/'failure.json',{'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
