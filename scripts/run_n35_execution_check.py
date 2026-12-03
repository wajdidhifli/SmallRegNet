"""One fixed first-draw all-method execution check after explicit protocol sign-off.

No silver/E expression is opened and no primary metric is calculated here.
This is not the ten-draw tuned pilot or a confirmatory comparison runner.
"""
import argparse
import contextlib
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.provenance import sha256, json_once
from smallregnet.node_universe import project_nodes
from smallregnet.reference_models import ReferenceVAE
from smallregnet.pilot import internal_controls
from smallregnet.reference_registry import registered_reference
from smallregnet.netrex import fit_candidate
from smallregnet.network_inputs import project_best_candidates
from smallregnet.pairs_cap import SAMPLE_SIZES, draw_key, draw_plan
from run_wp1_inference import verify_snapshot, verify_frozen_inputs


def require_approval(path, config_path, required_scope='N35_first_draw_execution_check'):
    if path is None or not Path(path).exists():
        raise ValueError('PI protocol approval record required before any comparative method fits')
    approval = json.loads(Path(path).read_text())
    if (approval.get('status') != 'PI_approved'
            or approval.get('scope') != required_scope
            or approval.get('config_sha256') != sha256(config_path)):
        raise ValueError('Approval must explicitly match the fixed-preset execution-check configuration')
    cfg=json.loads(Path(config_path).read_text())
    if 'reference_checkpoint_index' in cfg:
        index=Path(config_path).resolve().parents[1]/cfg['reference_checkpoint_index']
        if approval.get('reference_checkpoint_index_sha256') != sha256(index):
            raise ValueError('Approval must bind the registered reference checkpoints')
    return approval


def verify_reference_recipe(config, started, node_digest, root):
    """A scoring-only amendment can reuse identical frozen training checkpoints."""
    record = config['reference_checkpoint_training_config']
    source_config = root/record['path']
    if sha256(source_config) != record['sha256']:
        raise ValueError('Changed checkpoint training configuration')
    recipe = json.loads(source_config.read_text())['reference_training']
    if (config['reference_training'] != recipe or started['settings'] != recipe
            or started['config_sha256'] != record['sha256']
            or started['node_manifest_sha256'] != node_digest):
        raise ValueError('Reference checkpoint does not match the frozen training recipe/nodes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tissue', required=True, choices=['BRCA','LUAD'])
    parser.add_argument('--study', default='main', choices=['main','normal_control'])
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--seed',type=int,choices=range(1001,1011),default=1001)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--tuned-selection',type=Path,help='Completed seed1001 tuning attempt directory; refit selected settings on all35 patients')
    parser.add_argument('--controls-only',action='store_true',help='Bounded four-internal-method execution smoke; no external fits or evaluation')
    parser.add_argument('--pairs-cap',action='store_true',help='Refit using the registered pairs-cap networks')
    parser.add_argument('--n', type=int, choices=SAMPLE_SIZES, default=35)
    parser.add_argument('--omit-target-only', action='store_true')
    args = parser.parse_args()
    if args.omit_target_only and (not args.pairs_cap or args.n not in (5, 10, 20, 50, 100)):
        parser.error('The runtime amendment only applies to N=5/10/20/50/100 pairs-cap refits')
    if args.n != 35 and not args.pairs_cap:
        parser.error('Smaller draws use the pairs-cap workflow')
    if args.pairs_cap and (args.controls_only or args.tuned_selection is None):
        parser.error('--pairs-cap requires a tuned selection and all comparators')
    config_file = ROOT/'configs'/('n35_pairs_cap_followup_v1.json' if args.pairs_cap else 'n35_pilot_candidate_v4.json')
    scope='N35_A_refit' if args.tuned_selection is not None else ('N35_internal_controls_smoke' if args.controls_only else 'N35_first_draw_execution_check')
    authorization=require_approval(args.approval, config_file,scope)
    if (args.seed not in authorization.get('allowed_seeds',[1001])
            or args.n not in authorization.get('allowed_sizes', [35])
            or ('allowed_draws' in authorization and
                [args.tissue, args.study, args.n, args.seed] not in authorization['allowed_draws'])):
        raise ValueError('Requested draw outside this execution authorization')
    selected=None
    if args.tuned_selection is not None:
        from smallregnet.refitting import verified_selection
        selected=verified_selection(args.tuned_selection,config_file,args.tissue,args.study,args.seed,n=args.n)
    cfg = json.loads(config_file.read_text())
    if args.n == 35 and args.study=='normal_control' and args.seed!=1001:
        raise ValueError('N35 controls reuse seed1001; other seeds have identical donors')
    if args.tuned_selection is None and args.seed!=1001:
        raise ValueError('Non-first draws require verified tuning selections')
    if cfg['adaptation']['gene_score'] != 'full_predictive_variance':
        raise ValueError('Runner requires the approved predictive-variance scoring contract')
    inference, frozen = verify_frozen_inputs() if args.pairs_cap else verify_snapshot()
    plan_file=draw_plan(ROOT, args.n, args.seed)
    import hashlib
    committed_plan = subprocess.check_output(['git','show','HEAD:docs/wp1_v2/n35_target_only_plan_v1.json'],cwd=ROOT)
    if args.n == 35 and args.seed==1001 and hashlib.sha256(committed_plan).hexdigest() != sha256(plan_file):
        raise ValueError('Target-only plan must be committed and unchanged')
    plan = json.loads(plan_file.read_text())
    if plan['inference_config_sha256'] != sha256(ROOT/'configs/wp1_v2.json'):
        raise ValueError('Target-only inference configuration changed')
    job = next(j for j in plan['jobs'] if (j['tissue'],j['study']) == (args.tissue,args.study))
    expected=ROOT/'manifests/wp1_v2'/args.tissue/('draws' if args.study=='main' else 'normal_draws')/f'N{args.n}_seed{args.seed}.csv'
    if (job['seed']!=args.seed or job['N']!=args.n or (ROOT/job['manifest']).resolve()!=expected.resolve()
            or sha256(expected)!=frozen['files'][str(expected.relative_to(ROOT))]):
        raise ValueError('Target job does not match the frozen requested draw')
    inputs = ROOT/job['inputs']
    for name, digest in job['input_hashes'].items():
        if sha256(inputs/name) != digest:
            raise ValueError('Changed prepared target-only input')
    if sha256(ROOT/job['manifest']) != job['manifest_sha256']:
        raise ValueError('Changed target draw')
    nodes_file = (ROOT/cfg['node_index']).parent/args.tissue/args.study/'nodes.json'
    node_index = json.loads((ROOT/cfg['node_index']).read_text())
    if sha256(nodes_file) != node_index['records'][f'{args.tissue}/{args.study}/prior']['sha256']:
        raise ValueError('Changed node manifest')
    nodes = json.loads(nodes_file.read_text())
    if sha256(ROOT/nodes['source_prior']) != nodes['source_sha256']:
        raise ValueError('Changed source prior')
    reference = registered_reference(ROOT,cfg,f'{args.tissue}/{args.study}')
    success = json.loads((reference/'success.json').read_text())
    for name, digest in success['output_hashes'].items():
        if sha256(reference/name) != digest:
            raise ValueError('Changed reference checkpoint artifact')
    started = json.loads((reference/'started.json').read_text())
    if selected is not None:
        tuning_meta=json.loads((args.tuned_selection/'started.json').read_text())
        if (tuning_meta['reference_checkpoint_sha256']!=sha256(reference/'model.pt')
                or tuning_meta['job']['input_hashes']!=job['input_hashes']
                or tuning_meta['job']['manifest_sha256']!=job['manifest_sha256']):
            raise ValueError('Tuning and refit reference/draw inputs differ')
    if started['settings'] != cfg['reference_training'] or started['node_manifest_sha256'] != sha256(nodes_file):
        raise ValueError('Wrong registered reference recipe or nodes')
    prior = project_nodes(pd.read_csv(ROOT/nodes['source_prior'], index_col=0), nodes)
    expression = pd.read_csv(inputs/'expression.csv', index_col=0)
    if expression.columns.tolist()!=pd.read_csv(expected).sample_id.tolist():
        raise ValueError('Target expression sample order differs from requested draw')
    r = expression.loc[nodes['regulators']].T.to_numpy()
    x = expression.loc[nodes['targets']].T.to_numpy()
    model_settings = cfg['reference_training']
    model = ReferenceVAE(torch.tensor(prior.to_numpy(), dtype=torch.float32),
                         prior_std=model_settings['prior_std'],
                         observation_std=model_settings['initial_observation_std'],
                         encoder_mode=model_settings['encoder_mode'])
    model.load_state_dict(torch.load(reference/'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    torch.set_num_threads(model_settings['torch_threads'])
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    cached = None
    if args.pairs_cap and not args.omit_target_only:
        from smallregnet.pairs_cap import cached_network
        cached = cached_network(ROOT, cfg, args.tissue, args.study, draw_key(args.n, args.seed), job)
    series='n35_refits_v1' if selected is not None else ('n35_controls_smoke_v1' if args.controls_only else 'n35_execution_v1')
    if args.pairs_cap:series='n35_pairs_cap_refits_v1'
    dest=ROOT/'outputs'/series/args.tissue/args.study
    if selected is not None:dest=dest/draw_key(args.n, args.seed)
    dest=dest/f'attempt_{args.attempt:02d}'
    dest.mkdir(parents=True, exist_ok=False)
    json_once(dest/'started.json', {'scope':'controls_smoke_only' if args.controls_only else 'first_draw_execution_only_no_silver_or_E_evaluation',
        'config_sha256': sha256(config_file), 'approval_sha256': sha256(args.approval),
        'reference_checkpoint_sha256': sha256(reference/'model.pt'), 'target_job': job,
        'commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'target_only_omitted_for_runtime': args.omit_target_only,
        'cached_target_only': cached[1] if cached is not None else None,
        'seed':args.seed, 'N':args.n, 'tuning_selection_sha256':sha256(args.tuned_selection/'selection.json') if selected is not None else None})
    start = time.monotonic()
    try:
        with (dest/'execution.log').open('x', buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            settings = cfg['adaptation']
            if selected is None:
                results=internal_controls(model,r,x,prior.to_numpy(),z_threshold=settings['z_threshold'],
                    strength_scale=settings['fixed_preset_strength_scale'],adaptive_gamma=settings['adaptive_gamma'],
                    allow_new_edges=settings['allow_new_edges'],epsilon=settings['epsilon'])
            else:
                from smallregnet.refitting import selected_controls
                results=selected_controls(model,r,x,prior.to_numpy(),cfg,selected)
            for name, result in results.items():
                pd.DataFrame(result['weights'], index=prior.index, columns=prior.columns).to_csv(dest/f'{name}.csv')
                if name != 'PRIOR':
                    pd.DataFrame({'gene_id':prior.index,'score':result['scores'],
                        'selected':result['selected'],'strength':result['strengths']}).to_csv(dest/f'{name}_selection.csv',index=False)
            if args.controls_only:
                json_once(dest/'success.json',{'seconds':time.monotonic()-start,'metrics_computed':False,
                    'methods_completed':list(results),'external_methods_not_run':['NETREX2018','HLICORN_TARGET_ONLY'],
                    'output_hashes':{str(p.relative_to(dest)):sha256(p) for p in dest.rglob('*') if p.is_file()}})
                return
            print('Internal refits complete; starting selected NetREX fit.',file=sys.__stdout__,flush=True)
            external = cfg['netrex']
            native = fit_candidate(pd.DataFrame(x.T,index=prior.index,columns=expression.columns),
                prior.abs().gt(nodes['support_tolerance']).astype(float),
                upstream_path=ROOT/external['source'], workdir=dest/'netrex_native',
                retention=selected['netrex_setting'][0] if selected is not None else external['fixed_preset_retention'],
                total_edge_ratio=selected['netrex_setting'][1] if selected is not None else external['fixed_preset_total_edge_ratio'],
                iterations=external['iterations'], seed=external['seed'])
            pd.DataFrame(native['scores'], index=prior.index,columns=prior.columns).to_csv(dest/'NETREX2018.csv')
            if cached is not None:
                full = pd.read_csv(cached[0], index_col=0)
                print('NetREX refit complete. Reusing the verified target-only network.',file=sys.__stdout__,flush=True)
            elif not args.omit_target_only:
                print('NetREX refit complete; starting full target-only pyHLicorn. See target_only_native/cli.log.',file=sys.__stdout__,flush=True)
                params = inference['pyhlicorn']
                raw = dest/'target_only_native'; raw.mkdir()
                executable = shutil.which('pyhlicorn')
                if executable is None:
                    raise FileNotFoundError('Pinned pyhlicorn CLI not installed')
                command = [executable,'--expr',str(inputs/'expression.csv'),'--disc',str(inputs/'discrete.csv'),
                    '--tf',str(inputs/'tfs.txt'),'--targets',str(inputs/'targets.txt'),
                    '--min-gene-support',str(params['min_gene_support']),'--min-coreg-support',str(params['min_coreg_support']),
                    '--max-coreg',str(params['max_coreg']),'--search-thresh',str(params['search_thresh']),
                    '--n-grn',str(params['n_grn']),'--n-jobs',str(params['n_jobs']),'--memory-budget',params['memory_budget'],
                    '--out-csv',str(raw/'models.csv'),'--out-json',str(raw/'network.json.gz'),'--compact-json']
                json_once(raw/'command.json', command)
                with (raw/'cli.log').open('x') as cli_log:
                    subprocess.run(command,cwd=ROOT,stdout=cli_log,stderr=subprocess.STDOUT,check=True)
                with gzip.open(raw/'network.json.gz','rt') as handle:
                    models = json.load(handle)['GRN']
                full = project_best_candidates(models,(inputs/'targets.txt').read_text().splitlines(),
                                                (inputs/'tfs.txt').read_text().splitlines())
                full.to_csv(raw/'full_universe_weights.csv')
            if not args.omit_target_only:
                project_nodes(full,nodes).to_csv(dest/'HLICORN_TARGET_ONLY.csv')
        json_once(dest/'success.json', {'seconds':time.monotonic()-start,'metrics_computed':False,
             'output_hashes':{str(p.relative_to(dest)):sha256(p) for p in dest.rglob('*') if p.is_file()}})
        print('All-method first-draw execution complete; no evaluation:',dest)
    except BaseException:
        json_once(dest/'failure.json',{'seconds':time.monotonic()-start,'traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
