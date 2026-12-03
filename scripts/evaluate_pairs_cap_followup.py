"""Evaluate frozen pairs-cap fits on held-out pools."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from evaluate_n35_pilot import checked_weights
from run_remaining_n35 import complete
from run_pairs_cap_followup import successful_attempt
from run_wp1_inference import verify_frozen_inputs
from smallregnet.cohorts import assert_disjoint, assert_same_tissue
from smallregnet.metrics import edge_ranking_summary, normalized_ap, prediction_nmse
from smallregnet.network_inputs import source_standardized_input
from smallregnet.node_universe import project_nodes
from smallregnet.pairs_cap import cached_network, draw_key, draw_plan, extended_jobs, panel_jobs, tumor_repeat_jobs
from smallregnet.provenance import json_once, sha256, write_once
from smallregnet.reference_registry import registered_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Compute the held-out metrics once the requested jobs validate')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--repeat-small', dest='repeat_size', type=int, choices=(5, 10, 20),
                       help='Run or evaluate the additional tumor draws at this small sample size')
    modes.add_argument('--repeat-n100', dest='repeat_size', action='store_const', const=100,
                       help='Use the six additional paired N=100 tumor draws')
    modes.add_argument('--repeat-n50', dest='repeat_size', action='store_const', const=50, help='Evaluate the six additional N=50 tumor draws')
    modes.add_argument('--extended', action='store_true', help='Evaluate the four N=50/100 tumor draws')
    modes.add_argument('--panel', action='store_true', help='Evaluate the full sample-size panel')
    parser.add_argument('--completed-only', action='store_true',
                        help='Save a separate descriptive snapshot of the completed draws')
    parser.add_argument('--target-only', nargs='+', metavar='DRAW',
                        help='Include a registered de novo network: TISSUE N [SEED]')
    args = parser.parse_args()
    target_job = None
    if args.target_only:
        if len(args.target_only) not in (2, 3):
            parser.error('--target-only takes TISSUE N [SEED]')
        tissue, size, *seeds = args.target_only
        try:
            target_job = (tissue, 'main', int(size), int(seeds[0]) if seeds else 1001)
        except ValueError:
            parser.error('N and SEED must be integers')
        eligible = (extended_jobs() if args.extended else
                    tumor_repeat_jobs(20) if args.repeat_size == 20 else [])
        if target_job not in eligible:
            parser.error('--target-only requires a matching extended or N=20 repeat draw')

    if args.completed_only and not args.panel:
        parser.error('--completed-only requires --panel')
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    cfg = json.loads(config.read_text())
    _, frozen = verify_frozen_inputs()
    node_index = json.loads((ROOT/cfg['node_index']).read_text())
    preflight = json.loads((ROOT/'docs/wp1_v2/n35_preflight_v4.json').read_text())
    diagnostic_jobs = json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
    jobs = {}
    requested = extended_jobs() if args.extended else (
        panel_jobs() if args.panel else sorted(panel_jobs()[:4], key=lambda job: (job[0], job[1] == 'main'))
    )
    if args.repeat_size:
        requested = tumor_repeat_jobs(args.repeat_size)
    for tissue, study, n, seed in ([target_job] if target_job else requested):
        key = f'{tissue}/{study}'
        relative = Path(key)/draw_key(n, seed)
        report_key = f'{key}/N{n}/seed{seed}' if (args.panel or args.extended or args.repeat_size) else key
        fit = successful_attempt(ROOT/'outputs/n35_pairs_cap_refits_v1'/relative)
        tuning = successful_attempt(ROOT/'outputs/n35_pairs_cap_tuning_v1'/relative)
        if fit is None or tuning is None:
            if args.completed_only and fit is None:
                continue
            raise ValueError(f'Waiting for completed fit: {report_key}')
        ref = registered_reference(ROOT, cfg, key)
        identifiers = (tissue, study, seed)
        config_hash, model_hash = sha256(config), sha256(ref/'model.pt')
        if not complete(tuning, 'tuning', config_hash, model_hash, expected_job=identifiers, n=n):
            raise ValueError(f'Incomplete tuning: {key}')
        if not complete(fit,'refit',config_hash,model_hash,sha256(tuning/'selection.json'),expected_job=identifiers, n=n):
            raise ValueError(f'Incomplete fit: {key}')
        record = node_index['records'][f'{key}/prior']
        node_path = ROOT/record['manifest']
        if sha256(node_path) != record['sha256']:
            raise ValueError(f'Changed node manifest: {key}')
        nodes = json.loads(node_path.read_text())
        main = study == 'main'
        source_name, target_name, evaluation_name = (
            ('normal_reference', 'A', 'E') if main else
            ('normal_control_reference','normal_control_A','normal_control_E'))
        pool_names = [source_name, target_name, evaluation_name] + (['S'] if main else [])
        pools = {}
        base = Path('manifests/wp1_v2')/tissue
        for name in pool_names:
            path = base/f'{name}.csv'
            if sha256(ROOT/path) != frozen['files'][str(path)]:
                raise ValueError(f'Changed pool: {path}')
            frame = pd.read_csv(ROOT/path)
            assert_same_tissue(frame, tissue, normal=not main or name == source_name)
            if tissue == 'BRCA' and not frame.sex.eq('Female').all():
                raise ValueError('Female-only breast cohort required')
            pools[name] = frame
        assert_disjoint(pools)
        feature_path = base/f'features_{study}.csv'
        if sha256(ROOT/feature_path) != frozen['files'][str(feature_path)]:
            raise ValueError(f'Changed features: {feature_path}')
        cache = ROOT/f'data/processed/{tissue}_expression.npz'
        if sha256(cache) != preflight['studies'][key]['expression_cache_sha256']:
            raise ValueError(f'Changed expression cache: {tissue}')
        silver = None
        if main:
            job = next(j for j in diagnostic_jobs if (j['cancer'],j['study'],j['job']) == (tissue,study,'silver'))
            silver = cached_network(ROOT,cfg,tissue,study,'silver',job)
        jobs[report_key] = (n, seed, fit, nodes, ROOT/feature_path, cache, pools[evaluation_name], silver)
    if not jobs:
        raise ValueError('No completed fits to evaluate')
    if not args.execute:
        print(f'{len(jobs)} input sets verified. Add --execute to compute descriptive endpoints.')
        return

    reports = {}
    for key, (n, seed, fit, nodes, features, cache, evaluation, registered_silver) in jobs.items():
        with np.load(cache) as data:
            expr = source_standardized_input(data['log2_tpm1'], data['genes'], data['samples'],
                                             pd.read_csv(features), evaluation)
        r, x = (expr.loc[nodes[k]].T.to_numpy() for k in ('regulators', 'targets'))
        prior = checked_weights(fit/'PRIOR.csv', nodes)
        tolerance = nodes['support_tolerance']
        source_edges = abs(prior) > tolerance
        silver = (project_nodes(pd.read_csv(registered_silver[0],index_col=0),nodes).to_numpy()
                  if registered_silver is not None else None)
        rows = []
        omitted = json.loads((fit/'started.json').read_text()).get('target_only_omitted_for_runtime', False)
        target_network = None
        if target_job:
            tissue, study, _, _ = target_job
            plan = json.loads(draw_plan(ROOT, n, seed).read_text())
            job = next(job for job in plan['jobs']
                       if (job['tissue'], job['study']) == (tissue, study))
            target_network, provenance = cached_network(ROOT, cfg, tissue, study, draw_key(n, seed), job)
        for method in cfg['methods']:
            path = fit/f'{method}.csv'
            if method == 'HLICORN_TARGET_ONLY' and omitted:
                if target_network is None:
                    continue
                weights = project_nodes(pd.read_csv(target_network, index_col=0), nodes).to_numpy()
            else:
                weights = checked_weights(path, nodes)
            rank_only = method == 'NETREX2018'
            edges = weights > 0 if rank_only else abs(weights) > tolerance
            rows.append({
                'method': method,
                'E_mse': None if rank_only else prediction_nmse(r,x,weights,np.ones(x.shape[1])),
                'silver_ap_norm': None if silver is None else normalized_ap(weights,silver,tolerance)['ap_norm'],
                'edges_added_vs_prior': int((edges & ~source_edges).sum()),
                'edges_removed_vs_prior': int((~edges & source_edges).sum()),
            })
            if (args.panel or args.extended or args.repeat_size) and not args.completed_only and silver is not None:
                rows[-1].update(edge_ranking_summary(weights, abs(silver)>tolerance, int(source_edges.sum())))
        reports[key] = {'seed':seed,'N':n,'E_patients':len(evaluation), 'methods':rows,
                        'refit_success_sha256':sha256(fit/'success.json'),
                        'silver':registered_silver[1] if registered_silver is not None else None}
        if target_network is not None:
            reports[key]['registered_target_only'] = provenance
        elif omitted:
            reports[key]['omitted_methods'] = {'HLICORN_TARGET_ONLY': ('outside the N=50/100 extension scope' if args.extended else 'target-only inference deferred for small-N repeats' if args.repeat_size in (5, 10, 20) else 'small-N runtime amendment')}
    if args.completed_only:
        output = ROOT/'outputs/pairs_cap_panel_v1/snapshots'/f'completed_{len(jobs):02d}'
        scope = 'partial descriptive sample-size panel using previously evaluated patient pools'
        title = 'Pairs-cap sample-size panel, completed draws'
        intro = f'{len(jobs)} of {len(requested)} draws. E MSE uses source-standardized expression.'
    elif target_job and args.repeat_size:
        tissue, _, n, seed = target_job
        output = ROOT/'outputs/pairs_cap_panel_v1/extended_target_only'/tissue/draw_key(n, seed)
        scope = 'secondary paired target-only comparison'
        title = 'Pairs-cap de novo comparison'
        intro = 'One frozen draw. E MSE uses source-standardized expression.'
    elif args.repeat_size:
        output = ROOT/f'outputs/pairs_cap_panel_v1/n{args.repeat_size}_repeat_evaluation'
        scope = f'secondary repeated N={args.repeat_size} tumor comparison'
        title = f'Pairs-cap N={args.repeat_size} tumor repetitions'
        intro = 'Additional paired draws 1002–1004. E MSE uses source-standardized expression.'
    elif args.extended:
        output = ROOT/'outputs/pairs_cap_panel_v1/extended_evaluation'
        if target_job:
            tissue, _, n, seed = target_job
            output = output.parent/'extended_target_only'/tissue/draw_key(n, seed)
        scope = 'secondary N=50/100 tumor sample-size extension'
        title = 'Pairs-cap N=50/100 tumor extension'
        intro = 'One frozen draw per tissue and sample size. E MSE uses source-standardized expression.'
    elif args.panel:
        output = ROOT/'outputs/pairs_cap_panel_v1/evaluation'
        scope = 'descriptive sample-size panel using previously evaluated patient pools'
        title = 'Pairs-cap sample-size panel'
        intro = 'Frozen cohort results by draw. E MSE uses source-standardized expression.'
    else:
        output = ROOT/'outputs/n35_pairs_cap_evaluation_v1'
        scope = 'descriptive first draw using previously evaluated patient pools'
        title = 'Pairs-cap follow-up, seed 1001'
        intro = 'First-draw descriptive results on the frozen cohorts. E MSE uses source-standardized expression.'
    json_once(output/'results.json', {'config_sha256':sha256(config),
              'scope':scope,'results':reports})
    lines = [f'# {title}', intro,
             '| Tissue/study | Method | E MSE | Silver normalized AP | Added edges | Removed edges |',
             '|---|---|---:|---:|---:|---:|']
    def fmt(number):
        return '—' if number is None else f'{number:.5f}'
    for key,value in reports.items():
        for row in value['methods']:
            lines.append(f"| {key} | {row['method']} | {fmt(row['E_mse'])} | {fmt(row['silver_ap_norm'])} | {row['edges_added_vs_prior']} | {row['edges_removed_vs_prior']} |")
    write_once(output/'summary.md', '\n'.join(lines)+'\n')
    print(f'Saved descriptive follow-up metrics in {output}')


if __name__ == '__main__':
    main()
