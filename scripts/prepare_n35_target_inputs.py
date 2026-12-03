"""Prepare frozen first-draw target-only inputs; never launch pyHLicorn."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.provenance import sha256, json_once, write_once
from smallregnet.cohorts import assert_same_tissue, assert_disjoint
from smallregnet.network_inputs import source_standardized_input, centered_discretization
from run_wp1_inference import verify_snapshot, verify_frozen_inputs
from smallregnet.pairs_cap import EXTENDED_SIZES, SAMPLE_SIZES, draw_plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=range(1001,1011),default=1001)
    parser.add_argument('--n', type=int, choices=SAMPLE_SIZES, default=35)
    parser.add_argument('--pairs-cap', action='store_true')
    args=parser.parse_args()
    if args.n != 35 and not args.pairs_cap:
        parser.error('Smaller draws use the pairs-cap workflow')
    cfg, frozen = verify_frozen_inputs() if args.pairs_cap else verify_snapshot()
    preflight_path = ROOT/'docs/wp1_v2/n35_preflight_v2.json'
    preflight = json.loads(preflight_path.read_text())
    jobs = []
    for tissue in ['BRCA', 'LUAD']:
        cache = ROOT/f'data/processed/{tissue}_expression.npz'
        if sha256(cache) != preflight['studies'][f'{tissue}/main']['expression_cache_sha256']:
            raise ValueError('Changed expression cache')
        with np.load(cache) as data:
            studies = ('main',) if args.n in EXTENDED_SIZES else ('main', 'normal_control')
            for study in studies:
                if args.n == 35 and args.seed != 1001 and study == 'normal_control':
                    continue  # Identical N35 control donors: reuse seed1001, no duplicate files/fits.
                control = study == 'normal_control'
                base = ROOT/'manifests/wp1_v2'/tissue
                draw = base/('normal_draws' if control else 'draws')/f'N{args.n}_seed{args.seed}.csv'
                features_file = base/f'features_{study}.csv'
                for path in [draw, features_file]:
                    if sha256(path) != frozen['files'][str(path.relative_to(ROOT))]:
                        raise ValueError('Changed frozen manifest/features')
                manifest = pd.read_csv(draw)
                assert_same_tissue(manifest, tissue, normal=control)
                if len(manifest) != args.n:
                    raise ValueError('Unexpected draw size')
                if tissue == 'BRCA' and not manifest.sex.eq('Female').all():
                    raise ValueError('Female-only BRCA required')
                names = ['normal_control_A','normal_control_E','normal_control_reference'] if control else ['A','S','E','normal_reference']
                pools = {name: pd.read_csv(base/(name+'.csv')) for name in names}
                assert_disjoint(pools)
                if not set(manifest.patient_id) <= set(pools[names[0]].patient_id):
                    raise ValueError('Target-only draw outside A')
                features = pd.read_csv(features_file)
                expression = source_standardized_input(data['log2_tpm1'], data['genes'], data['samples'], features, manifest)
                discrete = centered_discretization(expression, cfg['pyhlicorn']['sigma'])
                destination = ROOT/'data/processed/adaptation_v1'/tissue/study/f'target_only_N{args.n}_seed{args.seed}'
                targets = features.loc[features.role == 'target', 'gene_id'].tolist()
                regulators = features.loc[features.role == 'TF', 'gene_id'].tolist()
                write_once(destination/'expression.csv', expression.to_csv(lineterminator='\n'))
                write_once(destination/'discrete.csv', discrete.to_csv(lineterminator='\n'))
                write_once(destination/'targets.txt', '\n'.join(targets)+'\n')
                write_once(destination/'tfs.txt', '\n'.join(regulators)+'\n')
                jobs.append({'tissue': tissue, 'study': study, 'N': args.n, 'seed': args.seed,
                             'manifest': str(draw.relative_to(ROOT)), 'manifest_sha256': sha256(draw),
                             'features': str(features_file.relative_to(ROOT)), 'features_sha256': sha256(features_file),
                             'inputs': str(destination.relative_to(ROOT)),
                             'input_hashes': {p.name: sha256(p) for p in sorted(destination.iterdir())},
                             'full_inference_targets': len(targets), 'full_inference_TFs': len(regulators),
                             'projection': 'Infer on full frozen WP1 universe, then project to adaptation_v1 nodes'})
    json_once(draw_plan(ROOT, args.n, args.seed), {
        'status': 'inputs_prepared_not_authorization_to_launch', 'preflight_sha256': sha256(preflight_path),
        'inference_config_sha256': sha256(ROOT/'configs/wp1_v2.json'), 'jobs': jobs})
    print(f'Prepared {len(jobs)} target-only input sets for seed{args.seed}; no inference launched.')


if __name__ == '__main__':
    main()
