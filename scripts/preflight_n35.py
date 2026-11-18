"""Read-only study checks and an immutable N35 planning report; never fits models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.cohorts import assert_disjoint, assert_same_tissue
from smallregnet.provenance import sha256, json_once
from smallregnet.validation import patient_folds, hidden_gene_indices
from run_wp1_inference import verify_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'docs/wp1_v2/n35_preflight_v1.json')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/n35_pilot_candidate_v1.json')
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    cfg = json.loads(cfg_path.read_text())
    _, index = verify_snapshot()
    nodes_path = ROOT/cfg['node_index']
    nodes_index = json.loads(nodes_path.read_text())
    report = {'config_sha256': sha256(cfg_path), 'node_index_sha256': sha256(nodes_path),
              'no_fits_performed': True, 'studies': {}, 'execution_authorized': False}
    for tissue in cfg['tissues']:
        base = ROOT/'manifests/wp1_v2'/tissue
        for study in cfg['studies']:
            control = study == 'normal_control'
            names = (['normal_control_reference', 'normal_control_A', 'normal_control_E'] if control
                     else ['normal_reference', 'A', 'S', 'E'])
            pools = {name: pd.read_csv(base/(name+'.csv')) for name in names}
            assert_disjoint(pools)
            for name, frame in pools.items():
                assert_same_tissue(frame, tissue, normal=control or name == 'normal_reference')
                if tissue == 'BRCA' and not frame.sex.eq('Female').all():
                    raise ValueError('BRCA female-only restriction violated')
            node_record = nodes_index['records'][f'{tissue}/{study}/prior']
            node_file = ROOT/node_record['manifest']
            if sha256(node_file) != node_record['sha256']:
                raise ValueError('Changed node manifest')
            nodes = json.loads(node_file.read_text())
            prior_file = ROOT/nodes['source_prior']
            if sha256(prior_file) != nodes['source_sha256']:
                raise ValueError('Changed prior')
            prior = pd.read_csv(prior_file, index_col=0).loc[nodes['targets'], nodes['regulators']]
            if not (prior.abs().gt(nodes['support_tolerance']).sum(axis=0) > 0).all():
                raise ValueError('NetREX has unsupported TF columns')
            source_job = next(j for j in json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
                              if (j['cancer'], j['study'], j['job']) == (tissue, study, 'prior'))
            for name, digest in source_job['input_hashes'].items():
                if sha256(ROOT/source_job['inputs']/name) != digest:
                    raise ValueError('Changed source expression input')
            adaptation_pool = pools['normal_control_A' if control else 'A']
            unique, draws = {}, []
            for seed in cfg['pilot_draws']:
                path = base/('normal_draws' if control else 'draws')/f'N35_seed{seed}.csv'
                relative = str(path.relative_to(ROOT))
                if sha256(path) != index['files'][relative]:
                    raise ValueError('Changed draw manifest')
                draw = pd.read_csv(path)
                if len(draw) != 35 or draw.patient_id.duplicated().any():
                    raise ValueError('N35 draw must contain 35 unique patients')
                if not set(draw.patient_id) <= set(adaptation_pool.patient_id):
                    raise ValueError('Draw escapes A')
                assert_same_tissue(draw, tissue, normal=control)
                identity = hashlib.sha256('\n'.join(sorted(draw.patient_id)).encode()).hexdigest()
                first_seed = unique.setdefault(identity, seed)
                folds = patient_folds(draw.patient_id.to_numpy(), draw.sex.to_numpy(), folds=3, seed=20261118)
                draws.append({'seed': seed, 'manifest': relative, 'sha256': sha256(path),
                              'reuse_draw_seed': None if seed == first_seed else first_seed,
                              'validation_fold_patient_ids': [draw.patient_id.iloc[v].tolist() for _, v in folds]})
            hidden = hidden_gene_indices(nodes['targets'], fraction=.2, seed=20261118)
            report['studies'][f'{tissue}/{study}'] = {
                'reference_patients': len(pools[names[0]]), 'adaptation_pool': len(adaptation_pool),
                'targets': len(prior), 'regulators': len(prior.columns),
                'unique_N35_draws': len(unique), 'draws': draws,
                'hidden_validation_target_ids': [nodes['targets'][int(i)] for i in hidden],
                'source_expression_hashes': source_job['input_hashes'],
                'expression_cache_sha256': sha256(ROOT/f'data/processed/{tissue}_expression.npz'),
                'prior_sha256': nodes['source_sha256'], 'node_manifest_sha256': sha256(node_file)}
    json_once(args.out, report)
    print(json.dumps({name: {k: value[k] for k in ['reference_patients','targets','regulators','unique_N35_draws']}
                      for name, value in report['studies'].items()}, indent=2))
    print('Preflight only: no fit or inference launched. Report:', args.out)


if __name__ == '__main__':
    main()
