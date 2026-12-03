"""Record PI-agreed source-only nodes; does not fit or evaluate any method."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.node_universe import reference_nodes
from smallregnet.provenance import sha256, json_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs-cap', action='store_true', help='Freeze a separate universe for the new inference recipe')
    args = parser.parse_args()
    manifest_root = ROOT/'manifests'/('adaptation_pairs_cap_v1' if args.pairs_cap else 'adaptation_v1')
    if args.pairs_cap:
        recipe_path = ROOT/'configs/wp1_pairs_cap_v1.json'
        recipe = json.loads(recipe_path.read_text())
    else:
        status = json.loads((ROOT/'outputs/wp1_v2/batch/status.json').read_text())
    records = {}
    for tissue in ['BRCA', 'LUAD']:
        for study in ['main', 'normal_control']:
            key = f'{tissue}/{study}/prior'
            if args.pairs_cap:
                folder = ROOT/recipe['projected_networks']/key/'attempt_01'
                provenance = json.loads((folder/'provenance.json').read_text())
                raw = ROOT/provenance['source_attempt']
                if (raw != ROOT/recipe['raw_outputs']/key/'attempt_01'
                        or sha256(raw/'success.json') != provenance['source_success_sha256']):
                    raise ValueError(f'Prior no longer matches the registered attempt: {key}')
                expected_hash = provenance['weights_sha256']
            else:
                job = status['jobs'][key]
                if job['status'] != 'complete':
                    raise ValueError(f'Incomplete prior: {key}')
                folder = ROOT/job['output']
                success = json.loads((folder/'success.json').read_text())
                expected_hash = success['output_hashes']['weights.csv']
            source = folder/'weights.csv'
            if sha256(source) != expected_hash:
                raise ValueError(f'Prior hash changed: {key}')
            prior = pd.read_csv(source, index_col=0)
            nodes = {**reference_nodes(prior), 'tissue': tissue, 'study': study,
                     'source_prior': str(source.relative_to(ROOT)), 'source_sha256': sha256(source),
                     'original_targets': len(prior), 'original_regulators': len(prior.columns)}
            dest = manifest_root/tissue/study/'nodes.json'
            json_once(dest, nodes)
            records[key] = {'manifest': str(dest.relative_to(ROOT)), 'sha256': sha256(dest),
                            'targets': len(nodes['targets']), 'regulators': len(nodes['regulators'])}
    index = {
        'scope': 'PI-agreed reference-supported nodes; not authorization for comparison runs',
        'support_rule': 'abs(prior coefficient)>1e-6, matching existing metric support convention',
        'records': records}
    if args.pairs_cap:
        index['inference_recipe_sha256'] = sha256(recipe_path)
    json_once(manifest_root/'index.json', index)
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
