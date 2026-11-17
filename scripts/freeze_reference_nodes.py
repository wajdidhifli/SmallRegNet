"""Record PI-agreed source-only nodes; does not fit or evaluate any method."""
import json
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.node_universe import reference_nodes
from smallregnet.provenance import sha256, json_once


def main():
    status = json.loads((ROOT/'outputs/wp1_v2/batch/status.json').read_text())
    records = {}
    for tissue in ['BRCA', 'LUAD']:
        for study in ['main', 'normal_control']:
            key = f'{tissue}/{study}/prior'
            job = status['jobs'][key]
            if job['status'] != 'complete':
                raise ValueError(f'Incomplete prior: {key}')
            folder = ROOT/job['output']
            success = json.loads((folder/'success.json').read_text())
            source = folder/'weights.csv'
            if sha256(source) != success['output_hashes']['weights.csv']:
                raise ValueError(f'Prior hash changed: {key}')
            prior = pd.read_csv(source, index_col=0)
            nodes = {**reference_nodes(prior), 'tissue': tissue, 'study': study,
                     'source_prior': str(source.relative_to(ROOT)), 'source_sha256': sha256(source),
                     'original_targets': len(prior), 'original_regulators': len(prior.columns)}
            dest = ROOT/'manifests/adaptation_v1'/tissue/study/'nodes.json'
            json_once(dest, nodes)
            records[key] = {'manifest': str(dest.relative_to(ROOT)), 'sha256': sha256(dest),
                            'targets': len(nodes['targets']), 'regulators': len(nodes['regulators'])}
    json_once(ROOT/'manifests/adaptation_v1/index.json', {
        'scope': 'PI-agreed reference-supported nodes; not authorization for comparison runs',
        'support_rule': 'abs(prior coefficient)>1e-6, matching existing metric support convention',
        'records': records})
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
