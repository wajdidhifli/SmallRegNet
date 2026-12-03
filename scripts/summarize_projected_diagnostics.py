"""Derived diagnostics on fixed prior-only nodes; preserve original WP1 reports."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.node_universe import project_nodes
from smallregnet.provenance import sha256, json_once
from smallregnet.diagnostics import agreement
from smallregnet.metrics import normalized_ap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs-cap', action='store_true')
    args = parser.parse_args()
    if args.pairs_cap:
        from smallregnet.pairs_cap import cached_network
        cfg = json.loads((ROOT/'configs/n35_pairs_cap_followup_v1.json').read_text())
        plan = json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
        jobs = {(j['cancer'],j['study'],j['job']): j for j in plan}
        index_path = ROOT/cfg['node_index']
    else:
        status = json.loads((ROOT/'outputs/wp1_v2/batch/status.json').read_text())
        index_path = ROOT/'manifests/adaptation_v1/index.json'
    index = json.loads(index_path.read_text())
    results = {}
    for tissue in ['BRCA', 'LUAD']:
        record = index['records'][f'{tissue}/main/prior']
        manifest = ROOT/record['manifest']
        if sha256(manifest) != record['sha256']:
            raise ValueError('Node manifest changed')
        nodes = json.loads(manifest.read_text())
        matrices, evidence = {}, {}
        for name in ['prior', 'silver', 'silver_seed2001_half1', 'silver_seed2001_half2']:
            if args.pairs_cap:
                source, _ = cached_network(ROOT,cfg,tissue,'main',name,jobs[tissue,'main',name])
            else:
                job = status['jobs'][f'{tissue}/main/{name}']
                if job['status'] != 'complete':
                    raise ValueError('Incomplete diagnostic')
                folder = ROOT/job['output']
                source = folder/'weights.csv'
                meta = json.loads((folder/'success.json').read_text())
                if sha256(source) != meta['output_hashes']['weights.csv']:
                    raise ValueError('Raw weight hash changed')
            if name == 'prior' and sha256(source) != nodes['source_sha256']:
                raise ValueError('Prior differs from node-selection source')
            matrices[name] = project_nodes(pd.read_csv(source, index_col=0), nodes).to_numpy()
            evidence[name] = {'path': str(source.relative_to(ROOT)), 'sha256': sha256(source)}
        results[tissue] = {'targets': len(nodes['targets']), 'regulators': len(nodes['regulators']),
                          'prior_vs_silver': normalized_ap(matrices['prior'], matrices['silver']),
                          'split_half': agreement(matrices['silver_seed2001_half1'], matrices['silver_seed2001_half2']),
                          'inputs': evidence}
    dest = ROOT/('outputs/n35_pairs_cap_diagnostics_v1/results.json' if args.pairs_cap
                 else 'docs/wp1_v2/diagnostic_results_reference_nodes_v1.json')
    json_once(dest, {'status': 'descriptive_diagnostics_no_adaptation', 'node_index_sha256': sha256(index_path),
                     'results': results})
    print('Saved projected diagnostics:', dest)


if __name__ == '__main__':
    main()
