"""Verify and project one completed pairs-cap network into the frozen universe."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.network_inputs import project_best_candidates
from smallregnet.pairs_cap import draw_key, draw_plan
from smallregnet.provenance import json_once, sha256, write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=Path)
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    recipe_path = ROOT/'configs/wp1_pairs_cap_v1.json'
    recipe = json.loads(recipe_path.read_text())
    series = ROOT/recipe['raw_outputs']
    relative = attempt.relative_to(series)
    tissue, study, key, _ = relative.parts
    start = json.loads((attempt/'started.json').read_text())
    success = json.loads((attempt/'success.json').read_text())
    recorded_hashes = success['output_hashes']
    for name in ('started.json', 'targets.txt', 'network.json.gz', 'models.csv'):
        if sha256(attempt/name) != recorded_hashes[name]:
            raise ValueError(f'Changed output: {name}')
    cmd = start['command']
    options = {f'--{flag}': str(value) for flag, value in recipe['cli_options'].items()}
    if (start['cutoff_ties'] != recipe['cutoff_ties'] or start['version'] != recipe['pyhlicorn_version']
            or any(cmd[cmd.index(flag)+1] != value for flag, value in options.items())):
        raise ValueError('Attempt used a different recipe')
    if key.startswith(('seed', 'N')):
        size, _, seed_key = key.rpartition('_')
        n = int(size.removeprefix('N')) if size else 35
        seed = int(seed_key.removeprefix('seed'))
        if key != draw_key(n, seed):
            raise ValueError('Invalid draw key')
        plan = draw_plan(ROOT, n, seed)
        jobs = json.loads(plan.read_text())['jobs']
        job = next(j for j in jobs if (j['tissue'], j['study'], j['seed'], j['N']) == (tissue, study, seed, n))
        target_count = job['full_inference_targets']
    else:
        plan = ROOT/'docs/wp1_v2/diagnostic_plan.json'
        job = next(j for j in json.loads(plan.read_text())
                   if (j['cancer'], j['study'], j['job']) == (tissue, study, key))
        target_count = job['targets']
    if (start['plan_sha256'] != sha256(plan) or start['manifest_sha256'] != job['manifest_sha256']
            or start['input_hashes'] != job['input_hashes'] or start['target_count'] != target_count):
        raise ValueError('Attempt provenance differs from the frozen job')
    inputs = ROOT/job['inputs']
    for name in ('targets.txt', 'tfs.txt'):
        if sha256(inputs/name) != job['input_hashes'][name]:
            raise ValueError(f'Changed input: {name}')
    targets = (inputs/'targets.txt').read_text().splitlines()
    if (attempt/'targets.txt').read_text().splitlines() != targets or len(targets) != target_count:
        raise ValueError('Attempt did not run the full target list')
    with gzip.open(attempt/'network.json.gz', 'rt') as handle:
        records = json.load(handle)['GRN']
    counts = Counter(record['Target'] for record in records)
    if (not set(counts).issubset(targets) or max(counts.values(), default=0) > 100
            or len(counts) != success['targets_with_models'] or len(records) != success['retained_models']):
        raise ValueError('Network model counts differ from the capped inference record')
    regulators = (inputs/'tfs.txt').read_text().splitlines()
    weights = project_best_candidates(records, targets, regulators)
    output = ROOT/recipe['projected_networks']/relative
    write_once(output/'weights.csv', weights.to_csv())
    json_once(output/'provenance.json', {
        'source_attempt': str(attempt.relative_to(ROOT)),
        'source_success_sha256': sha256(attempt/'success.json'),
        'source_model_sha256': recorded_hashes['network.json.gz'],
        'weights_sha256': sha256(output/'weights.csv'),
        'scope': 'new pairs-cap recipe; full frozen inference universe',
        'targets': len(targets), 'regulators': len(regulators),
        'targets_with_models': len(counts),
        'zero_weight_rows': int((weights == 0).all(axis=1).sum()),
    })
    print(f'Registered network weights: {output/"weights.csv"}')


if __name__ == '__main__':
    main()
