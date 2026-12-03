"""Resolve a registered pairs-cap network by recipe and frozen inference inputs."""
import json
from pathlib import Path
from .provenance import sha256


EXTENDED_SIZES = (50, 100)
SAMPLE_SIZES = (5, 10, 20, 35) + EXTENDED_SIZES


def draw_key(n, seed):
    return f'seed{seed}' if n == 35 else f'N{n}_seed{seed}'


def draw_plan(root, n, seed):
    if n != 35:
        return root/'outputs/pairs_cap_panel_v1/plans'/f'N{n}_seed{seed}.json'
    name = 'n35_target_only_plan_v1.json' if seed == 1001 else f'n35_target_only_plan_seed{seed}_v1.json'
    return root/'docs/wp1_v2'/name


def panel_jobs():
    tissues = ('BRCA', 'LUAD')
    return [
        *((tissue, study, 35, 1001) for study in ('normal_control', 'main') for tissue in tissues),
        *((tissue, 'main', 35, seed) for seed in (1002, 1003, 1004) for tissue in tissues),
        *((tissue, study, n, 1001) for n in (20, 10, 5)
          for study in ('main', 'normal_control') for tissue in tissues),
    ]


def extended_jobs():
    return [(tissue, 'main', n, 1001) for n in EXTENDED_SIZES for tissue in ('BRCA', 'LUAD')]


def tumor_repeat_jobs(n):
    return [(tissue, 'main', n, seed) for seed in (1002, 1003, 1004)
            for tissue in ('BRCA', 'LUAD')]


def cached_network(root, config, tissue, study, key, job):
    recipe_file = root/config['inference_recipe']
    if sha256(recipe_file) != config['inference_recipe_sha256']:
        raise ValueError('Changed pairs-cap inference recipe')
    recipe = json.loads(recipe_file.read_text())
    base = Path(tissue)/study/key
    folders = sorted((root/recipe['projected_networks']/base).glob('attempt_*'),
                     key=lambda folder: int(folder.name.split('_')[-1]))
    attempt = next((folder.name for folder in reversed(folders) if (folder/'provenance.json').exists()),
                   'attempt_01')
    path = base/attempt
    raw = root/recipe['raw_outputs']/path
    folder = root/recipe['projected_networks']/path
    registered = json.loads((folder/'provenance.json').read_text())
    success = json.loads((raw/'success.json').read_text())
    started = json.loads((raw/'started.json').read_text())
    weights = folder/'weights.csv'
    if (registered['source_attempt'] != str(raw.relative_to(root))
            or registered['source_success_sha256'] != sha256(raw/'success.json')
            or success['output_hashes']['started.json'] != sha256(raw/'started.json')
            or registered['source_model_sha256'] != success['output_hashes']['network.json.gz']
            or registered['weights_sha256'] != sha256(weights)
            or started['manifest_sha256'] != job['manifest_sha256']
            or started['input_hashes'] != job['input_hashes']
            or started['cutoff_ties'] != recipe['cutoff_ties']
            or started['version'] != recipe['pyhlicorn_version']):
        raise ValueError('Cached network differs from the registered recipe or frozen inputs')
    command = started['command']
    for flag, value in recipe['cli_options'].items():
        if command[command.index(f'--{flag}')+1] != str(value):
            raise ValueError(f'Cached network used a different {flag}')
    if started.get('recipe_sha256', config['inference_recipe_sha256']) != config['inference_recipe_sha256']:
        raise ValueError('Cached network has a different recipe hash')
    return weights, {'path':str(weights.relative_to(root)), 'sha256':registered['weights_sha256'],
                     'provenance_sha256':sha256(folder/'provenance.json')}
