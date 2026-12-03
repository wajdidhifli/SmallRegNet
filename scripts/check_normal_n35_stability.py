"""Check fixed-cohort refit stability at N=35 separately from donor resampling."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['SMALLREGNET_NETREX_TF_GRAM'] = '0'

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.netrex import fit_candidate
from smallregnet.provenance import json_once, sha256
from smallregnet.reference_registry import registered_reference
from smallregnet.refitting import selected_controls, verified_selection
from smallregnet.reference_models import ReferenceVAE


def checked(folder):
    receipt = json.loads((folder/'success.json').read_text())
    for name, digest in receipt['output_hashes'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Changed output: {folder/name}')
    return json.loads((folder/'started.json').read_text())


def check_adapters(tissue, fit, meta, cfg, config, seeds):
    ref = registered_reference(ROOT, cfg, f'{tissue}/normal_control')/'model.pt'
    if sha256(ref) != meta['reference_checkpoint_sha256']:
        raise ValueError('Reference checkpoint changed')
    path = ROOT/'outputs/n35_pairs_cap_tuning_v1'/tissue/'normal_control/seed1001/attempt_01'
    if sha256(path/'selection.json') != meta['tuning_selection_sha256']:
        raise ValueError('Tuning selection changed')
    chosen = verified_selection(path, config, tissue, 'normal_control')
    job = meta['target_job']
    path = ROOT/job['inputs']/'expression.csv'
    if sha256(path) != job['input_hashes']['expression.csv']:
        raise ValueError('Adaptation expression changed')
    x = pd.read_csv(path, index_col=0)
    prior = pd.read_csv(fit/'PRIOR.csv', index_col=0)
    tf = x.loc[prior.columns].T.to_numpy()
    target = x.loc[prior.index].T.to_numpy()
    settings = cfg['reference_training']
    torch.set_num_threads(settings['torch_threads'])
    first = None
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ReferenceVAE(torch.tensor(prior.to_numpy(), dtype=torch.float32),
                             prior_std=settings['prior_std'],
                             observation_std=settings['initial_observation_std'],
                             encoder_mode=settings['encoder_mode'])
        model.load_state_dict(torch.load(ref, map_location='cpu', weights_only=True))
        model.eval()
        result = selected_controls(model, tf, target, prior.to_numpy(), cfg, chosen)
        weights = {name: row['weights'] for name,row in result.items()}
        if first is None:
            first = weights
        for name, values in weights.items():
            np.testing.assert_array_equal(values, first[name])
            np.testing.assert_allclose(values, pd.read_csv(fit/f'{name}.csv', index_col=0).to_numpy(),
                                       rtol=1e-8, atol=1e-10)
    return list(first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-netrex', action='store_true', help='Run the three additional NetREX seeds per tissue')
    args = parser.parse_args()
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    cfg = json.loads(config.read_text())
    out = ROOT/'outputs/normal_n35_seed_stability_v1'
    for tissue in ('BRCA', 'LUAD'):
        fit = ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'normal_control/seed1001/attempt_01'
        fit_meta = checked(fit)
        native = fit/'netrex_native'
        baseline = checked(native)
        first_seed = baseline['seed']
        seeds = list(range(first_seed, first_seed + 4))
        methods = check_adapters(tissue, fit, fit_meta, cfg, config, seeds)
        json_once(out/tissue/'adapter_check.json', {
            'methods': methods, 'seeds': seeds, 'exact_between_replays': True,
            'baseline_success_sha256': sha256(fit/'success.json'),
        })
        print(f'{tissue}: SmallRegNet weights identical across all four replay seeds', flush=True)
        if not args.execute_netrex:
            continue
        upstream = ROOT/cfg['netrex']['source']
        if sha256(upstream) != baseline['upstream_sha256'] or baseline['native_bootstraps'] != 2:
            raise ValueError('NetREX baseline provenance differs')
        expression = pd.read_csv(native/'expression.tsv', sep='\t', header=None, index_col=0,
                                 float_precision='round_trip')
        support = pd.read_csv(native/'prior.tsv', sep='\t', index_col=0)
        original = pd.read_csv(native/'native_ranks.csv', index_col=0).to_numpy()
        original_support = original > 0
        results = []
        for seed in seeds:
            if seed == first_seed:
                ranks = original
            else:
                parent = out/tissue/f'netrex_seed{seed}'
                attempts = sorted(parent.glob('attempt_*'))
                completed = next((p for p in reversed(attempts) if (p/'success.json').is_file()), None)
                if completed:
                    meta = checked(completed)
                    if meta['seed'] != seed:
                        raise ValueError('Saved replay seed differs')
                    ranks = pd.read_csv(completed/'native_ranks.csv',index_col=0).to_numpy()
                else:
                    ranks = fit_candidate(
                        expression, support, upstream_path=upstream,
                        workdir=parent/f'attempt_{len(attempts)+1:02d}', seed=seed,
                        **{k: baseline[k] for k in ('retention', 'total_edge_ratio', 'iterations')}
                    )['ranks']
            edges = ranks > 0
            results.append({'seed': seed, 'support_jaccard_vs_original':
                            float((edges & original_support).sum()/(edges | original_support).sum()),
                            'changed_rank_cells': int((ranks != original).sum()),
                            'edges_added_vs_prior': int((edges & ~support.to_numpy(dtype=bool)).sum()),
                            'edges_removed_vs_prior': int((~edges & support.to_numpy(dtype=bool)).sum())})
            print(f'{tissue}: NetREX seed {seed} checked', flush=True)
        json_once(out/tissue/'netrex_stability.json', {
            'baseline_success_sha256': sha256(native/'success.json'), 'results': results})


if __name__ == '__main__':
    main()
