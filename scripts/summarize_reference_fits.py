"""Verify source checkpoints and record source-only optimization diagnostics."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.provenance import sha256, json_once
from smallregnet.reference_registry import registered_reference


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--series', choices=['reference_v1','reference_v2'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--registered-config',type=Path)
    args = p.parse_args()
    if (args.series is None) == (args.registered_config is None):
        p.error('Choose exactly one --series or --registered-config')
    config=json.loads(args.registered_config.read_text()) if args.registered_config else None
    records = {}
    for tissue in ['BRCA','LUAD']:
        for study in ['main','normal_control']:
            folder = (registered_reference(ROOT,config,f'{tissue}/{study}') if config is not None
                      else ROOT/'outputs'/args.series/tissue/study/'attempt_01')
            if not (folder/'success.json').exists():
                raise ValueError(f'Incomplete reference fit: {folder}')
            meta = json.loads((folder/'success.json').read_text())
            for name, digest in meta['output_hashes'].items():
                if sha256(folder/name) != digest:
                    raise ValueError('Changed reference output')
            started = json.loads((folder/'started.json').read_text())
            node_path = ROOT/'manifests/adaptation_v1'/tissue/study/'nodes.json'
            if sha256(node_path) != started['node_manifest_sha256']:
                raise ValueError('Changed nodes')
            nodes = json.loads(node_path.read_text())
            source = ROOT/'data/processed/wp1_v2'/tissue/study/'prior/expression.csv'
            if sha256(source) != started['source_expression_sha256']:
                raise ValueError('Changed reference expression')
            prior_path = ROOT/nodes['source_prior']
            if sha256(prior_path) != started['prior_sha256']:
                raise ValueError('Changed source prior')
            frame = pd.read_csv(source, index_col=0)
            r = frame.loc[nodes['regulators']].T.to_numpy()
            x = frame.loc[nodes['targets']].T.to_numpy()
            prior = pd.read_csv(prior_path, index_col=0).loc[nodes['targets'],nodes['regulators']].to_numpy()
            state = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
            w = state['decoder_weight'].numpy()*state['support'].numpy().T
            var = float(state['log_observation_variance'].exp())
            if not np.isfinite(w).all() or not np.isfinite(var) or var <= 0:
                raise ValueError('Invalid reference fit')
            encoder=state['encoder_weight'].numpy()
            if 'attention' in state:
                encoder=encoder*state['attention'].sigmoid().numpy()*state['support'].numpy()
            mean=x@encoder
            noise_optimum=float(np.mean((x-mean@w)**2)+np.mean(state['posterior_logvar'].exp().numpy()@np.square(w)))
            history = json.loads((folder/'history.json').read_text())
            loss = np.asarray([v['loss'] for v in history])
            if len(loss) < 200 or not np.isfinite(loss).all():
                raise ValueError('Incomplete/nonfinite history')
            records[f'{tissue}/{study}'] = {
                'output': str(folder.relative_to(ROOT)), 'seconds': meta['seconds'],
                'checkpoint_sha256': sha256(folder/'model.pt'), 'settings': started['settings'],
                'noise_conditional_optimum':noise_optimum, 'noise_optimum_to_saved_ratio':noise_optimum/var,
                'source_inferred_mean_MSE':float(np.mean((x-mean@w)**2)),
                'TF_alignment_MSE':float(np.mean((mean-r)**2)),
                'patients': len(frame.columns), 'learned_observation_variance': var,
                'source_prior_measured_TF_MSE': float(np.mean((x-r@prior.T)**2)),
                'source_decoder_measured_TF_MSE': float(np.mean((x-r@w)**2)),
                'final_100_step_mean_loss': float(loss[-100:].mean()),
                'preceding_100_step_mean_loss': float(loss[-200:-100].mean()),
                'relative_change_last_100_vs_preceding_100': float(loss[-100:].mean()/loss[-200:-100].mean()-1),
                'note': 'Training-only measurements. A finite/decreased ELBO loss does not prove convergence, generalization, calibrated noise or adaptation success. Measured-TF MSE and ELBO optimize different objectives.'}
    json_once(args.out, {'scope': 'normal_reference_only_no_A_S_E_expression', 'series': args.series or 'registered_corrected_reference_v3', 'records': records})
    for name, record in records.items():
        print(name, 'seconds', round(record['seconds'], 1), 'loss window relative change',
              round(record['relative_change_last_100_vs_preceding_100'], 5))


if __name__ == '__main__':
    main()
