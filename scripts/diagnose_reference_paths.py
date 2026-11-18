"""Reproduce masked/free scoring-path diagnostics on normal reference data only."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256, json_once


def main():
    records = {}
    for tissue in ['BRCA','LUAD']:
        records[tissue] = {}
        for series, mode in [('reference_v2','masked'), ('reference_free_diagnostic_v1','free')]:
            folder = ROOT/'outputs'/series/tissue/'normal_control/attempt_01'
            success = json.loads((folder/'success.json').read_text())
            started = json.loads((folder/'started.json').read_text())
            for name,digest in success['output_hashes'].items():
                if sha256(folder/name) != digest:
                    raise ValueError('Changed source attempt')
            nodes_file = ROOT/'manifests/adaptation_v1'/tissue/'normal_control/nodes.json'
            if sha256(nodes_file) != started['node_manifest_sha256']:
                raise ValueError('Changed source nodes')
            nodes = json.loads(nodes_file.read_text())
            expression_path = ROOT/'data/processed/wp1_v2'/tissue/'normal_control/prior/expression.csv'
            if sha256(expression_path) != started['source_expression_sha256']:
                raise ValueError('Changed source expression')
            expression = pd.read_csv(expression_path,index_col=0)
            x = expression.loc[nodes['targets']].T.to_numpy()
            r = expression.loc[nodes['regulators']].T.to_numpy()
            prior = pd.read_csv(ROOT/nodes['source_prior'],index_col=0).loc[nodes['targets'],nodes['regulators']].to_numpy()
            state = torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
            w = state['decoder_weight'].numpy()*state['support'].numpy().T
            encoder = state['encoder_weight'].numpy()
            if mode == 'masked':
                encoder = encoder*state['attention'].sigmoid().numpy()*state['support'].numpy()
            mean = x@encoder
            noise = float(state['log_observation_variance'].exp())
            prediction_variance = noise+float(state['prior_variance'])*np.square(w).sum(axis=0)
            history = json.loads((folder/'history.json').read_text())
            loss = np.asarray([row['loss'] for row in history])
            records[tissue][mode] = {
                'patients':len(expression.columns),'checkpoint':str((folder/'model.pt').relative_to(ROOT)),
                'checkpoint_sha256':sha256(folder/'model.pt'),'source_expression_sha256':sha256(expression_path),
                'prior_measured_MSE':float(np.mean((x-r@prior.T)**2)),
                'trained_measured_MSE':float(np.mean((x-r@w)**2)),
                'trained_inferred_mean_MSE':float(np.mean((x-mean@w)**2)),
                'encoder_TF_alignment_MSE':float(np.mean((mean-r)**2)),
                'observation_variance':noise,
                'mean_total_conditional_predictive_variance':float(prediction_variance.mean()),
                'mean_observation_only_score':float(np.mean((x-r@w)**2/noise)),
                'mean_full_predictive_variance_score':float(np.mean((x-r@w)**2/prediction_variance)),
                'last100_loss_relative_change':float(loss[-100:].mean()/loss[-200:-100].mean()-1),
                'seconds':success['seconds']}
    json_once(ROOT/'docs/wp1_v2/source_encoder_diagnostic_results_v1.json',{
        'scope':'normal-control references only; no A/S/E expression, no automatic primary-mode adoption',
        'predictive_variance':'diagnostic mathematical identity, not an adopted new study score',
        'interpretation':'in-sample source fit, not independent generalization or superiority evidence',
        'diagnostic_code_sha256':sha256(Path(__file__)), 'records':records})
    for tissue, modes in records.items():
        print(tissue, {mode:round(values['trained_measured_MSE'],4) for mode,values in modes.items()},
              'prior',round(modes['masked']['prior_measured_MSE'],4))


if __name__ == '__main__':
    main()
