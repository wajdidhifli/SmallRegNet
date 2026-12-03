"""Register four corrected source fits; reuse matching control diagnostics."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256,json_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/n35_pilot_candidate_v4.json')
    config_file = parser.parse_args().config.resolve()
    cfg=json.loads(config_file.read_text());records={}
    node_index=json.loads((ROOT/cfg['node_index']).read_text())
    for key,directory in cfg['reference_checkpoint_candidates'].items():
        tissue,study=key.split('/');folder=ROOT/directory
        meta=json.loads((folder/'started.json').read_text())
        done=json.loads((folder/'success.json').read_text())
        if meta['settings'] != cfg['reference_training']:
            raise ValueError(f'Actual training recipe mismatch: {key}')
        for name,digest in done['output_hashes'].items():
            if sha256(folder/name)!=digest:raise ValueError('Changed raw reference output')
        command=meta['command'];source_cfg=Path(command[command.index('--config')+1])
        source_cfg=source_cfg if source_cfg.is_absolute() else ROOT/source_cfg
        if sha256(source_cfg)!=meta['config_sha256']:raise ValueError('Changed original source configuration')
        nodes_file=ROOT/node_index['records'][f'{key}/prior']['manifest']
        if sha256(nodes_file)!=meta['node_manifest_sha256']:raise ValueError('Wrong source nodes')
        nodes=json.loads(nodes_file.read_text())
        prior=ROOT/nodes['source_prior']
        if sha256(prior)!=meta['prior_sha256']:raise ValueError('Changed source prior')
        source=ROOT/'data/processed/wp1_v2'/tissue/study/'prior/expression.csv'
        if sha256(source)!=meta['source_expression_sha256']:raise ValueError('Changed source expression')
        pool='normal_reference' if study=='main' else 'normal_control_reference'
        if sha256(ROOT/'manifests/wp1_v2'/tissue/(pool+'.csv'))!=meta['source_manifest_sha256']:
            raise ValueError('Changed source donors')
        if meta['target_order']!=nodes['targets'] or meta['TF_order']!=nodes['regulators']:
            raise ValueError('Checkpoint node order differs')
        state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        weights=pd.read_csv(prior,index_col=0).loc[nodes['targets'],nodes['regulators']].to_numpy()
        if not torch.equal(state['reference_prior'],torch.as_tensor(weights,dtype=state['reference_prior'].dtype)):
            raise ValueError('Checkpoint stores different prior weights')
        if 'attention' in state or not torch.isfinite(state['decoder_weight']).all():
            raise ValueError('Expected finite free-encoder model with masked decoder')
        if not torch.equal(state['support'],(state['reference_prior'].abs()>nodes['support_tolerance']).to(state['support'].dtype)):
            raise ValueError('Wrong reference support mask')
        records[key]={'directory':directory,'source_config':str(source_cfg.relative_to(ROOT)),
                      'artifact_hashes':{name:sha256(folder/name) for name in ['model.pt','started.json','success.json']},
                      'training_code_sha256':meta['code_sha256'],
                      'source_patients':meta['patients']}
    index={'reference_training':cfg['reference_training'],'node_index_sha256':sha256(ROOT/cfg['node_index']),
           'scope': ('normal-reference fits using the pairs-cap priors' if 'inference_recipe' in cfg else
                     'normal-reference fits only; matching control diagnostics reused without retraining'),
           'records':records}
    json_once(ROOT/cfg['reference_checkpoint_index'],index)
    print('Registered four corrected source references; no adaptation performed.')


if __name__=='__main__':main()
