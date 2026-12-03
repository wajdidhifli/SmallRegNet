"""Resolve immutable reference fits by actual training recipe and source nodes."""
import json
from pathlib import Path
from .provenance import sha256


def registered_reference(root, config, key):
    root=Path(root)
    index=json.loads((root/config['reference_checkpoint_index']).read_text())
    if index['reference_training'] != config['reference_training']:
        raise ValueError('Registered training recipe differs from the pilot')
    if sha256(root/config['node_index']) != index['node_index_sha256']:
        raise ValueError('Registered node universe changed')
    record=index['records'][key]
    folder=root/record['directory']
    for name,digest in record['artifact_hashes'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Changed registered reference artifact: {name}')
    started=json.loads((folder/'started.json').read_text())
    if started['settings'] != config['reference_training']:
        raise ValueError('Checkpoint actual training recipe differs')
    if sha256(root/record['source_config']) != started['config_sha256']:
        raise ValueError('Original checkpoint source configuration changed')
    tissue,study=key.split('/')
    nodes=(root/config['node_index']).parent/tissue/study/'nodes.json' if 'inference_recipe' in config else root/'manifests/adaptation_v1'/tissue/study/'nodes.json'
    if sha256(nodes) != started['node_manifest_sha256']:
        raise ValueError('Checkpoint belongs to different source nodes')
    success=json.loads((folder/'success.json').read_text())
    for name,digest in success['output_hashes'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Changed raw reference output: {name}')
    return folder
