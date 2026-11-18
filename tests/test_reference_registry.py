import json
from pathlib import Path
import pytest
from smallregnet.provenance import sha256
from smallregnet.reference_registry import registered_reference


def fixture(root):
    folder=root/'outputs/reference';folder.mkdir(parents=True)
    nodes=root/'manifests/adaptation_v1/BRCA/main/nodes.json';nodes.parent.mkdir(parents=True)
    nodes.write_text('{}')
    node_index=root/'node_index.json';node_index.write_text('{}')
    source_config=root/'source_config.json';source_config.write_text('{}')
    recipe={'encoder_mode':'free','vae_estimator':'analytic','noise_optimizer':'profiled_mle'}
    (folder/'model.pt').write_bytes(b'opaque checkpoint bytes')
    started={'settings':recipe,'config_sha256':sha256(source_config),'node_manifest_sha256':sha256(nodes)}
    (folder/'started.json').write_text(json.dumps(started))
    (folder/'success.json').write_text(json.dumps({'output_hashes':{'model.pt':sha256(folder/'model.pt')}}))
    record={'directory':'outputs/reference','source_config':'source_config.json',
            'artifact_hashes':{p:sha256(folder/p) for p in ['model.pt','started.json','success.json']}}
    index={'reference_training':recipe,'node_index_sha256':sha256(node_index),'records':{'BRCA/main':record}}
    (root/'registry.json').write_text(json.dumps(index))
    cfg={'reference_checkpoint_index':'registry.json','node_index':'node_index.json','reference_training':dict(recipe)}
    return cfg,folder


def test_registered_reference_checks_actual_recipe_and_raw_integrity(tmp_path):
    cfg,folder=fixture(tmp_path)
    assert registered_reference(tmp_path,cfg,'BRCA/main')==folder
    (folder/'model.pt').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='artifact'):
        registered_reference(tmp_path,cfg,'BRCA/main')


def test_old_encoder_or_optimizer_cannot_satisfy_corrected_recipe(tmp_path):
    cfg,_=fixture(tmp_path)
    cfg['reference_training']['noise_optimizer']='adam'
    with pytest.raises(ValueError,match='recipe'):
        registered_reference(tmp_path,cfg,'BRCA/main')
