import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from smallregnet.reference_models import ReferenceVAE
from smallregnet.pilot import internal_controls


def test_internal_controls_share_anchor_preserve_abstention_and_reference():
    prior = np.array([[1.,0.],[0.,1.],[1.,1.]])
    model = ReferenceVAE(torch.tensor(prior,dtype=torch.float64),prior_std=.3,observation_std=.1)
    rng = np.random.default_rng(17)
    r, x = rng.normal(size=(7,2)), rng.normal(size=(7,3))
    before = {k:v.clone() for k,v in model.state_dict().items()}
    result = internal_controls(model,r,x,prior,z_threshold=100.,strength_scale=.1,
                               adaptive_gamma=.5,allow_new_edges=True)
    assert set(result) == {'PRIOR','SMALLREGNET','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER'}
    for method in ['PRIOR','SMALLREGNET','SIMPLE_RESIDUAL_SELECT']:
        np.testing.assert_array_equal(result[method]['weights'],prior)
    assert result['UNGATED_ADAPTER']['selected'].all()
    assert not np.array_equal(result['UNGATED_ADAPTER']['weights'],prior)
    for name,v in model.state_dict().items():
        torch.testing.assert_close(v,before[name],rtol=0,atol=0)


def test_execution_runner_refuses_to_fit_before_protocol_approval(tmp_path):
    path = Path(__file__).resolve().parents[1]/'scripts/run_n35_execution_check.py'
    import sys
    sys.path.insert(0,str(path.parent))
    spec = importlib.util.spec_from_file_location('execution_runner',path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with pytest.raises(ValueError,match='approval'):
        module.require_approval(None,tmp_path/'config.json')


def test_primary_pipeline_uses_predictive_scores_and_keeps_simple_control_vae_free():
    from smallregnet.reference_models import full_predictive_gene_scores
    prior = np.array([[1.,0.],[0.,1.],[1.,1.]])
    m = ReferenceVAE(torch.tensor(prior,dtype=torch.float64),prior_std=.3,observation_std=.1)
    rng = np.random.default_rng(23)
    r,x = rng.normal(size=(7,2)),rng.normal(size=(7,3))
    options = dict(z_threshold=.5,strength_scale=.1,adaptive_gamma=.5,allow_new_edges=True)
    a = internal_controls(m,r,x,prior,**options)
    expected = full_predictive_gene_scores(m,torch.tensor(r),torch.tensor(x)).numpy()
    np.testing.assert_allclose(a['SMALLREGNET']['scores'],expected)
    np.testing.assert_array_equal(a['UNGATED_ADAPTER']['scores'],a['SMALLREGNET']['scores'])
    np.testing.assert_allclose(a['SIMPLE_RESIDUAL_SELECT']['scores'],((x-r@prior.T)**2).mean(0))
    with torch.no_grad():
        m.decoder_weight.mul_(2)
        m.log_observation_variance.add_(1)
    b = internal_controls(m,r,x,prior,**options)
    assert not np.array_equal(a['SMALLREGNET']['scores'],b['SMALLREGNET']['scores'])
    for field in ['scores','selected','strengths','weights']:
        np.testing.assert_array_equal(a['SIMPLE_RESIDUAL_SELECT'][field],b['SIMPLE_RESIDUAL_SELECT'][field])


def test_scoring_amendment_reuses_only_identical_frozen_training_recipe(tmp_path):
    import json
    import sys
    from smallregnet.provenance import sha256
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'scripts'))
    from run_n35_execution_check import verify_reference_recipe
    original = tmp_path/'source.json'
    recipe = {'encoder_mode':'masked','prior_std':.3,'steps':10000}
    original.write_text(json.dumps({'reference_training':recipe}))
    digest = sha256(original)
    config = {'reference_training':dict(recipe),
              'reference_checkpoint_training_config':{'path':'source.json','sha256':digest}}
    started = {'settings':dict(recipe),'config_sha256':digest,'node_manifest_sha256':'nodes'}
    verify_reference_recipe(config,started,'nodes',tmp_path)
    config['reference_training']['encoder_mode'] = 'free'
    with pytest.raises(ValueError,match='recipe'):
        verify_reference_recipe(config,started,'nodes',tmp_path)


def test_smoke_authorization_cannot_launch_native_tuning(tmp_path):
    import json,sys
    from smallregnet.provenance import sha256
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts'))
    from run_n35_execution_check import require_approval
    cfg=tmp_path/'config.json';cfg.write_text('{}')
    approval=tmp_path/'approval.json'
    approval.write_text(json.dumps({'status':'PI_approved','scope':'N35_internal_controls_smoke','config_sha256':sha256(cfg)}))
    require_approval(approval,cfg,'N35_internal_controls_smoke')
    with pytest.raises(ValueError,match='Approval'):
        require_approval(approval,cfg,'N35_A_only_tuning')
