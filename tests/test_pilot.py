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
