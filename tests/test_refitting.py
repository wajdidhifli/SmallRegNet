import numpy as np
import pytest
import smallregnet.refitting as module


def test_each_final_method_uses_its_selected_strength(monkeypatch):
    def controls(*args,**kw):
        return {m:{'strength':kw['strength_scale']} for m in ['SMALLREGNET','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER']}
    monkeypatch.setattr(module,'internal_controls',controls)
    config={'adaptation':{'frozen_future_strength_grid':[.001,.1],'z_threshold':.5,'adaptive_gamma':.5,'allow_new_edges':True,'epsilon':1e-8},'netrex':{'future_retention_grid':[.6],'future_total_edge_grid':[1.5]}}
    selection={'adapter_strengths':{'SMALLREGNET':.001,'SIMPLE_RESIDUAL_SELECT':.1,'UNGATED_ADAPTER':.001},'netrex_setting':[.6,1.5]}
    result=module.selected_controls(None,None,None,np.ones((1,1)),config,selection)
    assert result['SMALLREGNET']['strength']==.001 and result['SIMPLE_RESIDUAL_SELECT']['strength']==.1
    selection['netrex_setting']=[.9,1.5]
    with pytest.raises(ValueError):module.selected_controls(None,None,None,np.ones((1,1)),config,selection)


def test_refit_selection_rejects_wrong_tissue_or_changed_artifact(tmp_path):
    import json
    from smallregnet.provenance import sha256
    cfg=tmp_path/'config.json';cfg.write_text('{}')
    (tmp_path/'selection.json').write_text('{}')
    (tmp_path/'success.json').write_text(json.dumps({'selection_sha256':sha256(tmp_path/'selection.json')}))
    (tmp_path/'started.json').write_text(json.dumps({'config_sha256':sha256(cfg),'job':{'tissue':'BRCA','study':'main','seed':1001,'N':35}}))
    assert module.verified_selection(tmp_path,cfg,'BRCA','main')=={}
    with pytest.raises(ValueError):module.verified_selection(tmp_path,cfg,'LUAD','main')
    (tmp_path/'selection.json').write_text('{"changed":true}')
    with pytest.raises(ValueError):module.verified_selection(tmp_path,cfg,'BRCA','main')
