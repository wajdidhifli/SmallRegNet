import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_trial_changes_only_the_three_requested_parameters(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('configuration_trial',ROOT/'scripts/try_inference_configuration.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline={'min_coreg_support':.1,'max_coreg':2,'n_jobs':4,'n_grn':100,'min_gene_support':.1}
    trial={'target_count':25,'pyhlicorn':{'min_coreg_support':.2,'max_coreg':3,'n_jobs':8}}
    result=module.trial_parameters(baseline,trial)
    assert result['n_grn']==100 and result['min_gene_support']==.1
    assert baseline['min_coreg_support']==.1
    with pytest.raises(ValueError):module.trial_parameters(baseline,{**trial,'target_count':2000})
