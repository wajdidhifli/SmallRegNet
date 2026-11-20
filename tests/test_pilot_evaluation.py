import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_evaluation_rejects_silent_node_reordering_and_nonfinite_weights(tmp_path):
    path=Path(__file__).resolve().parents[1]/'scripts/evaluate_n35_pilot.py'
    spec=importlib.util.spec_from_file_location('pilot_evaluation',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    nodes={'targets':['g1','g2'],'regulators':['r1']}
    file=tmp_path/'weights.csv'
    pd.DataFrame([[1.],[2.]],index=['g1','g2'],columns=['r1']).to_csv(file)
    np.testing.assert_array_equal(module.checked_weights(file,nodes),[[1.],[2.]])
    pd.DataFrame([[2.],[1.]],index=['g2','g1'],columns=['r1']).to_csv(file)
    with pytest.raises(ValueError,match='order'):module.checked_weights(file,nodes)
    pd.DataFrame([[np.inf],[1.]],index=['g1','g2'],columns=['r1']).to_csv(file)
    with pytest.raises(ValueError,match='Nonfinite'):module.checked_weights(file,nodes)
