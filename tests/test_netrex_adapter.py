from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from smallregnet.netrex import load_adapter,rank_scores


def test_rank_conversion_preserves_native_order_and_unpredicted_edges():
    assert rank_scores([[1,2,0]]).tolist()==[[1.,.5,0.]]
    with pytest.raises(ValueError): rank_scores([[float('nan')]])


def test_upstream_io_adapter_on_fabricated_inputs(tmp_path):
    upstream=Path(__file__).resolve().parents[1]/'external/netrex/NetREX.py'
    if not upstream.exists(): pytest.skip('Optional pinned upstream snapshot not downloaded')
    adapter=load_adapter(upstream)
    rng=np.random.default_rng(11)
    expression=pd.DataFrame(rng.uniform(.1,3.,size=(8,10)),index=[f'g{i}' for i in range(8)])
    prior=pd.DataFrame(np.array([[1,0],[0,1],[1,1],[1,0],[0,1],[1,1],[1,0],[0,1]]),index=expression.index,columns=['tf1','tf2'])
    e,p=tmp_path/'expr.tsv',tmp_path/'prior.tsv'
    expression.to_csv(e,sep='\t',header=False)
    prior.to_csv(p,sep='\t')
    model=adapter(e,p,IterNum=3)
    expected=(expression.to_numpy()-expression.to_numpy().min(axis=0))/np.ptp(expression.to_numpy(),axis=0)
    np.testing.assert_allclose(model.ExpMat,expected)
    assert model.S.shape==(8,2) and model.A.shape==(2,10)
    # Fabricated data smoke test only: verify current runtime executes native solver.
    model.NumEdge_Keep(.75)
    model.NumEdge_Total(1.2)
    model.NetREX_EdgeControl()
    assert np.isfinite(model.S).all() and np.isfinite(model.A).all()


def test_unreviewed_source_is_rejected(tmp_path):
    path=tmp_path/'wrong.py'
    path.write_text('raise RuntimeError("must not execute")')
    with pytest.raises(ValueError,match='reviewed'): load_adapter(path)
