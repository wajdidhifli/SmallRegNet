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


def test_native_candidate_bootstrap_validation_and_immutable_attempt(tmp_path):
    from smallregnet.netrex import fit_candidate
    upstream = Path(__file__).resolve().parents[1]/'external/netrex/NetREX.py'
    if not upstream.exists():
        pytest.skip('Optional pinned native source unavailable')
    rng = np.random.default_rng(12)
    genes = [f'g{i}' for i in range(8)]
    expression = pd.DataFrame(rng.uniform(.1, 3., (8, 10)), index=genes,
                              columns=[f'train{i}' for i in range(10)])
    prior = pd.DataFrame([[1,0],[0,1]]*4, index=genes, columns=['r0','r1'])
    visible = pd.DataFrame(rng.uniform(.1, 3., (2, 4)), index=['val0','val1'], columns=genes[:4])
    options = dict(upstream_path=upstream, workdir=tmp_path/'native', retention=.75,
                   total_edge_ratio=1.2, iterations=3, seed=17,
                   validation_visible=visible, visible_indices=np.arange(4))
    state = np.random.get_state()
    result = fit_candidate(expression, prior, **options)
    assert result['ranks'].shape == (8,2)
    assert result['validation_prediction'].shape == (2,8)
    assert np.isfinite(result['validation_prediction']).all()
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    assert (tmp_path/'native/success.json').exists()
    assert len(list((tmp_path/'native').glob('validation_prediction_bootstrap_*.csv'))) == 2
    with pytest.raises(FileExistsError):
        fit_candidate(expression, prior, **options)
