import numpy as np
import torch
from smallregnet.reference_models import ReferenceVAE
from smallregnet.tuning import tune_draw


def test_fold_local_paired_tuning_excludes_hidden_validation_targets():
    rng=np.random.default_rng(17)
    r=rng.normal(size=(9,2));x=rng.normal(size=(9,5));w=np.ones((5,2))*.1
    ids=np.array([f'p{i}' for i in range(9)]);genes=np.array([f'g{i}' for i in range(5)])
    model=ReferenceVAE(torch.tensor(w,dtype=torch.float64),prior_std=.3,observation_std=.1)
    config={'adaptation':{'frozen_future_strength_grid':[.1,1.],'z_threshold':.5,
                         'adaptive_gamma':.5,'allow_new_edges':True,'epsilon':1e-8},
            'netrex':{'future_retention_grid':[.6,.9],'future_total_edge_grid':[1.2]}}
    seen=[]
    def native(training,prior,**kw):
        visible=kw['validation_visible'];indices=kw['visible_indices']
        assert not set(training.columns)&set(visible.index)
        assert len(indices)<len(genes)
        np.testing.assert_array_equal(visible.columns,genes[indices])
        rows=[list(ids).index(i) for i in visible.index]
        np.testing.assert_array_equal(visible.to_numpy(),x[np.ix_(rows,indices)])
        seen.append((kw['fold'],kw['candidate']))
        # Deterministic stand-in: exercise budget, selection and labels, no solver claim.
        return {'validation_prediction':np.zeros((len(visible),len(genes)))}
    result=tune_draw(model,r,x,w,ids,['Female']*6+['Male']*3,genes,["r0","r1"],config=config,netrex_fit=native)
    assert len(seen)==6 and result['selected_indices']['NETREX2018']==0
    assert all(len(v)==2 for v in result['validation_mse'].values())
    assert sum(len(v['validation_patients']) for v in result['folds'])==9
