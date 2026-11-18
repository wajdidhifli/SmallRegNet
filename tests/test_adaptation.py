import numpy as np
import pandas as pd
import pytest
from smallregnet.adaptation import anchored_l2, select_genes
from smallregnet.node_universe import reference_nodes, project_nodes


def test_null_gate_and_unselected_rows_are_exactly_unchanged():
    r = np.eye(2)
    w = np.array([[.1234567890123, 0.], [0., 2.]])
    chosen = select_genes([0., 0.], z_threshold=.5)
    assert not chosen.any()
    after = anchored_l2(r, r*4, w, chosen, strength=.1, allow_new_edges=True)
    np.testing.assert_array_equal(after, w)
    chosen[0] = True
    after = anchored_l2(r, r*4, w, chosen, strength=.1, allow_new_edges=True)
    np.testing.assert_array_equal(after[1], w[1])


@pytest.mark.parametrize('allow', [False, True])
def test_addition_switch_and_closed_form_ridge(allow):
    r = np.eye(2)
    x = np.array([[2.], [3.]])
    w = np.array([[1., 0.]])
    after = anchored_l2(r, x, w, np.array([True]), strength=2., allow_new_edges=allow)
    # 2/n residual Hessian is identity. Delta=(X-W0)/3.
    np.testing.assert_allclose(after, [[4/3, 1. if allow else 0.]], rtol=1e-14)
    np.testing.assert_array_equal(w, [[1., 0.]])


def test_rank_deficient_tiny_sample_and_anchor_stationarity():
    r = np.array([[1., 1., 1.], [2., 2., 2.]])
    x = np.array([[4.], [8.]])
    w = np.array([[1., 0., .5]])
    after = anchored_l2(r, x, w, np.array([True]), strength=.3,
                        allow_new_edges=True, adaptive_gamma=.5)
    gradient = 2/x.size*((r@after.T-x).T@r)+.3*(after-w)/(abs(w)**.5+1e-8)
    np.testing.assert_allclose(gradient, 0., atol=1e-12)


def test_closed_support_freezes_subthreshold_coefficients_exactly():
    w = np.array([[1., 1e-9]])
    after = anchored_l2(np.eye(2), np.ones((2, 1)), w, np.array([True]),
                        strength=1., allow_new_edges=False)
    assert after[0, 1] == w[0, 1]


def test_node_selection_is_prior_only_and_projection_keeps_order():
    w = pd.DataFrame([[0., 1., 0.], [0., 0., 0.], [2., 0., 0.]],
                     index=['g2', 'g0', 'g1'], columns=['r2', 'r1', 'r0'])
    nodes = reference_nodes(w)
    assert nodes['targets'] == ['g2', 'g1'] and nodes['regulators'] == ['r2', 'r1']
    silver = w.iloc[::-1, ::-1]+9
    projected = project_nodes(silver, nodes)
    assert projected.index.tolist() == nodes['targets']
    assert projected.columns.tolist() == nodes['regulators']
    with pytest.raises(ValueError):
        project_nodes(silver.drop(index='g1'), nodes)
    with pytest.raises(ValueError):
        reference_nodes(w*0)


def test_explicit_options_and_finite_inputs_required():
    args = (np.eye(2), np.ones((2, 1)), np.ones((1, 2)), np.array([True]))
    with pytest.raises(ValueError):
        anchored_l2(*args, strength=0., allow_new_edges=True)
    with pytest.raises(ValueError):
        anchored_l2(*args, strength=1., allow_new_edges='yes')
    with pytest.raises(ValueError):
        select_genes([float('nan')], z_threshold=.5)


def test_small_patient_space_solution_matches_full_regulator_space_solution():
    rng = np.random.default_rng(431)
    r = rng.normal(size=(5, 17))
    x = rng.normal(size=(5, 3))
    prior = rng.normal(size=(3, 17))
    mu = np.array([.01, .1, 1.])
    actual = anchored_l2(r, x, prior, np.ones(3, dtype=bool), strength=mu,
                         adaptive_gamma=.5, allow_new_edges=True)
    for j in range(3):
        penalty = mu[j]/(abs(prior[j])**.5+1e-8)
        scale = 2/x.size
        expected = prior[j]+np.linalg.solve(scale*r.T@r+np.diag(penalty),
                                            scale*r.T@(x[:, j]-r@prior[j]))
        np.testing.assert_allclose(actual[j], expected, rtol=1e-11, atol=1e-12)
