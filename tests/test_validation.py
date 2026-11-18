import numpy as np
import pytest
from smallregnet.validation import patient_folds, hidden_gene_indices, netrex_masked_prediction


def test_patient_folds_are_disjoint_stratified_and_order_independent():
    ids = np.array([f'p{i:02}' for i in range(11)])
    sex = np.array(['Female']*7+['Male']*4)
    folds = patient_folds(ids, sex, folds=3, seed=41)
    observed = []
    for train, validation in folds:
        assert not set(ids[train]) & set(ids[validation])
        observed.extend(ids[validation])
        assert 2 <= (sex[validation] == 'Female').sum() <= 3
    assert sorted(observed) == sorted(ids)
    reverse = patient_folds(ids[::-1], sex[::-1], folds=3, seed=41)
    for (_, a), (_, b) in zip(folds, reverse):
        assert set(ids[a]) == set(ids[::-1][b])


def test_hidden_genes_depend_on_source_ids_and_have_visible_complement():
    ids = np.array(['g3', 'g1', 'g2', 'g0'])
    a = hidden_gene_indices(ids, fraction=.25, seed=41)
    b = hidden_gene_indices(ids[::-1], fraction=.25, seed=41)
    assert set(ids[a]) == set(ids[::-1][b])
    assert len(a) == 1


def test_netrex_validation_uses_only_visible_scaling_and_native_ridge():
    weights = np.array([[1., 0.], [0., 1.], [1., 1.]])
    visible = np.array([[10., 20.], [5., 9.]])
    predicted = netrex_masked_prediction(weights, visible, np.array([0, 1]))
    np.testing.assert_allclose(predicted[:, 2], [15., 7.])
    # The prediction is in the original source-standardized expression units.
    np.testing.assert_allclose(predicted[:, 0], [10., 5.])
    with pytest.raises(ValueError, match='zero'):
        netrex_masked_prediction(weights, visible*0, np.array([0, 1]))
    with pytest.raises(ValueError):
        netrex_masked_prediction(weights, visible, np.array([0, 0]))
