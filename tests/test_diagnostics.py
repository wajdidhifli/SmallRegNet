import numpy as np
import pytest
from smallregnet.diagnostics import agreement


def test_identical_and_sign_reversed_networks_have_distinct_support_and_weight_agreement():
    x=np.array([[1.,0.,0.],[-2.,0.,3.]])
    same=agreement(x,x)
    assert same['symmetric_ap_norm']==pytest.approx(1.)
    assert same['support_jaccard']==1.
    assert same['signed_weight_r_union']==pytest.approx(1.)
    reversed_sign=agreement(x,-x)
    assert reversed_sign['symmetric_ap_norm']==pytest.approx(1.)
    assert reversed_sign['signed_weight_r_union']==pytest.approx(-1.)


def test_empty_support_and_orientation_mismatch_are_not_reported_as_success():
    empty=agreement(np.zeros((2,3)),np.zeros((2,3)))
    assert empty['symmetric_ap_norm'] is None
    assert empty['support_jaccard'] is None
    assert empty['signed_weight_r_full'] is None
    with pytest.raises(ValueError):agreement(np.zeros((2,3)),np.zeros((3,2)))
