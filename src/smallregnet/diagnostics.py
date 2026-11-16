"""Descriptive silver-standard reliability diagnostics on a fixed edge universe."""
import numpy as np
from .metrics import normalized_ap


def _correlation(a,b):
    a,b=np.asarray(a,dtype=float).ravel(),np.asarray(b,dtype=float).ravel()
    if a.size<3 or a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])


def agreement(one,two,tolerance=1e-6):
    one,two=np.asarray(one,dtype=float),np.asarray(two,dtype=float)
    if one.ndim!=2 or one.shape!=two.shape or not np.isfinite(one).all() or not np.isfinite(two).all():
        raise ValueError('Aligned finite networks required')
    a,b=np.abs(one)>tolerance,np.abs(two)>tolerance
    union=a|b
    forward=normalized_ap(one,two,tolerance)
    reverse=normalized_ap(two,one,tolerance)
    values=[forward['ap_norm'],reverse['ap_norm']]
    return {'symmetric_ap_norm':float(np.mean(values)) if all(v is not None for v in values) else None,
            'ap_one_predicts_two':forward,'ap_two_predicts_one':reverse,
            'support_jaccard':float((a&b).sum()/union.sum()) if union.any() else None,
            'signed_weight_r_full':_correlation(one,two),
            'signed_weight_r_union':_correlation(one[union],two[union]),
            'edges_one':int(a.sum()),'edges_two':int(b.sum()),'intersection':int((a&b).sum()),
            'density_one':float(a.mean()),'density_two':float(b.mean())}
