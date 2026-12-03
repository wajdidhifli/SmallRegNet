"""Explicit support, weight-change, and observed-regulator prediction metrics.

Definitions are proposed for WP1 review, not a silently approved protocol.
Matrices are target x TF; targets and TFs are disjoint, so no self edges.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _pair(a, b):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim != 2 or a.shape != b.shape or not a.size:
        raise ValueError('Nonempty, equally shaped target x TF matrices required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite network values')
    return a,b


def normalized_ap(scores, silver, support_tolerance=1e-6):
    scores,silver = _pair(scores,silver)
    labels = np.abs(silver).ravel() > support_tolerance
    prevalence = float(labels.mean())
    if prevalence in (0.,1.):
        return {'ap':None, 'ap_norm':None, 'prevalence':prevalence, 'status':'degenerate_labels'}
    ap = float(average_precision_score(labels,np.abs(scores).ravel()))
    return {'ap':ap,'ap_norm':(ap-prevalence)/(1-prevalence),
            'prevalence':prevalence,'status':'ok'}


def delta_correlation(after, prior, silver):
    after,prior = _pair(after,prior)
    silver,_ = _pair(silver,prior)
    # Fixed full edge universe, signed changes, same reference on both sides.
    a,b = (after-prior).ravel(),(silver-prior).ravel()
    if np.std(a) == 0 or np.std(b) == 0:
        return {'r_delta':None,'status':'constant_delta'}
    return {'r_delta':float(np.corrcoef(a,b)[0,1]),'status':'ok'}


def prediction_nmse(regulators, targets, weights, reference_target_variance):
    r,x,w,v = map(lambda a:np.asarray(a,dtype=float),
                  [regulators,targets,weights,reference_target_variance])
    if r.ndim != 2 or x.ndim != 2 or w.shape != (x.shape[1],r.shape[1]) or r.shape[0] != x.shape[0]:
        raise ValueError('Expected sample x feature expression, target x TF weights')
    if v.shape != (x.shape[1],) or np.any(v <= 0) or any(not np.isfinite(a).all() for a in [r,x,w,v]):
        raise ValueError('Finite expression/weights and positive source variances required')
    return float(np.mean((x-r@w.T)**2/v))

def edge_ranking_summary(weights, labels, k):
    """Global AP, AUROC and expected precision under uniform tie resolution at K."""
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.abs(np.asarray(weights)).ravel()
    if scores.shape != labels.shape or not 0 < k <= scores.size:
        raise ValueError('Expected aligned edge scores and an attainable edge budget')
    cut = np.partition(scores, len(scores)-k)[-k]
    above, tied = scores > cut, scores == cut
    precision = (labels[above].sum() + (k-above.sum())*labels[tied].mean())/k
    defined = labels.any() and not labels.all()
    return dict(ap=float(average_precision_score(labels, scores)) if defined else None,
                auroc=float(roc_auc_score(labels, scores)) if defined else None,
                precision_k=float(precision), prevalence=float(labels.mean()), k=k)
