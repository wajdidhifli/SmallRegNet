"""Small, deterministic adaptation primitives; no experiment runs on import.

This implements the audited quadratic anchored-regression branch, not VAE
training or a claim of equivalence to every legacy estimator. Weights are T x R.
"""
import numpy as np
from scipy.linalg import solve


def select_genes(scores, *, z_threshold):
    """Population-Z gate on log1p nonnegative scores; a null gate abstains."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Finite nonnegative gene scores required')
    if not np.isfinite(z_threshold):
        raise ValueError('Finite explicit threshold required')
    transformed = np.log1p(scores)
    if not len(scores) or transformed.std() == 0:
        return np.zeros(len(scores), dtype=bool)
    return (transformed-transformed.mean())/transformed.std() > z_threshold


def anchored_l2(regulators, targets, prior, selected, *, strength, allow_new_edges,
                support_tolerance=1e-6, adaptive_gamma=0., epsilon=1e-8):
    """Solve mean((X-R@W.T)**2) + sum(mu*D*(W-W0)**2)/2.

    D=1/(abs(W0)**gamma+epsilon) for gamma>0, otherwise D=1.
    Strength is a positive scalar or one positive value per target. No intercept
    is fitted: inputs must already use the frozen source preprocessing. The
    full-target MSE denominator preserves the audited loss's scaling even when
    only a subset of genes adapts. Off mode freezes prior-absent entries at their
    exact original values, including tiny coefficients below the support threshold.
    """
    r, x, w0 = [np.asarray(a, dtype=float) for a in (regulators, targets, prior)]
    chosen = np.asarray(selected)
    if (r.ndim != 2 or x.ndim != 2 or w0.ndim != 2 or not r.size or not x.size
            or r.shape[0] != x.shape[0] or w0.shape != (x.shape[1], r.shape[1])):
        raise ValueError('Expected sample x TF/target inputs and target x TF prior')
    if any(not np.isfinite(a).all() for a in (r, x, w0)):
        raise ValueError('Finite expression and prior required')
    if chosen.dtype != bool or chosen.shape != (len(w0),):
        raise ValueError('Explicit boolean target selection required')
    if not isinstance(allow_new_edges, (bool, np.bool_)):
        raise ValueError('Explicit boolean edge-addition mode required')
    if (not np.isfinite([support_tolerance, adaptive_gamma, epsilon]).all()
            or support_tolerance < 0 or adaptive_gamma < 0 or epsilon <= 0):
        raise ValueError('Invalid support/anchor parameters')
    mu = np.broadcast_to(np.asarray(strength, dtype=float), (len(w0),))
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError('Positive finite anchor strengths required')
    after = w0.copy()
    scale = 2./x.size
    for j in np.flatnonzero(chosen):
        active = np.ones(r.shape[1], dtype=bool) if allow_new_edges else abs(w0[j]) > support_tolerance
        if not active.any():
            continue
        design = r[:, active]
        diagonal = (1./(abs(w0[j, active])**adaptive_gamma+epsilon)
                    if adaptive_gamma > 0 else np.ones(active.sum()))
        penalty = mu[j]*diagonal
        # Solve for delta, retaining the prediction from all frozen prior entries.
        residual = x[:, j]-r@w0[j]
        if design.shape[0] < design.shape[1]:
            # Exact Woodbury identity: solve in patient space when N << TFs.
            # Avoid a TF x TF factorization for every selected target.
            inverse_penalty_design = design.T/penalty[:, None]
            lhs = np.eye(len(design))+scale*(design@inverse_penalty_design)
            delta = scale*inverse_penalty_design@solve(lhs, residual, assume_a='pos')
        else:
            lhs = scale*(design.T@design)+np.diag(penalty)
            delta = solve(lhs, scale*(design.T@residual), assume_a='pos')
        after[j, active] += delta
    return after
