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


def solve_anchored_weights(
    regulators,
    targets,
    prior,
    strength,
    *,
    selected=None,
    intercept=True,
    adaptive_gamma=0.5,
    epsilon=1e-8,
    support_tolerance=1e-6,
    allow_new_edges=True,
    target_count=None,
    batch_size=64,
):
    """Solve the manuscript prior-anchored quadratic objective with optional intercept.

    Minimizes over target-specific changes delta_i = W_i - W0_i (and optional
    unpenalized intercept alpha_i):

        ||e_i - alpha_i * 1_N - R delta_i||_2^2 / (N * g) + (mu_i / 2) * delta_i^T D_i delta_i

    where e_i = X[:, i] - R @ W0[i] and D_i = diag(1 / (|W0[i, j]|**gamma + epsilon))
    when gamma > 0 (or identity when gamma == 0).

    Uses the exact patient-space Woodbury identity solved in batches of target genes
    matching the validated manuscript implementation. Returns ``(weights, intercepts)``.
    """
    r, x, w0 = [np.asarray(a, dtype=float) for a in (regulators, targets, prior)]
    if (
        r.ndim != 2
        or x.ndim != 2
        or w0.ndim != 2
        or not r.size
        or not x.size
        or r.shape[0] != x.shape[0]
        or w0.shape != (x.shape[1], r.shape[1])
    ):
        raise ValueError('Expected sample x TF/target inputs and target x TF prior')
    if any(not np.isfinite(a).all() for a in (r, x, w0)):
        raise ValueError('Finite expression and prior required')
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError('Explicit boolean intercept flag required')
    if not isinstance(allow_new_edges, (bool, np.bool_)):
        raise ValueError('Explicit boolean edge-addition mode required')
    if (
        not np.isfinite([support_tolerance, adaptive_gamma, epsilon]).all()
        or support_tolerance < 0
        or adaptive_gamma < 0
        or epsilon <= 0
    ):
        raise ValueError('Invalid support/anchor parameters')
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError('Positive integer batch_size required')
    denom_g = x.shape[1] if target_count is None else target_count
    if isinstance(denom_g, bool) or not isinstance(denom_g, (int, np.integer)) or denom_g <= 0:
        raise ValueError('Positive integer target_count required')

    if selected is None:
        chosen_mask = np.ones(len(w0), dtype=bool)
    else:
        chosen_mask = np.asarray(selected)
        if chosen_mask.dtype != bool or chosen_mask.shape != (len(w0),):
            raise ValueError('Explicit boolean target selection required')

    mu = np.broadcast_to(np.asarray(strength, dtype=float), (len(w0),))
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError('Positive finite anchor strengths required')

    weights = w0.copy()
    if intercept:
        r_mean = r.mean(axis=0)
        y_mean = x.mean(axis=0)
        intercepts = y_mean - r_mean @ w0.T
    else:
        r_mean = None
        y_mean = None
        intercepts = np.zeros(len(w0), dtype=float)

    chosen = np.flatnonzero(chosen_mask)
    if not chosen.size:
        return weights, intercepts

    sub_r = r - r_mean if intercept else r
    sub_y = x[:, chosen] - y_mean[chosen] if intercept else x[:, chosen]
    sub_prior = w0[chosen]
    sub_mu = mu[chosen]
    scale = 2.0 / (len(sub_y) * int(denom_g))

    if allow_new_edges:
        denominator = (
            np.abs(sub_prior) ** adaptive_gamma + epsilon
            if adaptive_gamma > 0
            else np.ones_like(sub_prior, dtype=float)
        )
        inverse_penalty = denominator / sub_mu[:, None]
        residual = sub_y - sub_r @ sub_prior.T
        updated = sub_prior.copy()
        identity = np.eye(len(sub_r))
        for start in range(0, len(sub_prior), batch_size):
            rows = slice(start, start + batch_size)
            gain = inverse_penalty[rows, :, None] * sub_r.T
            lhs = identity + scale * (sub_r @ gain)
            solved = np.linalg.solve(lhs, residual.T[rows, :, None])
            updated[rows] += (scale * (gain @ solved)).squeeze(-1)
        weights[chosen] = updated
    else:
        for idx, j in enumerate(chosen):
            active = np.abs(w0[j]) > support_tolerance
            if not active.any():
                continue
            design = sub_r[:, active]
            diagonal = (
                1.0 / (np.abs(w0[j, active]) ** adaptive_gamma + epsilon)
                if adaptive_gamma > 0
                else np.ones(active.sum(), dtype=float)
            )
            penalty = sub_mu[idx] * diagonal
            residual = sub_y[:, idx] - sub_r @ w0[j]
            if design.shape[0] < design.shape[1]:
                inv_design = design.T / penalty[:, None]
                lhs = np.eye(len(design)) + scale * (design @ inv_design)
                delta = scale * inv_design @ solve(lhs, residual, assume_a='pos')
            else:
                lhs = scale * (design.T @ design) + np.diag(penalty)
                delta = solve(lhs, scale * (design.T @ residual), assume_a='pos')
            weights[j, active] += delta

    if intercept:
        intercepts[chosen] = y_mean[chosen] - r_mean @ weights[chosen].T
    return weights, intercepts
