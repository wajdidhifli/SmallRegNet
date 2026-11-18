"""Non-oracle A-only validation primitives; never access silver/E data."""
import numpy as np
from scipy.linalg import solve


def patient_folds(patient_ids, sex, *, folds, seed):
    """Patient-disjoint folds with each sex stratum spread across folds."""
    ids, sex = np.asarray(patient_ids), np.asarray(sex)
    if (ids.ndim != 1 or sex.shape != ids.shape or len(set(ids)) != len(ids)
            or folds < 2 or folds > len(ids)):
        raise ValueError('Unique patients, matched sex labels and feasible folds required')
    rng = np.random.default_rng(seed)
    labels = np.full(len(ids), -1, dtype=int)
    offset = 0
    for group in sorted(set(sex)):
        indices = np.flatnonzero(sex == group)
        # Sort by patient ID before shuffling, independent of input row order.
        indices = indices[np.argsort(ids[indices])]
        indices = rng.permutation(indices)
        labels[indices] = (np.arange(len(indices))+offset) % folds
        offset = (offset+len(indices)) % folds
    return [(np.flatnonzero(labels != k), np.flatnonzero(labels == k)) for k in range(folds)]


def hidden_gene_indices(target_ids, *, fraction, seed):
    ids = np.asarray(target_ids)
    if ids.ndim != 1 or len(ids) < 2 or len(set(ids)) != len(ids) or not 0 < fraction < 1:
        raise ValueError('Unique source target IDs and a fraction strictly between 0 and 1 required')
    count = max(1, min(len(ids)-1, int(np.floor(fraction*len(ids)))))
    chosen = np.random.default_rng(seed).permutation(np.argsort(ids))[:count]
    return np.sort(chosen)


def netrex_masked_prediction(weights, visible_expression, visible_indices, *, mu=1., activity_bound=1.):
    """Predict hidden targets without their expression entering scaling/activities.

    weights: fixed TRAINING-fit native NetREX S, target x TF, not consensus ranks.
    visible_expression: validation patients x VISIBLE target genes only.
    Native per-patient min/max scaling is estimated on visible genes only.
    Activities use the native ridge/clipping rule applied to the visible rows;
    predictions are inverse-transformed to the common source-standardized scale.
    This is an internal validation extension, not a native consensus E endpoint.
    """
    w, x = np.asarray(weights, dtype=float), np.asarray(visible_expression, dtype=float)
    idx = np.asarray(visible_indices)
    if (w.ndim != 2 or x.ndim != 2 or not w.size or not x.size
            or idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer)
            or len(set(idx)) != len(idx) or x.shape[1] != len(idx)
            or len(idx) >= len(w) or (idx < 0).any() or (idx >= len(w)).any()
            or not np.isfinite(w).all() or not np.isfinite(x).all()):
        raise ValueError('Finite training weights and uniquely indexed visible validation genes required')
    if not np.isfinite([mu, activity_bound]).all() or mu <= 0 or activity_bound <= 0:
        raise ValueError('Positive native activity penalty and bound required')
    minimum = x.min(axis=1, keepdims=True)
    width = x.max(axis=1, keepdims=True)-minimum
    if (width <= 0).any():
        raise ValueError('Visible validation expression has zero per-patient range')
    scaled = ((x-minimum)/width).T
    design = w[idx]
    activities = solve(design.T@design+mu*np.eye(w.shape[1]), design.T@scaled, assume_a='pos')
    activities = np.clip(activities, -activity_bound, activity_bound)
    return (w@activities).T*width+minimum
