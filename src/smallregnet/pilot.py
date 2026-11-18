"""Fixed-preset internal controls; no silver labels or held-out patients accepted."""
import numpy as np
import torch
from .reference_models import full_predictive_gene_scores
from .adaptation import anchored_l2, select_genes


def internal_controls(model, regulators, targets, prior, *, z_threshold,
                      strength_scale, adaptive_gamma, allow_new_edges, epsilon=1e-8):
    r, x, w0 = [np.asarray(a, dtype=float) for a in (regulators, targets, prior)]
    if not np.isfinite([strength_scale, epsilon]).all() or strength_scale <= 0 or epsilon <= 0:
        raise ValueError('Positive anchor scale and epsilon required')
    source = model.reference_prior
    rt = torch.as_tensor(r, dtype=source.dtype, device=source.device)
    xt = torch.as_tensor(x, dtype=source.dtype, device=source.device)
    vae_scores = full_predictive_gene_scores(model, rt, xt).cpu().numpy()
    # VAE-free control: raw prior MSE in frozen source-standardized gene units.
    # Do not give it the trained VAE's decoder/observation/predictive variances.
    simple_scores = ((x-r@w0.T)**2).mean(axis=0)
    results = {'PRIOR': {'weights': w0.copy()}}
    for name, scores, selected in [
            ('SMALLREGNET', vae_scores, select_genes(vae_scores, z_threshold=z_threshold)),
            ('SIMPLE_RESIDUAL_SELECT', simple_scores, select_genes(simple_scores, z_threshold=z_threshold)),
            ('UNGATED_ADAPTER', vae_scores, np.ones(len(w0), dtype=bool))]:
        strengths = strength_scale/(np.log1p(scores)+epsilon)
        weights = anchored_l2(r, x, w0, selected, strength=strengths,
                              adaptive_gamma=adaptive_gamma, allow_new_edges=allow_new_edges,
                              epsilon=epsilon)
        results[name] = {'weights': weights, 'scores': scores, 'selected': selected,
                         'strengths': strengths}
    return results
