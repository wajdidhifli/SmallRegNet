"""Source-prior-only node projection, preserving labels and their original order."""
import numpy as np
import pandas as pd


def reference_nodes(prior, *, support_tolerance=1e-6):
    if (not isinstance(prior, pd.DataFrame) or prior.empty
            or not prior.index.is_unique or not prior.columns.is_unique
            or not np.isfinite(prior.to_numpy(dtype=float)).all()):
        raise ValueError('Finite labelled prior with unique TF/target IDs required')
    if not np.isfinite(support_tolerance) or support_tolerance < 0:
        raise ValueError('Nonnegative finite support tolerance required')
    support = abs(prior) > support_tolerance
    targets = prior.index[support.any(axis=1)].tolist()
    regulators = prior.columns[support.any(axis=0)].tolist()
    if not targets or not regulators:
        raise ValueError('Reference has no supported nodes')
    return {'targets': targets, 'regulators': regulators,
            'support_tolerance': float(support_tolerance)}


def project_nodes(network, nodes):
    """No intersection with evaluation labels and no silent missing-node removal."""
    targets, regulators = nodes['targets'], nodes['regulators']
    if (not network.index.is_unique or not network.columns.is_unique
            or not pd.Index(targets).is_unique or not pd.Index(regulators).is_unique
            or not set(targets) <= set(network.index)
            or not set(regulators) <= set(network.columns)):
        raise ValueError('Network must contain every fixed node exactly once')
    result = network.loc[targets, regulators].copy()
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite projected weights')
    return result
