"""Pool-isolated pyHLicorn inputs and deterministic candidate-model projection."""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd


def source_standardized_input(expression, genes, samples, features, manifest):
    if manifest.sample_id.duplicated().any() or manifest.patient_id.duplicated().any():
        raise ValueError('Inference requires one unique sample per patient/donor')
    gi = pd.Index(genes).get_indexer(features.gene_id)
    si = pd.Index(samples).get_indexer(manifest.sample_id)
    if (gi < 0).any() or (si < 0).any():
        raise ValueError('Manifest feature/sample absent from expression')
    means,sd = features.source_mean.to_numpy(),features.source_sd.to_numpy()
    if np.any(sd <= 0): raise ValueError('Nonpositive source standard deviation')
    x=(expression[np.ix_(gi,si)].astype(float)-means[:,None])/sd[:,None]
    if not np.isfinite(x).all(): raise ValueError('Nonfinite inference expression')
    return pd.DataFrame(x,index=features.gene_id,columns=manifest.sample_id)


def centered_discretization(expression, sigma=1.):
    """Explicit centering avoids pyHLicorn's sign-dependent auto-centering branch."""
    x=np.asarray(expression,dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Finite expression with at least two samples required')
    if sigma <= 0: raise ValueError('Positive sigma required')
    centered=x-x.mean(axis=1,keepdims=True)
    sd=centered.std(axis=1,keepdims=True)
    result=np.zeros(x.shape,dtype=np.int8)
    result[centered <= -sigma*sd] = -1
    result[centered >= sigma*sd] = 1
    result[sd[:,0]==0,:] = 0
    return pd.DataFrame(result,index=expression.index,columns=expression.columns)


def project_best_candidates(records, targets, regulators):
    """Candidate WP1 projection, not an exact cooperative-model representation.

    Signed coefficients retained literally. Cooperative coefficients are shared
    equally among their TF members; all original records remain the raw output.
    """
    candidates={}
    target_set,regulator_set=set(targets),set(regulators)
    for row in records:
        target=row['Target']
        if target not in target_set: raise ValueError('Output target outside fixed universe')
        if row.get('R2') is None or row.get('RMSE') is None:
            continue
        if not np.isfinite(row['R2']) or not np.isfinite(row['RMSE']):
            continue
        signature=tuple(tuple(row.get(k) or []) for k in ['coact','corep'])
        coeff_signature=tuple(tuple(row.get(k) or []) for k in ['Coef_Acts','Coef_Reps'])
        key=(-float(row['R2']),float(row['RMSE']),signature,coeff_signature,
             float(row.get('Coef_coActs') or 0),float(row.get('Coef_coReps') or 0))
        if target not in candidates or key<candidates[target][0]: candidates[target]=(key,row)
    w=pd.DataFrame(0.,index=targets,columns=regulators)
    for target,(_,row) in candidates.items():
        for name,coeff,coop in [('coact','Coef_Acts','Coef_coActs'),('corep','Coef_Reps','Coef_coReps')]:
            tfs=row.get(name) or []; values=row.get(coeff) or []
            if len(tfs)!=len(values): raise ValueError('Mismatched coefficients and TFs')
            shared=float(row.get(coop) or 0)/len(tfs) if tfs else 0.
            for tf,value in zip(tfs,values):
                if tf not in regulator_set: raise ValueError('Output TF outside fixed universe')
                if not np.isfinite(value+shared): raise ValueError('Nonfinite output coefficient')
                w.loc[target,tf]+=float(value)+shared
    return w


def _extract_pyhlicorn_records(source):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix == '.gz' or str(path).endswith('.json.gz'):
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                payload = json.load(handle)
        else:
            with path.open('r', encoding='utf-8') as handle:
                payload = json.load(handle)
        if not isinstance(payload, dict) or 'GRN' not in payload:
            raise ValueError(f'Expected PyHLicorn JSON with a GRN key: {path}')
        return payload['GRN']
    if isinstance(source, dict) and 'GRN' in source:
        return source['GRN']
    if hasattr(source, 'asdict') and callable(source.asdict):
        payload = source.asdict()
        if isinstance(payload, dict) and 'GRN' in payload:
            return payload['GRN']
    if isinstance(source, list):
        return source
    raise TypeError('Expected a PyHLicorn network.json(.gz) path, dict, Network object, or GRN record list')


def load_pyhlicorn_prior(source, *, targets=None, regulators=None):
    """Load a PyHLicorn GRN (.json, .json.gz, dict, or Network) as a target x TF matrix.

    Projects cooperative regulatory models onto pairwise signed TF-target weights
    using ``project_best_candidates``. When ``targets`` or ``regulators`` are omitted,
    unique sorted target and TF identifiers are inferred from the records.
    """
    records = _extract_pyhlicorn_records(source)
    if targets is None:
        targets_list = sorted({row['Target'] for row in records if row.get('Target') is not None})
    else:
        targets_list = list(targets)
    if regulators is None:
        reg_set = set()
        for row in records:
            for key in ('coact', 'corep'):
                reg_set.update(row.get(key) or ())
        regulators_list = sorted(reg_set)
    else:
        regulators_list = list(regulators)
    if not targets_list or not regulators_list:
        raise ValueError('Nonempty target and regulator universes are required to project a PyHLicorn GRN')
    return project_best_candidates(records, targets_list, regulators_list)
