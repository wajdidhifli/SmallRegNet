"""Paired A-only masked-gene tuning; no silver/E arguments or oracle selection."""
import itertools
import numpy as np
import pandas as pd
from .pilot import internal_controls
from .validation import patient_folds, hidden_gene_indices

ADAPTERS=('SMALLREGNET','SIMPLE_RESIDUAL_SELECT','UNGATED_ADAPTER')


def tune_draw(model, regulators, targets, prior, patients, sex, target_ids, regulator_ids, *,
              config, netrex_fit=None, netrex_batch=None, folds=3, hidden_fraction=.2, seed=20261118):
    """Select one setting per method using identical patients/hidden genes.

    netrex_fit receives training expression, binary prior, ONLY visible validation
    expression/indices and native settings; it must return validation_prediction.
    Native immutable attempt paths/logging belong to the caller's callback.
    Ties use the original grid order. Failed/nonfinite candidates raise, never
    silently disappear. This function does not perform final all-draw fitting.
    """
    if (netrex_fit is None) == (netrex_batch is None):
        raise ValueError('Supply one NetREX execution callback')
    r,x,w=map(lambda a:np.asarray(a,dtype=float),(regulators,targets,prior))
    patients=np.asarray(patients);genes=np.asarray(target_ids);tfs=np.asarray(regulator_ids)
    if (x.ndim!=2 or r.ndim!=2 or len(x)!=len(r) or len(x)!=len(patients)
            or w.shape!=(x.shape[1],r.shape[1]) or len(genes)!=x.shape[1] or len(tfs)!=r.shape[1]
            or len(set(genes))!=len(genes) or len(set(tfs))!=len(tfs)
            or any(not np.isfinite(a).all() for a in [r,x,w])):
        raise ValueError('Aligned finite draw, prior and patient/gene labels required')
    splits=patient_folds(patients,np.asarray(sex),folds=folds,seed=seed)
    hidden=hidden_gene_indices(genes,fraction=hidden_fraction,seed=seed)
    visible=np.setdiff1d(np.arange(len(genes)),hidden)
    settings=config['adaptation'];external=config['netrex']
    strengths=list(settings['frozen_future_strength_grid'])
    native_grid=list(itertools.product(external['future_retention_grid'],external['future_total_edge_grid']))
    if len(strengths)!=len(native_grid):raise ValueError('Unequal tuning configuration budgets')
    totals={name:np.zeros(len(strengths)) for name in ADAPTERS}
    totals['NETREX2018']=np.zeros(len(native_grid));counts=np.zeros(folds)
    support=pd.DataFrame(abs(w)>1e-6,index=genes,columns=tfs).astype(float)
    evidence=[]
    for fold,(train,validation) in enumerate(splits):
        counts[fold]=len(validation)*len(hidden)
        for candidate,strength in enumerate(strengths):
            controls=internal_controls(model,r[train],x[train],w,
                z_threshold=settings['z_threshold'],strength_scale=strength,
                adaptive_gamma=settings['adaptive_gamma'],allow_new_edges=settings['allow_new_edges'],
                epsilon=settings['epsilon'])
            for method in ADAPTERS:
                prediction=r[validation]@controls[method]['weights'][hidden].T
                error=np.square(prediction-x[validation][:,hidden]).sum()
                if not np.isfinite(error):raise FloatingPointError('Nonfinite adapter validation error')
                totals[method][candidate]+=error
        training = pd.DataFrame(x[train].T, index=genes, columns=patients[train])
        validation_visible = pd.DataFrame(x[validation][:, visible], index=patients[validation], columns=genes[visible])
        requests = [dict(validation_visible=validation_visible, visible_indices=visible,
                         retention=retention, total_edge_ratio=ratio, fold=fold, candidate=candidate)
                    for candidate, (retention, ratio) in enumerate(native_grid)]
        result_stream = (netrex_fit(training, support, **request) for request in requests) if netrex_batch is None else netrex_batch(training, support, requests)
        for candidate, (_, result) in enumerate(zip(requests, result_stream, strict=True)):
            prediction=np.asarray(result['validation_prediction'],dtype=float)
            if prediction.shape!=(len(validation),len(genes)) or not np.isfinite(prediction).all():
                raise ValueError('Invalid masked-gene NetREX prediction')
            totals['NETREX2018'][candidate]+=np.square(prediction[:,hidden]-x[validation][:,hidden]).sum()
        evidence.append({'fold':fold,'training_patients':patients[train].tolist(),
                         'validation_patients':patients[validation].tolist()})
    scores={method:(values/counts.sum()).tolist() for method,values in totals.items()}
    selected={method:int(np.argmin(values)) for method,values in scores.items()}
    return {'validation_mse':scores,'selected_indices':selected,
            'adapter_strengths':{method:strengths[selected[method]] for method in ADAPTERS},
            'netrex_setting':list(native_grid[selected['NETREX2018']]),
            'hidden_target_ids':genes[hidden].tolist(),'folds':evidence,
            'interpretation':'A-only model selection; not independent evaluation or superiority evidence'}
