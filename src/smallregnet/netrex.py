"""Narrow I/O adapter for the pinned official 2018 NetREX source.

Upstream code stays external and unmodified. An opt-in path reuses the TF Gram matrix.
This module does not run a study experiment when imported.
"""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings
import numpy as np
import pandas as pd
from .provenance import sha256

UPSTREAM_SHA256='23d9b354f8bbfea3dd9272eeeb60a8902a4f8c571cd09f1eedc62f2a6928a9a6'


def rank_scores(ranks):
    ranks=np.asarray(ranks,dtype=float)
    if ranks.ndim!=2 or not np.isfinite(ranks).all() or (ranks<0).any():
        raise ValueError('Finite nonnegative native rank matrix required')
    scores=np.zeros_like(ranks)
    np.divide(1.,ranks,out=scores,where=ranks>0)
    return scores


def palm_a_tf_gram(model):
    gram = model.S.T.dot(model.S)
    dk = np.linalg.norm(gram, 'fro')
    updated = model.A - (1. / dk) * (gram.dot(model.A) - model.S.T.dot(model.ExpMat))
    updated = (1. / (1 + 2 * model.mu / dk)) * updated
    model.A = (np.multiply(np.abs(updated) <= model.Abound, updated)
               + np.multiply(np.abs(updated) > model.Abound, np.sign(updated) * model.Abound))


def load_adapter(upstream_path, *, tf_gram=False):
    upstream_path=Path(upstream_path)
    if sha256(upstream_path)!=UPSTREAM_SHA256:
        raise ValueError('NetREX upstream source does not match reviewed commit')
    spec=importlib.util.spec_from_file_location('smallregnet_external_netrex',upstream_path)
    module=importlib.util.module_from_spec(spec)
    # Do not inherit upstream's global warnings.filterwarnings('ignore').
    with warnings.catch_warnings(): spec.loader.exec_module(module)

    progressbar = module.progressbar

    def progress_bar(*args, **kwargs):
        # A reused worker opens a fresh redirected log for each candidate.
        # Bind the current stream instead of progressbar2's cached default.
        kwargs.setdefault('fd', sys.stderr)
        return progressbar.ProgressBar(*args, **kwargs)

    module.progressbar = SimpleNamespace(
        ProgressBar=progress_bar, Bar=progressbar.Bar,
        Percentage=progressbar.Percentage, ETA=progressbar.ETA,
    )

    class NetREXIO(module.NetREX):
        def ReadinExp(self, filename):
            frame=pd.read_csv(filename,header=None,sep='\t',index_col=0)
            values=frame.to_numpy(dtype=float)
            if not np.isfinite(values).all() or frame.index.duplicated().any():
                raise ValueError('Expression must have unique genes and finite values')
            if np.any(values.sum(axis=1)==0.):
                raise ValueError('Upstream rejects expression rows whose sum is zero')
            widths=values.max(axis=0)-values.min(axis=0)
            if np.any(widths<=0): raise ValueError('Native sample scaling has zero range')
            self.Genename=list(frame.index)
            self.ExpMat=np.asmatrix((values-values.min(axis=0))/widths)
            self.ExpMatFix=self.ExpMat.copy()
            self.NumGene,self.NumExp=frame.shape

        def ReadinPrior(self, filename):
            frame=pd.read_csv(filename,sep='\t',index_col=0)
            values=frame.to_numpy(dtype=float)
            if list(frame.index)!=self.Genename:
                raise ValueError('Prior and expression gene orders differ')
            if not np.isfinite(values).all() or frame.columns.duplicated().any():
                raise ValueError('Prior must have finite values and unique TFs')
            if not np.isin(values,[0.,1.]).all():
                raise ValueError('Pass the shared prior support, not signed weights')
            if (values.sum(axis=0)==0).any():
                raise ValueError('Native NetREX requires every TF to have prior targets; parity policy must be approved')
            self.TFname=list(frame.columns)
            self.PriorNet=np.asmatrix(values)
            self.ExistEdge=(values!=0).astype(float)
            self.NumTF=frame.shape[1]

    if tf_gram:
        NetREXIO.PALM_A = palm_a_tf_gram
    return NetREXIO


def fit_candidate(expression, prior_support, *, upstream_path, workdir,
                  retention, total_edge_ratio, iterations, seed,
                  validation_visible=None, visible_indices=None):
    """One pinned native NetREX preset, preserving its bootstrap/ranking solver.

    expression is genes x training patients, prior_support is genes x TF.
    Optional validation_visible contains validation patients x VISIBLE genes
    only; callback predictions use each bootstrap's S without changing training.
    No silver network, held-out E targets or hidden validation values are accepted.
    Immutable input/log/rank/prediction files and solver provenance are retained.
    """
    import contextlib
    import os
    import time
    import traceback
    from .provenance import json_once
    from .validation import netrex_masked_prediction
    if (not isinstance(expression, pd.DataFrame) or not isinstance(prior_support, pd.DataFrame)
            or not expression.index.equals(prior_support.index)
            or not expression.index.is_unique or not expression.columns.is_unique
            or expression.shape[1] < 2 or not prior_support.columns.is_unique
            or not np.isfinite(expression.to_numpy(dtype=float)).all()
            or not np.isin(prior_support.to_numpy(), [0., 1.]).all()
            or (prior_support.sum(axis=0) == 0).any()):
        raise ValueError('Aligned finite expression and supported binary prior required')
    if (not np.isfinite([retention, total_edge_ratio]).all() or not 0 < retention <= 1
            or total_edge_ratio <= retention or not isinstance(iterations, int) or iterations < 1):
        raise ValueError('Valid retention, explicit edge ratio and positive iteration budget required')
    if (validation_visible is None) != (visible_indices is None):
        raise ValueError('Visible validation data and indices must be supplied together')
    if validation_visible is not None:
        if not isinstance(validation_visible, pd.DataFrame) or not validation_visible.index.is_unique:
            raise ValueError('Labelled visible validation patients required')
        idx = np.asarray(visible_indices)
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError('Integer visible indices required')
        if (idx < 0).any() or (idx >= len(expression)).any():
            raise ValueError('Visible index outside training universe')
        if validation_visible.columns.tolist() != expression.index[idx].tolist():
            raise ValueError('Visible gene order differs from training weights')
        if set(validation_visible.index) & set(expression.columns):
            raise ValueError('Validation patients overlap training patients')
    tf_gram = os.environ.get('SMALLREGNET_NETREX_TF_GRAM') == '1'
    adapter = load_adapter(upstream_path, tf_gram=tf_gram)
    destination = Path(workdir)
    destination.mkdir(parents=True, exist_ok=False)
    expression.to_csv(destination/'expression.tsv', sep='\t', header=False)
    prior_support.to_csv(destination/'prior.tsv', sep='\t')
    if validation_visible is not None:
        validation_visible.to_csv(destination/'validation_visible.csv')
        json_once(destination/'validation_visible_indices.json', np.asarray(visible_indices).tolist())
    json_once(destination/'started.json', {
        'wrapper_sha256': sha256(Path(__file__)),
        'validation_code_sha256': sha256(Path(__file__).parent/'validation.py'),
        'upstream_sha256': sha256(upstream_path), 'seed': seed,
        'palm_a_kernel': 'tf_gram' if tf_gram else 'upstream',
        'retention': retention, 'total_edge_ratio': total_edge_ratio, 'iterations': iterations,
        'native_bootstraps': 2, 'mu': 1., 'kappa': 1., 'xi': .4, 'Sbound': 1., 'Abound': 1.,
        'inputs': {p.name: sha256(p) for p in destination.iterdir() if p.is_file()},
        'ranking': 'native single-preset bootstrap consensus; no fabricated signed weights'})
    previous_rng, start = np.random.get_state(), time.monotonic()
    predictions = []
    try:
        np.random.seed(seed)
        with (destination/'solver.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            model = adapter(destination/'expression.tsv', destination/'prior.tsv', IterNum=iterations)
            model.NumEdge_Keep(retention)
            model.NumEdge_Total(total_edge_ratio)
            if model.KeepEdge <= 0 or model.AddEdge <= 0:
                raise ValueError('Native solver requires positive retained and added edge counts')
            if validation_visible is not None:
                original_rank = model.RankEdge
                def rank_and_predict():
                    prediction = netrex_masked_prediction(np.asarray(model.S), validation_visible.to_numpy(),
                                                          visible_indices, mu=model.mu, activity_bound=model.Abound)
                    predictions.append(prediction)
                    pd.DataFrame(prediction, index=validation_visible.index, columns=expression.index).to_csv(
                        destination/f'validation_prediction_bootstrap_{len(predictions):02d}.csv')
                    original_rank()
                model.RankEdge = rank_and_predict
            model.NetREX_BootStrap()
        ranks = np.asarray(model.SRankFinal)
        if not np.isfinite(ranks).all() or (ranks < 0).any():
            raise FloatingPointError('Nonfinite/negative native ranks')
        pd.DataFrame(ranks, index=expression.index, columns=prior_support.columns).to_csv(destination/'native_ranks.csv')
        result = {'ranks': ranks, 'scores': rank_scores(ranks)}
        if predictions:
            result['validation_prediction'] = np.mean(predictions, axis=0)
        json_once(destination/'success.json', {'seconds': time.monotonic()-start,
                  'output_hashes': {p.name: sha256(p) for p in destination.iterdir() if p.is_file()}})
        return result
    except BaseException:
        json_once(destination/'failure.json', {'seconds': time.monotonic()-start, 'traceback': traceback.format_exc()})
        raise
    finally:
        np.random.set_state(previous_rng)


def run_validation_candidate(payload):
    """Isolated worker entry point. Return predictions; keep raw ranks on disk."""
    training, support, options = payload
    result = fit_candidate(training, support, **options)
    return {'validation_prediction': result['validation_prediction']}
