"""Narrow I/O adapter for the pinned official 2018 NetREX source.

No solver equations are replaced. Upstream code stays external and unmodified.
This module does not run a study experiment when imported.
"""
import importlib.util
from pathlib import Path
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


def load_adapter(upstream_path):
    upstream_path=Path(upstream_path)
    if sha256(upstream_path)!=UPSTREAM_SHA256:
        raise ValueError('NetREX upstream source does not match reviewed commit')
    spec=importlib.util.spec_from_file_location('smallregnet_external_netrex',upstream_path)
    module=importlib.util.module_from_spec(spec)
    # Do not inherit upstream's global warnings.filterwarnings('ignore').
    with warnings.catch_warnings(): spec.loader.exec_module(module)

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

    return NetREXIO
