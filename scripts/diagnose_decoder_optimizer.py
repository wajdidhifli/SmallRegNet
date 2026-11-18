"""Exact stationary checks on normal-control reference checkpoints; no new fits."""
import json, math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import json_once,sha256


def main():
    records={}
    for tissue in ['BRCA','LUAD']:
        nodes=json.loads((ROOT/'manifests/adaptation_v1'/tissue/'normal_control/nodes.json').read_text())
        source=ROOT/'data/processed/wp1_v2'/tissue/'normal_control/prior/expression.csv'
        expression=pd.read_csv(source,index_col=0)
        x=expression.loc[nodes['targets']].T.to_numpy();r=expression.loc[nodes['regulators']].T.to_numpy()
        records[tissue]={}
        for series,mode in [('reference_v2','masked'),('reference_free_diagnostic_v1','free')]:
            folder=ROOT/'outputs'/series/tissue/'normal_control/attempt_01'
            success=json.loads((folder/'success.json').read_text())
            for name,digest in success['output_hashes'].items():
                if sha256(folder/name)!=digest:raise ValueError('Changed checkpoint output')
            started=json.loads((folder/'started.json').read_text())
            if sha256(source)!=started['source_expression_sha256']:raise ValueError('Changed source expression')
            state=torch.load(folder/'model.pt',weights_only=True,map_location='cpu')
            mask=state['support'].numpy().astype(bool)
            w=state['decoder_weight'].numpy().T*mask
            encoder=state['encoder_weight'].numpy()
            if mode=='masked':encoder=encoder*state['attention'].sigmoid().numpy()*mask
            mean=x@encoder
            qvar=state['posterior_logvar'].exp().numpy().astype(float)
            noise=float(state['log_observation_variance'].exp());priorvar=float(state['prior_variance'])
            def expected_mse(weights):
                return float(np.mean((x-mean@weights.T)**2)+np.mean(np.square(weights)@qvar))
            def elbo(weights,variance):
                mse=expected_mse(weights)
                nll=.5*x.shape[1]*(mse/variance+math.log(variance)+math.log(2*math.pi))
                kl=.5*np.sum((qvar+np.mean((mean-r)**2,axis=0))/priorvar-1+math.log(priorvar)-np.log(qvar))
                return float(nll+kl)
            opt_noise=expected_mse(w)
            opt_qvar=1/(np.square(w).sum(axis=0)/noise+1/priorvar)
            w_q=np.zeros_like(w);w_r=np.zeros_like(w)
            for j in range(len(w)):
                active=np.flatnonzero(mask[j]);design=mean[:,active]
                lhs=design.T@design+len(x)*np.diag(qvar[active])
                w_q[j,active]=np.linalg.solve(lhs,design.T@x[:,j])
                w_r[j,active]=np.linalg.lstsq(r[:,active],x[:,j],rcond=1e-6)[0]
            capacity=[]
            if mode=='masked':
                for k in range(r.shape[1]):
                    design=x[:,mask[:,k]]
                    coef=np.linalg.lstsq(design,r[:,k],rcond=1e-6)[0]
                    capacity.append(np.mean((r[:,k]-design@coef)**2))
            else:
                coef=np.linalg.lstsq(x,r,rcond=1e-6)[0]
                capacity=[np.mean((r-x@coef)**2)]
            records[tissue][mode]={
                'checkpoint_sha256':sha256(folder/'model.pt'),
                'source_expression_sha256':sha256(source),
                'current_noise':noise,'exact_optimal_noise_given_current_encoder_decoder':opt_noise,
                'noise_optimum_to_current_ratio':opt_noise/noise,
                'median_posterior_variance_to_exact_coordinate_optimum':float(np.median(qvar/opt_qvar)),
                'exact_negative_ELBO_current':elbo(w,noise),
                'exact_negative_ELBO_noise_coordinate_only':elbo(w,opt_noise),
                'exact_negative_ELBO_decoder_coordinate_only':elbo(w_q,noise),
                'measured_TF_MSE_current':float(np.mean((x-r@w.T)**2)),
                'measured_TF_MSE_after_optimal_decoder_given_q':float(np.mean((x-r@w_q.T)**2)),
                'measured_TF_MSE_direct_masked_least_squares_bound':float(np.mean((x-r@w_r.T)**2)),
                'encoder_TF_alignment_MSE_current':float(np.mean((mean-r)**2)),
                'encoder_TF_alignment_capacity_lower_bound':float(np.mean(capacity))}
    json_once(ROOT/'docs/wp1_v2/decoder_optimizer_diagnostic_v1.json',{
        'scope':'normal-control reference only; no A/S/E; no altered checkpoint or new model fit',
        'beta':1.,'method':'closed-form stationary-coordinate checks, exact Gaussian expectations',
        'code_sha256':sha256(Path(__file__)),'records':records})
    for tissue,modes in records.items():
        for mode,v in modes.items():print(tissue,mode,json.dumps(v))


if __name__=='__main__':main()
