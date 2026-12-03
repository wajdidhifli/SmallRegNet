"""Secondary N=35 tumor comparisons on the frozen pairs-cap draws."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.adaptation import anchored_l2
from smallregnet.network_inputs import source_standardized_input
from smallregnet.provenance import json_once, sha256
from smallregnet.reference_registry import registered_reference
from evaluate_n35_pilot import checked_weights


from smallregnet.metrics import edge_ranking_summary


def raw_residual_scores(r, x, masked_decoder):
    rt = torch.as_tensor(r, dtype=masked_decoder.dtype)
    xt = torch.as_tensor(x, dtype=masked_decoder.dtype)
    return (xt - rt @ masked_decoder).square().mean(0).numpy()


def anchor_denominator(method, scores, epsilon):
    if method == 'uniform':
        return np.ones_like(scores, dtype=float)
    return np.log1p(scores) + epsilon


def coefficients(method, r, x, prior, scores, strength, g):
    if method == 'ridge':
        model = Ridge(alpha=strength*len(r), solver='cholesky').fit(r, x)
        return model.coef_, model.intercept_
    mu = strength if method == 'uniform' else strength/anchor_denominator(method, scores, 1e-8)
    # Preserve the full Ng loss denominator when fitting only validation target rows.
    weights = anchored_l2(r, x, prior, np.ones(len(prior), dtype=bool),
                          strength=mu*g/len(prior), allow_new_edges=True, adaptive_gamma=.5)
    return weights, 0.


def run():
    cfg = json.loads((ROOT/'configs/n35_pairs_cap_followup_v1.json').read_text())
    snapshot = ROOT/'outputs/pairs_cap_panel_v1/snapshots/completed_15/results.json'
    reports = json.loads(snapshot.read_text())['results']
    out = ROOT/'outputs/n35_validation_v1'
    for tissue in ('BRCA','LUAD'):
        base = ROOT/'manifests/wp1_v2'/tissue
        nodes = json.loads((ROOT/'manifests/adaptation_pairs_cap_v1'/tissue/'main/nodes.json').read_text())
        targets, regulators = nodes['targets'], nodes['regulators']
        reference = registered_reference(ROOT,cfg,f'{tissue}/main')/'model.pt'
        state = torch.load(reference, weights_only=True, map_location='cpu')
        decoder = state['decoder_weight']*state['support'].T
        var = state['log_observation_variance'].exp()+state['prior_variance']*decoder.square().sum(0)
        evaluation = pd.read_csv(base/'E.csv')
        with np.load(ROOT/f'data/processed/{tissue}_expression.npz') as cache:
            expr = source_standardized_input(cache['log2_tpm1'],cache['genes'],cache['samples'],
                                            pd.read_csv(base/'features_main.csv'),evaluation)
        er, ex = expr.loc[regulators].T.to_numpy(), expr.loc[targets].T.to_numpy()
        for seed in range(1001,1005):
            key = f'{tissue}/main/N35/seed{seed}'
            report = reports[key]
            path = Path(tissue)/'main'/f'seed{seed}'/'attempt_01'
            fit = ROOT/'outputs/n35_pairs_cap_refits_v1'/path
            assert sha256(fit/'success.json') == report['refit_success_sha256']
            meta = json.loads((fit/'started.json').read_text())
            assert sha256(reference) == meta['reference_checkpoint_sha256']
            job = meta['target_job']
            inputs = ROOT/job['inputs']/'expression.csv'
            manifest = ROOT/job['manifest']
            assert sha256(inputs) == job['input_hashes']['expression.csv'] and sha256(manifest) == job['manifest_sha256']
            a = pd.read_csv(manifest)
            xdf = pd.read_csv(inputs,index_col=0)
            assert list(xdf.columns)==list(a.sample_id) and not set(a.patient_id)&set(evaluation.patient_id)
            r,x = xdf.loc[regulators].T.to_numpy(), xdf.loc[targets].T.to_numpy()
            prior = checked_weights(fit/'PRIOR.csv', nodes)
            selection = ROOT/'outputs/n35_pairs_cap_tuning_v1'/path/'selection.json'
            assert sha256(selection) == meta['tuning_selection_sha256']
            tune = json.loads(selection.read_text())
            hidden = pd.Index(targets).get_indexer(tune['hidden_target_ids'])
            assert min(hidden)>=0
            def raw_scores(idx):
                return raw_residual_scores(r[idx], x[idx], decoder)
            all_scores = raw_scores(slice(None))
            saved = pd.read_csv(fit/'UNGATED_ADAPTER_selection.csv')
            np.testing.assert_allclose(all_scores/var.numpy(), saved.score, rtol=1e-5, atol=1e-6)
            silver_path = ROOT/report['silver']['path']
            assert sha256(silver_path)==report['silver']['sha256']
            silver = pd.read_csv(silver_path,index_col=0).loc[targets,regulators].to_numpy()
            labels=(abs(silver)>1e-6).ravel()
            k=int((abs(prior)>1e-6).sum())
            rows={}
            for row in report['methods']:
                method=row['method']
                weights=checked_weights(fit/f'{method}.csv',nodes)
                metrics=edge_ranking_summary(weights,labels,k)
                np.testing.assert_allclose((metrics['ap']-labels.mean())/(1-labels.mean()),row['silver_ap_norm'])
                rows[method]={**metrics,'mse':row['E_mse']}
            train_pred=r@prior.T
            centered=train_pred-train_pred.mean(0)
            denom=(centered**2).sum(0)
            slope=np.divide((centered*(x-x.mean(0))).sum(0),denom,out=np.zeros_like(denom),where=denom>0)
            pred=x.mean(0)+(er@prior.T-train_pred.mean(0))*slope
            rows['recalibration']={'mse':float(np.mean((ex-pred)**2))}
            for method in ('uniform','raw','ridge'):
                grid=cfg['adaptation']['frozen_future_strength_grid']
                losses=np.zeros(len(grid))
                for fold in tune['folds']:
                    tr=np.flatnonzero(a.patient_id.isin(fold['training_patients']))
                    va=np.flatnonzero(a.patient_id.isin(fold['validation_patients']))
                    scores=raw_scores(tr)[hidden]
                    for i, strength in enumerate(grid):
                        w,b=coefficients(method,r[tr],x[tr][:,hidden],prior[hidden],scores,strength,len(prior))
                        losses[i]+=np.square(x[va][:,hidden]-(r[va]@w.T+b)).sum()
                strength=grid[np.argmin(losses)]
                w,b=coefficients(method,r,x,prior,all_scores,strength,len(prior))
                rows[method]={**edge_ranking_summary(w,labels,k),'strength':strength,'mse':float(np.mean((ex-(er@w.T+b))**2))}
            json_once(out/tissue/f'seed{seed}.json',{'snapshot_sha256':sha256(snapshot),'results':rows})
            print(key,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
