"""Approved Tasks 2 and 3. Fit sensitivity models without modifying the original adapter."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
import torch

from diagnose_donor_pairing import (
    ROOT, ReferenceVAE, checked_weights, project_nodes, registered_reference, score,
    sha256, strengths, successful_attempt, verify_frozen_inputs,
)
from smallregnet.network_inputs import source_standardized_input
from smallregnet.provenance import json_once
from smallregnet.validation import hidden_gene_indices, patient_folds


def adapter(r, y, prior, strength, gamma, epsilon, variant, *, target_count=None):
    """Fit W0 + delta in patient space. Center only in the intercept variant."""
    intercept = variant == 'intercept'
    if intercept:
        r_mean, y_mean = r.mean(0), y.mean(0)
        r, y = r-r_mean, y-y_mean
    scale = 2 / (len(y)*(target_count if target_count is not None else y.shape[1]))
    denominator = np.abs(prior)**gamma + epsilon
    if variant == 'absent_penalty':
        denominator[np.abs(prior) <= 1e-6] = 1e-4 + epsilon
    inverse_penalty = denominator / strength[:, None]
    residual = y-r@prior.T
    weights = prior.copy()
    identity = np.eye(len(r))
    for start in range(0, len(prior), 64):
        rows = slice(start, start+64)
        gain = inverse_penalty[rows, :, None]*r.T
        lhs = identity + scale*(r@gain)
        solved = np.linalg.solve(lhs, residual.T[rows, :, None])
        weights[rows] += (scale*(gain@solved)).squeeze(-1)
    bias = y_mean-r_mean@weights.T if intercept else np.zeros(len(prior))
    return weights, bias


def verify_solver():
    rng = np.random.default_rng(6401)
    r, y = rng.normal(size=(6,13)), rng.normal(size=(6,4))
    prior = rng.normal(scale=.3, size=(4,13))
    prior[:,::2] = 0
    prior[:,1] = 8e-7
    mu = np.array([.17,.31,.12,.26])
    checks = {}
    for variant in ('original','intercept','absent_penalty','lower_grid'):
        strength = mu*1e-4 if variant == 'lower_grid' else mu
        w,b = adapter(r,y,prior,strength,.5,1e-8,variant)
        rr,yy = (r-r.mean(0), y-y.mean(0)) if variant=='intercept' else (r,y)
        denom = np.abs(prior)**.5+1e-8
        if variant=='absent_penalty':
            denom[np.abs(prior)<=1e-6]=1e-4+1e-8
        normalizer=2/y.size
        reference=[]
        for p,d,m,response in zip(prior,denom,strength,yy.T):
            lhs = normalizer*rr.T@rr + np.diag(m/d)
            rhs = normalizer*(rr.T@(response-rr@p))
            reference.append(p+solve(lhs,rhs,assume_a='pos'))
        exact=np.array(reference)
        bias=y.mean(0)-r.mean(0)@exact.T if variant=='intercept' else np.zeros(len(prior))

        def objective(ww,bb):
            return np.square(y-r@ww.T-bb).mean()+.5*np.sum(strength[:,None]/denom*np.square(ww-prior))

        hidden = [0, 2]
        sw,sb = adapter(r,y[:,hidden],prior[hidden],strength[hidden],.5,1e-8,variant,target_count=y.shape[1])
        for actual, expected in [(w,exact),(b,bias),(objective(w,b),objective(exact,bias)),
                                 (sw,w[hidden]),(sb,b[hidden])]:
            np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-10)
        checks[variant]=dict(max_weight_error=float(np.max(abs(w-exact))),
                             max_intercept_error=float(np.max(abs(b-bias))),
                             objective_error=abs(objective(w,b)-objective(exact,bias)))
    return checks


def adapter_validation_losses(variant, model, r, x, prior, folds, hidden, settings, grid, *,
                              anchor_denominator=strengths):
    gamma, epsilon = settings['adaptive_gamma'], settings['epsilon']
    losses = np.zeros(len(grid))
    for tr, va in folds:
        denom = anchor_denominator(model,r[tr],x[tr],epsilon)
        for i, scale in enumerate(grid):
            # Fits are independent by target. Keep the original full-target loss scale.
            w,b = adapter(r[tr],x[tr][:,hidden],prior[hidden],scale/denom[hidden],
                          gamma,epsilon,variant,target_count=x.shape[1])
            losses[i] += np.square(r[va]@w.T+b-x[va][:,hidden]).sum()
    return losses


def tune_adapter(variant, model, r, x, prior, folds, hidden, settings, *, anchor_denominator=strengths):
    grid = settings['frozen_future_strength_grid']
    if variant == 'lower_grid':
        grid = [1e-7, 1e-6, 1e-5, *grid]
    losses = adapter_validation_losses(variant, model, r, x, prior, folds, hidden, settings, grid,
                                       anchor_denominator=anchor_denominator)
    strength = grid[int(losses.argmin())]
    gamma, epsilon = settings['adaptive_gamma'], settings['epsilon']
    w,b = adapter(r,x,prior,strength/anchor_denominator(model,r,x,epsilon),gamma,epsilon,variant)
    return w,b,strength,(losses/(len(r)*len(hidden))).tolist()


def tune_ridge(r,x,folds,hidden,grid):
    losses=np.zeros(len(grid))
    for tr,va in folds:
        for i,alpha in enumerate(grid):
            model=Ridge(alpha=alpha*len(tr),solver='cholesky').fit(r[tr],x[tr][:,hidden])
            losses[i]+=np.square(model.predict(r[va])-x[va][:,hidden]).sum()
    alpha=grid[int(losses.argmin())]
    model=Ridge(alpha=alpha*len(r),solver='cholesky').fit(r,x)
    return model,alpha,(losses/(len(r)*len(hidden))).tolist()


def structural(weights, labels, k):
    return {'full':score(weights,labels,k),
            'threshold_1e-4':score(np.where(abs(weights)>1e-4,weights,0.),labels,k)}


def edge_changes(prior, weights):
    magnitude=abs(weights)
    novel=magnitude[(abs(prior)<=1e-6)&(magnitude>1e-6)]
    counts={}
    for threshold in (1e-6,1e-4,1e-2):
        active=magnitude>threshold
        before=abs(prior)>threshold
        counts[str(threshold)]={'support':int(active.sum()),'added':int((active&~before).sum()),
                                'removed':int((~active&before).sum())}
    return {'counts':counts,
            'novel_weight_quantiles_0_50_90_100':np.quantile(novel,[0,.5,.9,1]).tolist() if novel.size else [],
            'new_1e-4_indices':np.flatnonzero(((abs(prior)<=1e-6)&(magnitude>1e-4)).ravel()).tolist(),
            'weight_l2_distance_from_prior':float(np.linalg.norm(weights-prior))}


def read_reports(panel):
    reports={}
    for path in [panel/'evaluation/results.json',panel/'extended_evaluation/results.json',
                 *sorted(panel.glob('n*_repeat_evaluation/results.json')),
                 *sorted(panel.glob('extended_target_only/*/*/results.json'))]:
        reports.update(json.loads(path.read_text())['results'])
    return reports


def run(task):
    _, frozen = verify_frozen_inputs()
    config=ROOT/'configs/n35_pairs_cap_followup_v1.json'
    cfg=json.loads(config.read_text())
    preflight=json.loads((ROOT/'docs/wp1_v2/n35_preflight_v4.json').read_text())
    node_entries=json.loads((ROOT/cfg['node_index']).read_text())['records']
    panel=ROOT/'outputs/pairs_cap_panel_v1'
    reports=read_reports(panel)
    known=pd.read_csv(ROOT/'outputs/n35_validation_v1/per_draw.csv').set_index(['tissue','seed','method'])
    out=ROOT/f'outputs/final_task{task}_v1' if task==2 else ROOT/'outputs/final_task3_v2'
    settings=cfg['reference_training']
    torch.set_num_threads(settings['torch_threads'])
    grid=cfg['adaptation']['frozen_future_strength_grid']
    config_hash=sha256(config)
    rules_hash=sha256(ROOT/'docs/final_decision_rules.md')

    def frozen_csv(path):
        assert sha256(path)==frozen['files'][str(path.relative_to(ROOT))]
        return pd.read_csv(path)

    for tissue in ('BRCA','LUAD'):
        base=ROOT/'manifests/wp1_v2'/tissue
        node_entry=node_entries[f'{tissue}/main/prior']
        node_path=ROOT/node_entry['manifest']
        assert sha256(node_path)==node_entry['sha256']
        nodes=json.loads(node_path.read_text())
        prior_path=ROOT/nodes['source_prior']
        assert sha256(prior_path)==nodes['source_sha256']
        prior=project_nodes(pd.read_csv(prior_path,index_col=0),nodes).to_numpy()
        k=int((abs(prior)>1e-6).sum())
        ref=registered_reference(ROOT,cfg,f'{tissue}/main')/'model.pt'
        if task==2:
            model=ReferenceVAE(torch.tensor(prior,dtype=torch.float32),prior_std=settings['prior_std'],
                               observation_std=settings['initial_observation_std'],encoder_mode=settings['encoder_mode'])
            model.load_state_dict(torch.load(ref,map_location='cpu',weights_only=True))
            model.eval()
        features=frozen_csv(base/'features_main.csv')
        pool,evaluation=frozen_csv(base/'A.csv'),frozen_csv(base/'E.csv')
        groups=[set(d.patient_id) for d in (pool,evaluation,frozen_csv(base/'normal_reference.csv'),frozen_csv(base/'S.csv'))]
        assert sum(map(len,groups))==len(set.union(*groups))
        cache_path=ROOT/f'data/processed/{tissue}_expression.npz'
        assert sha256(cache_path)==preflight['studies'][f'{tissue}/main']['expression_cache_sha256']

        def matrices(cache, patients):
            x=source_standardized_input(cache['log2_tpm1'],cache['genes'],cache['samples'],features,patients)
            return tuple(x.loc[nodes[key]].T.to_numpy() for key in ('regulators','targets'))

        registered=reports[f'{tissue}/main/N35/seed1001']['silver']
        silver_path=ROOT/registered['path']
        assert sha256(silver_path)==registered['sha256']
        silver=project_nodes(pd.read_csv(silver_path,index_col=0),nodes).to_numpy()
        labels=(abs(silver)>1e-6).ravel()
        hidden=hidden_gene_indices(nodes['targets'],fraction=.2,seed=20261118)
        with np.load(cache_path) as cache:
            er,ex=matrices(cache,evaluation)
            for n in ((35,) if task==2 else (5,10,20,35,50,100)):
                for seed in range(1001,1005):
                    manifest=base/'draws'/f'N{n}_seed{seed}.csv'
                    draw=frozen_csv(manifest)
                    assert len(draw)==n and len(set(draw.patient_id))==n and set(draw.patient_id)<=groups[0]
                    fold=patient_folds(draw.patient_id,draw.sex,folds=3,seed=20261118)
                    report=reports[f'{tissue}/main/N{n}/seed{seed}']
                    assert report['silver']==registered and report['N']==n and report['E_patients']==len(evaluation)
                    result_file=out/tissue/f'N{n}_seed{seed}.json'
                    provenance={'tissue':tissue,'n':n,'seed':seed,
                                'config_sha256':config_hash,'rules_sha256':rules_hash,
                                'draw_sha256':sha256(manifest),'reference_sha256':sha256(ref),
                                'silver_sha256':registered['sha256'],'evaluation_sha256':sha256(base/'E.csv'),
                                'saved_refit_sha256':report['refit_success_sha256']}
                    if result_file.is_file():
                        saved=json.loads(result_file.read_text())
                        assert all(saved[key]==value for key,value in provenance.items())
                        print(f'Task {task}: {tissue} N={n} seed={seed} already complete',flush=True)
                        continue
                    r,x=matrices(cache,draw)
                    if task==3 and n==35:
                        fit=successful_attempt(ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{seed}')
                        receipt=fit/'success.json'
                        assert sha256(receipt)==report['refit_success_sha256']
                        assert sha256(fit/'started.json')==json.loads(receipt.read_text())['output_hashes']['started.json']
                        job=json.loads((fit/'started.json').read_text())['target_job']
                        path=ROOT/job['inputs']/'expression.csv'
                        assert sha256(path)==job['input_hashes']['expression.csv']
                        saved=pd.read_csv(path,index_col=0)
                        assert saved.columns.tolist()==draw.sample_id.tolist()
                        rr,xx=(saved.loc[nodes[key]].T.to_numpy() for key in ('regulators','targets'))
                        np.testing.assert_allclose(r,rr,atol=1e-12)
                        np.testing.assert_allclose(x,xx,atol=1e-12)
                        r,x=rr,xx
                    mse0=float(np.square(ex-x.mean(0)).mean())
                    data=[]
                    if task==2:
                        path=ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{seed}'
                        fit=successful_attempt(path)
                        metadata=json.loads((fit/'started.json').read_text())
                        receipt=fit/'success.json'
                        assert sha256(receipt)==report['refit_success_sha256']
                        hashes=json.loads(receipt.read_text())['output_hashes']
                        for name in ('started.json','UNGATED_ADAPTER.csv'):
                            assert sha256(fit/name)==hashes[name]
                        assert sha256(ref)==metadata['reference_checkpoint_sha256']
                        job=metadata['target_job']
                        inputs=ROOT/job['inputs']/'expression.csv'
                        assert sha256(inputs)==job['input_hashes']['expression.csv']
                        original_inputs=pd.read_csv(inputs,index_col=0)
                        np.testing.assert_allclose(r,original_inputs.loc[nodes['regulators']].T.to_numpy(),atol=1e-12)
                        np.testing.assert_allclose(x,original_inputs.loc[nodes['targets']].T.to_numpy(),atol=1e-12)
                        # Use the exact saved CSV inputs also used by the original fit.
                        r,x=(original_inputs.loc[nodes[key]].T.to_numpy() for key in ('regulators','targets'))
                        selection=successful_attempt(ROOT/'outputs/n35_pairs_cap_tuning_v1'/tissue/'main'/f'seed{seed}')/'selection.json'
                        assert sha256(selection)==metadata['tuning_selection_sha256']
                        tune=json.loads(selection.read_text())
                        assert [nodes['targets'][i] for i in hidden]==tune['hidden_target_ids']
                        for indices, previous in zip(fold,tune['folds']):
                            for idx,key in zip(indices,('training_patients','validation_patients')):
                                assert draw.patient_id.iloc[idx].tolist()==previous[key]
                        saved=checked_weights(fit/'UNGATED_ADAPTER.csv',nodes)
                        for name in ('original','intercept','absent_penalty','lower_grid'):
                            w,b,alpha,losses=tune_adapter(name,model,r,x,prior,fold,hidden,cfg['adaptation'])
                            if name=='original':
                                assert alpha==tune['adapter_strengths']['UNGATED_ADAPTER']
                                np.testing.assert_allclose(w,saved,rtol=1e-7,atol=1e-10)
                                np.testing.assert_allclose(losses,tune['validation_mse']['UNGATED_ADAPTER'],rtol=1e-8,atol=1e-10)
                                w=saved
                                saved_mse=next(m['E_mse'] for m in report['methods'] if m['method']=='UNGATED_ADAPTER')
                                np.testing.assert_allclose(np.square(ex-er@w.T).mean(),saved_mse,rtol=1e-8)
                            data.append({'method':name,'strength':alpha,'validation_mse':losses,
                                         'mse':float(np.square(ex-er@w.T-b).mean()),
                                         'structural':structural(w,labels,k),'edge_changes':edge_changes(prior,w)})
                    else:
                        data.append({'method':'intercept_only','mse':mse0})
                        baseline=r@prior.T
                        centered=baseline-baseline.mean(0)
                        denom=np.square(centered).sum(0)
                        slope=np.divide((centered*(x-x.mean(0))).sum(0),denom,out=np.zeros_like(denom),where=denom>0)
                        calibrated=x.mean(0)+(er@prior.T-baseline.mean(0))*slope
                        recal=float(np.square(ex-calibrated).mean())
                        model_r,alpha,losses=tune_ridge(r,x,fold,hidden,grid)
                        mse=float(np.square(ex-model_r.predict(er)).mean())
                        metrics=structural(model_r.coef_,labels,k)
                        if n==35:
                            rr=known.loc[(tissue,f'seed{seed}','ridge')]
                            rc=known.loc[(tissue,f'seed{seed}','recalibration')]
                            np.testing.assert_allclose([mse,recal,alpha,metrics['full']['ap']],
                                                       [rr.mse,rc.mse,rr.strength,rr.ap],rtol=1e-8,atol=1e-10)
                        data.extend([{'method':'recalibration','mse':recal},
                                     {'method':'ridge','mse':mse,'strength':alpha,'validation_mse':losses,
                                      'structural':metrics}])
                        for row in report['methods']:
                            name=row['method']
                            if name not in ('PRIOR','UNGATED_ADAPTER','NETREX2018','HLICORN_TARGET_ONLY'):
                                continue
                            data.append({'method':name,'mse':row['E_mse'],
                                         'structural':{'full':{k:row[k] for k in ('ap','auroc','precision_k') if k in row}
                                                       | {'nAP':row['silver_ap_norm']}}})
                        if n==20 and seed!=1001:
                            denovo=json.loads((panel/f'n20_de_novo_preliminary/{tissue}.json').read_text())
                            assert denovo['silver']==registered
                            saved=next(row for row in denovo['results'] if row['seed']==seed)
                            path=ROOT/saved['network']['path']
                            assert sha256(path)==saved['network']['sha256']
                            w=project_nodes(pd.read_csv(path,index_col=0),nodes).to_numpy()
                            scores=structural(w,labels,k)
                            np.testing.assert_allclose(scores['full']['nAP'],saved['ap_norm'],atol=1e-14)
                            data.append({'method':'HLICORN_TARGET_ONLY','mse':saved['mse'],'structural':scores})
                    for row in data:
                        row['mse_relative_to_intercept_only']=row['mse']/mse0 if row['mse'] is not None else None
                    json_once(result_file, provenance | {'results':data})
                    print(f'Task {task}: {tissue} N={n} seed={seed}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('verify','2','3'))
    args=parser.parse_args()
    checks=verify_solver()
    json_once(ROOT/'outputs/final_adapter_solver_check_v1.json',checks)
    if args.task=='verify':
        print(json.dumps(checks,indent=2))
    else:
        run(int(args.task))
