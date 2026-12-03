"""Native two- versus four-bootstrap NetREX on a frozen N=35 tumor draw."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diagnose_structural_ranking import ROOT, checked_weights, score, successful_attempt
from run_wp1_inference import verify_frozen_inputs
from smallregnet.netrex import load_adapter, rank_scores
from smallregnet.node_universe import project_nodes
from smallregnet.provenance import json_once, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tissue',choices=('BRCA','LUAD'),default='LUAD')
    parser.add_argument('--seed',type=int,choices=range(1001,1005),default=1002)
    args=parser.parse_args()
    tissue,seed=args.tissue,args.seed
    _, frozen=verify_frozen_inputs()
    folder=successful_attempt(ROOT/'outputs/n35_pairs_cap_refits_v1'/tissue/'main'/f'seed{seed}')
    native=folder/'netrex_native'
    receipt=json.loads((native/'success.json').read_text())
    settings=json.loads((native/'started.json').read_text())
    for name,digest in receipt['output_hashes'].items():
        assert sha256(native/name)==digest
    assert settings['native_bootstraps']==2 and settings['iterations']==1000
    assert settings.get('palm_a_kernel','upstream')=='upstream'
    panel=json.loads((ROOT/'outputs/pairs_cap_panel_v1/evaluation/results.json').read_text())
    report=panel['results'][f'{tissue}/main/N35/seed{seed}']
    assert sha256(folder/'success.json')==report['refit_success_sha256']
    config=ROOT/'configs/n35_pairs_cap_followup_v1.json'
    assert sha256(config)==panel['config_sha256']
    cfg=json.loads(config.read_text())
    fit_meta=json.loads((folder/'started.json').read_text())
    job=fit_meta['target_job']
    assert (job['tissue'],job['study'],job['N'],job['seed'])==(tissue,'main',35,seed)
    assert sha256(folder/'started.json')==json.loads((folder/'success.json').read_text())['output_hashes']['started.json']
    assert sha256(ROOT/job['manifest'])==job['manifest_sha256']==frozen['files'][job['manifest']]
    tuning=successful_attempt(ROOT/'outputs/n35_pairs_cap_tuning_v1'/tissue/'main'/f'seed{seed}')
    selection=tuning/'selection.json'
    assert sha256(selection)==fit_meta['tuning_selection_sha256']
    assert json.loads(selection.read_text())['netrex_setting']==[settings['retention'],settings['total_edge_ratio']]
    upstream=ROOT/cfg['netrex']['source']
    assert sha256(upstream)==settings['upstream_sha256']
    adapter=load_adapter(upstream,tf_gram=False)
    out=ROOT/'outputs/netrex_budget_sensitivity_v1'/f'{tissue}_N35_seed{seed}'
    if (out/'results.json').is_file():
        metadata=json.loads((out/'started.json').read_text())
        assert metadata['baseline_success_sha256']==sha256(native/'success.json')
        assert metadata['upstream_sha256']==sha256(upstream)
        assert metadata['iterations']==1500 and metadata['bootstraps']==4
        print(f'{tissue} seed {seed}: reusing completed sensitivity fit',flush=True)
        return
    if out.exists():
        raise FileExistsError(f'Incomplete replay preserved in {out}')
    out.mkdir(parents=True,exist_ok=False)
    json_once(out/'started.json', {'scope':'expanded N=35 NetREX sensitivity','iterations':1500,'bootstraps':4,
                                 'baseline_success_sha256':sha256(native/'success.json'),
                                 'upstream_sha256':sha256(upstream),'seed':settings['seed'],
                                 'manifest_sha256':job['manifest_sha256'],'selection_sha256':sha256(selection)})
    random_calls, diagnostics, bootstrap_ranks = [], [], []
    native_rng=np.random.random_integers

    def observe_rand(*args,**kwargs):
        values=native_rng(*args,**kwargs)
        random_calls.append(np.asarray(values).copy()-1)
        return values

    def make_model(budget, bootstraps):
        m=adapter(native/'expression.tsv',native/'prior.tsv',IterNum=budget)
        m.BootstrapNum=bootstraps
        m.NumEdge_Keep(settings['retention'])
        m.NumEdge_Total(settings['total_edge_ratio'])
        return m

    # Hooks only observe solver state. Native bootstrap, initialization, solver,
    # stochastic ranking and consensus are all invoked on the increased budget.
    np.random.seed(settings['seed'])
    start=time.monotonic()
    with (out/'solver.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        model=make_model(1500,4)
        optimize, step, objective, rank=model.NetREX_EdgeControl,model.PALM_A,model.ObjFunction,model.RankEdge
        trace=[]
        iterations=0

        def measured_step():
            nonlocal iterations
            iterations+=1
            return step()

        def measured_objective():
            value=objective()
            trace.append(float(value))
            return value

        def measured_optimize():
            nonlocal iterations
            iterations=0
            trace.clear()
            start_call=len(random_calls)
            optimize()
            diagnostics.append({'iterations':iterations,'final_objective':trace[-1],
                                'last_objective_change':abs(trace[-1]-trace[-2]),
                                'objective_converged':abs(trace[-1]-trace[-2])<1.,
                                'outer_indices':random_calls[start_call-1].tolist()})

        def measured_rank():
            rank()
            bootstrap_ranks.append(np.asarray(model.SRank).copy())

        model.PALM_A=measured_step
        model.ObjFunction=measured_objective
        model.NetREX_EdgeControl=measured_optimize
        model.RankEdge=measured_rank
        with patch.object(np.random,'random_integers',observe_rand):
            model.NetREX_BootStrap()
    seconds=time.monotonic()-start
    assert len(random_calls)==4*21 and len(diagnostics)==len(bootstrap_ranks)==4
    rng=np.random.RandomState(settings['seed'])
    same_first_two_resamples=all(np.array_equal(call,rng.randint(1,model.NumExp+1,size=model.NumExp)-1)
                                 for call in random_calls[:42])

    # Aggregate the first two recorded bootstrap ranks with the upstream
    # consensus, without a redundant refit. This verifies that the shared
    # bootstrap prefix reproduces the archived two-bootstrap output.
    prefix=make_model(1000,2)
    ranks=iter(bootstrap_ranks[:2])
    prefix.NetREX_EdgeControl=lambda: None
    def cached_rank():
        prefix.SRank=next(ranks).copy()
    prefix.RankEdge=cached_rank
    with (out/'prefix_consensus.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        prefix.NetREX_BootStrap()
    nodes_idx=json.loads((ROOT/cfg['node_index']).read_text())['records'][f'{tissue}/main/prior']
    nodes_path=ROOT/nodes_idx['manifest']
    assert sha256(nodes_path)==nodes_idx['sha256']
    nodes=json.loads(nodes_path.read_text())
    old=project_nodes(pd.read_csv(native/'native_ranks.csv',index_col=0),nodes).to_numpy()
    project=lambda a:project_nodes(pd.DataFrame(a,index=model.Genename,columns=model.TFname),nodes).to_numpy()
    new=project(model.SRankFinal)
    prefix_ranks=project(prefix.SRankFinal)
    identical_prefix=bool(np.array_equal(prefix_ranks,old))
    prefix_changed_ranks=int((prefix_ranks!=old).sum())
    prefix_changed_support=int(((prefix_ranks>0)!=(old>0)).sum())
    pd.DataFrame(new,index=nodes['targets'],columns=nodes['regulators']).to_csv(out/'native_ranks.csv')
    silver_path=ROOT/report['silver']['path']
    assert sha256(silver_path)==report['silver']['sha256']
    silver=project_nodes(pd.read_csv(silver_path,index_col=0),nodes).to_numpy()
    labels=(abs(silver)>1e-6).ravel()
    assert sha256(folder/'PRIOR.csv')==json.loads((folder/'success.json').read_text())['output_hashes']['PRIOR.csv']
    prior=checked_weights(folder/'PRIOR.csv',nodes)
    k=int((abs(prior)>1e-6).sum())
    baseline=score(rank_scores(old),labels,k)
    replay=score(rank_scores(new),labels,k)
    published=next(row for row in report['methods'] if row['method']=='NETREX2018')
    np.testing.assert_allclose(baseline['nAP'],published['silver_ap_norm'],atol=1e-14)
    same_edges=(old>0)&(new>0)
    jaccard=float(same_edges.sum()/((old>0)|(new>0)).sum())
    ratio=float(spearmanr(old[same_edges],new[same_edges]).statistic)
    delta={m:replay[m]-baseline[m] for m in ('nAP','auroc','precision_k')}
    small=next(m['silver_ap_norm'] for m in report['methods'] if m['method']=='UNGATED_ADAPTER')
    gates={k: abs(delta[k])>=limit for k,limit in [('nAP',.002),('auroc',.010),('precision_k',.005)]}
    gates['support_jaccard']=jaccard<.90
    gates['nAP_margin_reversal']=small>baseline['nAP'] and replay['nAP']-small>=.002
    prefix_scores=score(rank_scores(prefix_ranks),labels,k)
    result={'prefix_changed_rank_cells':prefix_changed_ranks,
            'prefix_changed_support_cells':prefix_changed_support,
            'prefix_nAP_difference':prefix_scores['nAP']-baseline['nAP'],
            'baseline':baseline,'increased_budget':replay,'delta':delta,'support_jaccard':jaccard,
            'common_support_spearman':ratio,'shared_bootstrap_rng_matches':same_first_two_resamples,
            'two_bootstrap_prefix_exact_rank_match':identical_prefix,'bootstrap_diagnostics':diagnostics,
            'baseline_seconds':receipt['seconds'],'increased_budget_seconds':seconds,
            'baseline_vs_smallregnet_nAP':baseline['nAP']-small,'increased_vs_smallregnet_nAP':replay['nAP']-small,
            'material_flags':gates,'material_change':any(gates.values())}
    json_once(out/'results.json',result)
    print(f'{tissue} seed {seed}: nAP change {delta["nAP"]:+.5f}, support Jaccard {jaccard:.3f}',flush=True)


if __name__=='__main__':
    main()
