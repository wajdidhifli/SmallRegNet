import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from smallregnet.cohorts import patient_id, eligible_cohort, tumor_pools, assert_disjoint, stratified_take
from smallregnet.metrics import normalized_ap, delta_correlation, prediction_nmse
from smallregnet.provenance import write_once, sha256
from smallregnet.network_inputs import source_standardized_input,centered_discretization,project_best_candidates


def test_patient_and_donor_identity_and_rejection():
    assert patient_id('TCGA-AB-1234-01') == patient_id('TCGA-AB-1234-11')
    assert patient_id('GTEX-ABCD-0123-SM-12345') == patient_id('GTEX-ABCD-4567-SM-56789')
    with pytest.raises(ValueError): patient_id('unknown-uuid')


def test_split_patient_disjoint_reproducible_and_capacity():
    frame = pd.DataFrame({'patient_id':[f'p{i:03}' for i in range(40)],
                          'sample_id':[f's{i:03}' for i in range(40)],'sex':['Female']*21+['Male']*19})
    first = tumor_pools(frame,15,10,seed=5)
    second = tumor_pools(frame.sample(frac=1,random_state=99),15,10,seed=5)
    assert_disjoint(first)
    for name in first: pd.testing.assert_frame_equal(first[name],second[name])
    assert set().union(*(set(f.patient_id) for f in first.values())) == set(frame.patient_id)
    with pytest.raises(ValueError): stratified_take(frame,41,5)
    with pytest.raises(ValueError): assert_disjoint({'A':frame[:2],'E':frame[:1]})


def test_deduplicate_donors_without_expression_or_outcome_selection():
    frame = pd.DataFrame({'sample':['GTEX-ABCD-4567-SM-56789','GTEX-ABCD-0123-SM-12345'],
        '_study':['GTEX']*2,'primary disease or tissue':['Lung']*2,'_sample_type':['Normal Tissue']*2,'_gender':['Male']*2})
    result = eligible_cohort(frame,set(frame['sample']),'GTEX','Lung','Normal Tissue')
    assert result.sample_id.tolist() == ['GTEX-ABCD-0123-SM-12345']


def test_ap_ties_sign_and_degenerate_universe():
    truth=np.array([[1.,0.],[-2.,0.]])
    assert normalized_ap(truth,truth)['ap_norm'] == 1.
    assert normalized_ap(np.zeros_like(truth),truth)['ap_norm'] == 0.
    assert normalized_ap(-truth,truth)['ap_norm'] == 1.  # support endpoint is unsigned
    assert normalized_ap(truth,np.zeros_like(truth))['ap_norm'] is None
    assert normalized_ap(truth,np.ones_like(truth))['ap_norm'] is None
    assert normalized_ap(truth,np.array([[1e-8,0],[0,0]]))['ap_norm'] is None
    with pytest.raises(ValueError): normalized_ap(np.array([[np.nan]]),np.ones((1,1)))
    with pytest.raises(ValueError): normalized_ap(truth,truth.T[:1])


def test_delta_metric_uses_same_prior_and_reports_undefined():
    prior=np.array([[1.,0.],[2.,0.]])
    silver=np.array([[2.,1.],[1.,0.]])
    assert delta_correlation(prior,prior,silver)['r_delta'] is None
    assert delta_correlation(silver,prior,silver)['r_delta'] == pytest.approx(1.)
    assert delta_correlation(2*prior-silver,prior,silver)['r_delta'] == pytest.approx(-1.)


def test_prediction_uses_observed_regulators_and_fixed_source_scale():
    r=np.array([[1.,2.],[3.,4.]])
    w=np.array([[2.,0.],[0.,3.],[1.,-1.]])
    x=r@w.T
    assert prediction_nmse(r,x,w,np.ones(3)) == 0.
    assert prediction_nmse(r,x+1,w,np.ones(3)) == 1.
    with pytest.raises(ValueError): prediction_nmse(r,x,w,np.zeros(3))


def test_manifest_writes_refuse_silent_changes(tmp_path):
    p=tmp_path/'manifest.csv'
    write_once(p,'sample\nA\n')
    before=sha256(p)
    write_once(p,'sample\nA\n')
    with pytest.raises(FileExistsError): write_once(p,'sample\nB\n')
    assert sha256(p)==before


def test_inference_input_isolates_manifest_and_fixed_source_scaling():
    features=pd.DataFrame({'gene_id':['g1','g2'],'source_mean':[1.,2.],'source_sd':[2.,4.]})
    manifest=pd.DataFrame({'sample_id':['a','b'],'patient_id':['pa','pb']})
    x=np.array([[1.,5.,100.],[2.,10.,200.]])
    first=source_standardized_input(x,['g1','g2'],['a','b','E'],features,manifest)
    x[:,2]=999999
    second=source_standardized_input(x,['g1','g2'],['a','b','E'],features,manifest)
    pd.testing.assert_frame_equal(first,second)
    assert first.to_numpy().tolist()==[[0.,2.],[0.,2.]]


def test_discretization_centers_negative_rows_and_constant_rows():
    x=pd.DataFrame([[-5.,-4.,-3.],[9.,9.,9.]],index=['g1','g2'])
    assert centered_discretization(x).to_numpy().tolist()==[[-1,0,1],[0,0,0]]
    pd.testing.assert_frame_equal(centered_discretization(x),centered_discretization(x+100))


def test_projection_selects_one_candidate_and_preserves_sign():
    first={'Target':'g','R2':.8,'RMSE':.1,'coact':['a'],'corep':['b'],
           'Coef_Acts':[2.],'Coef_Reps':[.5],'Coef_coActs':None,'Coef_coReps':None}
    second={**first,'R2':.9,'Coef_Acts':[-1.]}
    w=project_best_candidates([first,second],['g'],['a','b'])
    assert w.loc['g','a']==-1. and w.loc['g','b']==.5
    pd.testing.assert_frame_equal(w,project_best_candidates([second,first],['g'],['a','b']))
    with pytest.raises(ValueError): project_best_candidates([{**first,'coact':['wrong']}],['g'],['a','b'])


def test_real_candidate_manifests_and_draws_obey_pool_contract():
    root=Path(__file__).resolve().parents[1]/'manifests/candidate_v1'
    index=json.loads((root/'manifest_index.json').read_text())
    for relative,digest in index['files'].items():
        assert sha256(root.parents[1]/relative)==digest
    for tissue in ['BRCA','LUAD']:
        pools={name:pd.read_csv(root/tissue/(name+'.csv')) for name in ['A','S','E','normal_reference']}
        assert_disjoint(pools)
        for path in (root/tissue/'draws').glob('*.csv'):
            frame=pd.read_csv(path)
            assert set(frame.patient_id).issubset(set(pools['A'].patient_id))
            assert len(frame)==int(path.stem.split('_')[0][1:])
        for seed in range(2001,2006):
            halves={str(h):pd.read_csv(root/tissue/'silver_halves'/f'seed{seed}_half{h}.csv') for h in [1,2]}
            assert_disjoint(halves)
            assert set().union(*(set(h.patient_id) for h in halves.values()))==set(pools['S'].patient_id)
        assert_disjoint({name:pd.read_csv(root/tissue/(name+'.csv')) for name in ['normal_control_reference','normal_control_A','normal_control_E']})
