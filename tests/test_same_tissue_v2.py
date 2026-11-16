import json
from pathlib import Path
import pandas as pd
import pytest
from smallregnet.cohorts import assert_same_tissue,assert_disjoint
from smallregnet.provenance import sha256

ROOT=Path(__file__).resolve().parents[1]


def test_cross_tissue_is_rejected_even_with_a_forged_filename_label():
    frame=pd.read_csv(ROOT/'manifests/wp1_v2/BRCA/normal_reference.csv')
    frame.loc[0,'primary disease or tissue']='Lung'
    with pytest.raises(ValueError,match='Cross-tissue'):assert_same_tissue(frame,'BRCA',normal=True)


def test_cross_tissue_transfer_cannot_reuse_a_different_tissue_reference():
    lung=pd.read_csv(ROOT/'manifests/wp1_v2/LUAD/normal_reference.csv')
    with pytest.raises(ValueError):assert_same_tissue(lung,'BRCA',normal=True)


def test_v2_frozen_jobs_are_same_tissue_and_sex_matched():
    index=json.loads((ROOT/'manifests/wp1_v2/freeze_index.json').read_text())
    assert sha256(ROOT/index['config'])==index['config_sha256']
    for name,digest in index['files'].items():assert sha256(ROOT/name)==digest
    plan=json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text())
    assert len(plan)==26
    for job in plan:
        frame=pd.read_csv(ROOT/job['manifest'])
        assert_same_tissue(frame,job['cancer'],normal=job['job']=='prior')
        assert frame.tissue.eq(job['tissue']).all()
        if job['cancer']=='BRCA':assert frame.sex.eq('Female').all()
        assert sha256(ROOT/job['features'])==job['features_sha256']
    for cancer in ['BRCA','LUAD']:
        base=ROOT/'manifests/wp1_v2'/cancer
        assert_disjoint({name:pd.read_csv(base/(name+'.csv')) for name in ['A','S','E','normal_reference']})
        assert_disjoint({name:pd.read_csv(base/(name+'.csv')) for name in ['normal_control_A','normal_control_E','normal_control_reference']})


def test_projection_ignores_unscorable_candidates_without_changing_edge_universe():
    from smallregnet.network_inputs import project_best_candidates
    weights=project_best_candidates([{'Target':'g','R2':None,'RMSE':None}],['g'],['tf'])
    assert weights.shape==(1,1) and weights.iloc[0,0]==0.
