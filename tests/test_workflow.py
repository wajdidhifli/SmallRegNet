import json
from pathlib import Path
import pytest
from smallregnet.workflow import diagnostic_jobs


def test_core_plan_keeps_same_tissue_controls_and_first_fixed_half_split_only():
    root=Path(__file__).resolve().parents[1]
    plan=json.loads((root/'docs/wp1_v2/diagnostic_plan.json').read_text())
    core=diagnostic_jobs(plan)
    assert len(core)==10 and len(diagnostic_jobs(plan,'full'))==26
    for tissue in ['BRCA','LUAD']:
        jobs=[j for j in core if j['cancer']==tissue]
        assert len(jobs)==5
        assert {(j['study'],j['job']) for j in jobs}=={
            ('main','prior'),('main','silver'),('main','silver_seed2001_half1'),
            ('main','silver_seed2001_half2'),('normal_control','prior')}
    with pytest.raises(ValueError):diagnostic_jobs(plan,'unrecognized')
