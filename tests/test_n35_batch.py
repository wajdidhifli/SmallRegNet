import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_remaining_n35 import jobs,complete


def test_batch_has_twenty_main_draws_and_two_unique_controls():
    plan=jobs()
    assert len(plan)==len(set(plan))==22
    assert sum(study=='main' for _,study,_ in plan)==20
    assert all(seed==1001 for _,study,seed in plan if study=='normal_control')


def test_partial_attempt_is_not_silently_overwritten(tmp_path):
    with pytest.raises(ValueError,match='Incomplete'):
        complete(tmp_path,'tuning','config','reference')


def test_later_attempt_can_resume_without_deleting_earlier_failure(tmp_path):
    from run_remaining_n35 import latest_attempt
    assert latest_attempt(tmp_path).name=='attempt_01'
    first=tmp_path/'attempt_01';first.mkdir();(first/'failure.json').write_text('{}')
    second=tmp_path/'attempt_02';second.mkdir()
    assert latest_attempt(tmp_path)==second and (first/'failure.json').exists()
