import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_wp1_inference import verify_snapshot


def test_verify_snapshot_succeeds_on_current_reference_environment():
    cfg, index = verify_snapshot(allow_record=False)
    assert cfg['status'] == 'WP1_diagnostic_inference_authorized'
    assert cfg['pyhlicorn']['commit'] == 'a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda'
    assert 'config_sha256' in index


def test_comblicorn_native_kernel_synthetic_execution():
    from pyhlicorn.cpylibs import comblicorn
    coact = np.array([1, 0], dtype=np.int32)
    corep = np.array([0, 1], dtype=np.int32)
    gene = np.array([1, -1], dtype=np.int32)
    res = np.zeros(1, dtype=np.float64)
    ia = np.zeros(1, dtype=np.int32)
    ir = np.zeros(1, dtype=np.int32)
    res, ia, ir = comblicorn.combLicorn(coact, 1, corep, 1, gene, 2, res, ia, ir)
    assert len(res) == 1
    assert res[0] == 0.0
    assert ia[0] == 1
    assert ir[0] == 1


def test_verify_snapshot_rejects_altered_python_source(tmp_path):
    prov = json.loads((ROOT / 'docs/wp1/software_provenance.json').read_text())
    # Alter the expected hash of the first file
    prov['pyhlicorn']['files'][0]['installed_sha256'] = '0' * 64
    fake_prov = tmp_path / 'software_provenance.json'
    fake_prov.write_text(json.dumps(prov))

    with pytest.raises(ValueError, match='Installed pyHLicorn changed'):
        verify_snapshot(allow_record=False, provenance_path=fake_prov)


def test_verify_snapshot_rejects_altered_c_source(tmp_path, monkeypatch):
    prov = json.loads((ROOT / 'docs/wp1/software_provenance.json').read_text())
    # Alter the expected hash of comblicorn.c in files
    for entry in prov['pyhlicorn']['files']:
        if entry['file'] == 'pyhlicorn/cpylibs/comblicorn.c':
            entry['installed_sha256'] = '0' * 64
    fake_prov = tmp_path / 'software_provenance.json'
    fake_prov.write_text(json.dumps(prov))

    with pytest.raises(ValueError, match='Installed pyHLicorn changed'):
        verify_snapshot(allow_record=False, provenance_path=fake_prov)


def test_office_provenance_recording_and_validation(tmp_path):
    prov = json.loads((ROOT / 'docs/wp1/software_provenance.json').read_text())
    # Simulate an environment where the native binary name is not in base software_provenance
    prov['pyhlicorn']['native_files'] = {'cpylibs/comblicorn.some_other_platform.so': 'fake_hash'}
    fake_prov = tmp_path / 'software_provenance.json'
    fake_prov.write_text(json.dumps(prov))

    # 1. Without allow_record, it must fail-closed because binary is unknown
    with pytest.raises(ValueError, match='not in verified build provenance'):
        verify_snapshot(allow_record=False, provenance_path=fake_prov)

    # 2. With allow_record=True, it records the build provenance
    cfg, index = verify_snapshot(allow_record=True, provenance_path=fake_prov)
    office_prov_file = tmp_path / 'office_software_provenance.json'
    assert office_prov_file.exists()
    recorded = json.loads(office_prov_file.read_text())
    assert 'native_files' in recorded
    assert recorded['pyhlicorn_commit'] == 'a9b1f5ca4e0164a6a4f73306bb7cf36bed736cda'

    # 3. Subsequent verification without allow_record now passes
    cfg2, index2 = verify_snapshot(allow_record=False, provenance_path=fake_prov)
    assert cfg2['status'] == cfg['status']

    # 4. Tampering with the recorded binary hash triggers validation failure
    for k in recorded['native_files']:
        recorded['native_files'][k] = 'corrupted_hash'
    office_prov_file.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match='Installed native pyHLicorn binary changed'):
        verify_snapshot(allow_record=False, provenance_path=fake_prov)
