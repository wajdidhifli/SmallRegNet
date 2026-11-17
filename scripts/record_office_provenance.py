"""Record and verify the office host's pyHLicorn native build provenance.

Verifies pinned Git commit, 27 Python sources, and C source before recording
the host's compiled native binary hash into docs/wp1/office_software_provenance.json.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_wp1_inference import verify_snapshot


def main():
    cfg, index = verify_snapshot(allow_record=True)
    print('Office execution environment verified against pinned pyHLicorn sources.', flush=True)


if __name__ == '__main__':
    main()
