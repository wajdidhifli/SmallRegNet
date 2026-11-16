"""Finish the current finite diagnostic workflow when its batch exits.

Writes a local report only. No notifications, scheduling, or comparative runs.
"""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]


def main():
    expected=len(json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text()))
    runtime=ROOT/'outputs/wp1_v2/batch'
    deadline=time.monotonic()+24*3600
    while time.monotonic()<deadline:
        state=json.loads((runtime/'status.json').read_text())
        jobs=state['jobs']
        if len(jobs)==expected and all(v['status']!='running' for v in jobs.values()):
            failures={k:v for k,v in jobs.items() if v['status']!='complete'}
            if failures:
                (runtime/'finalization_failed.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
                    'reason':'Incomplete diagnostic jobs; no report labelled complete','jobs':failures},indent=2)+'\n')
                raise SystemExit(1)
            with (runtime/'summary.log').open('a') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts/summarize_wp1.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            (runtime/'finalized.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
                'diagnostic_jobs':expected,'report':'docs/wp1_v2/diagnostic_results.md',
                'comparative_adaptation_started':False},indent=2)+'\n')
            print('WP1 diagnostic results saved; comparative adaptation remains gated.',flush=True)
            return
        time.sleep(15)
    raise TimeoutError('Diagnostic workflow did not finish within 24 hours; inspect retained logs')


if __name__=='__main__':main()
