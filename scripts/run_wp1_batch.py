"""Run only the 26 frozen WP1 diagnostics, with bounded local concurrency.

Resume verifies completed output hashes. Failed/interrupted raw attempts are
retained and require an explicit --retry-failed flag; settings never change.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import sha256
from smallregnet.workflow import diagnostic_jobs
from run_wp1_inference import verify_snapshot


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--phase',choices=['core','full'],default='core',help='Core: one split-half pair per tissue; full: original 26-job diagnostic plan')
    args=p.parse_args()
    if not 1<=args.workers<=4:raise ValueError('At most four 4-worker inference jobs permitted')
    verify_snapshot(allow_record=True)
    plan=diagnostic_jobs(json.loads((ROOT/'docs/wp1_v2/diagnostic_plan.json').read_text()),args.phase)
    plan.sort(key=lambda j:(0 if j['study']=='main' and j['job']=='prior' else 1 if j['job']=='silver' else 2 if j['job']=='prior' else 3,j['cancer'],j['job']))
    batch=ROOT/'outputs/wp1_v2/batch'
    batch.mkdir(parents=True,exist_ok=True)
    lock=threading.Lock()
    states={}
    def update(key,value):
        with lock:
            states[key]=value
            temp=batch/'status.tmp'
            temp.write_text(json.dumps({'updated_utc':datetime.now(timezone.utc).isoformat(),'phase':args.phase,'expected_jobs':len(plan),'jobs':states},indent=2)+'\n')
            temp.replace(batch/'status.json')
    def execute(job):
        key='/'.join([job['cancer'],job['study'],job['job']])
        base=ROOT/'outputs/wp1_v2'/key/'shards_2000/shard_0000'
        attempts=sorted(base.glob('attempt_*')) if base.exists() else []
        for attempt in reversed(attempts):
            success=attempt/'success.json'
            if success.exists():
                saved=json.loads(success.read_text())
                for name,digest in saved['output_hashes'].items():
                    if sha256(attempt/name)!=digest:raise ValueError(f'Output hash changed: {attempt/name}')
                update(key,{'status':'complete','output':str(attempt.relative_to(ROOT)),'seconds':saved['seconds'],'reused':True})
                return
        if attempts and not args.retry_failed:
            update(key,{'status':'existing_incomplete_attempt','output':str(attempts[-1].relative_to(ROOT))})
            return
        attempt_number=(max(int(p.name.split('_')[-1]) for p in attempts)+1) if attempts else 1
        log=batch/(key.replace('/','_')+f'_attempt_{attempt_number:02d}.log')
        cmd=[sys.executable,str(ROOT/'scripts/run_wp1_inference.py'),'--cancer',job['cancer'],'--study',job['study'],
             '--job',job['job'],'--shard-size','2000','--attempt',str(attempt_number)]
        start=time.monotonic()
        with log.open('x') as handle:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
            update(key,{'status':'running','pid':process.pid,'log':str(log.relative_to(ROOT)),'started_utc':datetime.now(timezone.utc).isoformat()})
            code=process.wait()
        output=base/f'attempt_{attempt_number:02d}'
        update(key,{'status':'complete' if code==0 else 'failed','returncode':code,'seconds':time.monotonic()-start,
                    'output':str(output.relative_to(ROOT)),'log':str(log.relative_to(ROOT))})
        print(key,'completed' if code==0 else 'FAILED',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute,job):job for job in plan}
        for future in as_completed(futures):
            try:future.result()
            except Exception as exc:
                job=futures[future];key='/'.join([job['cancer'],job['study'],job['job']])
                update(key,{'status':'failed','error':str(exc)})
                print(key,type(exc).__name__,str(exc),flush=True)
    failures=[key for key,value in states.items() if value['status']!='complete']
    print('WP1 diagnostics finished; incomplete:',failures,flush=True)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
