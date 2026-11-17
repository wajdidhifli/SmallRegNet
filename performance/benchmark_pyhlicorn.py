"""Small, deterministic differential/timing cases; never writes study outputs."""
import argparse
import contextlib
import cProfile
import hashlib
import importlib
import io
import itertools
import json
from pathlib import Path
import pstats
import sys
import time
import numpy as np
import pandas as pd


def make_case(name):
    if name=='pairs':
        kernel=importlib.import_module('pyhlicorn.during_inference.__comblicorn')
        rng=np.random.default_rng(41)
        groups_a=[[i] for i in range(96)]+[[]]
        groups_r=[[i+200] for i in range(80)]+[[]]
        a=rng.integers(-1,2,(97,30),dtype=np.int32);a[-1]=0
        r=rng.choice(np.array([-1,0,2],np.int32),(81,30));r[-1]=0
        g=rng.integers(-1,2,30,dtype=np.int32)
        return lambda:kernel.select_disjoint(a.ravel(),groups_a,r.ravel(),groups_r,g,100,block_pairs=128)
    if name=='screen':
        from pyhlicorn.core.oneGeneHlicorn import oneGeneHlicorn
        from pyhlicorn.pre_inference.candidate_store import MemoryCandidateSets
        rng=np.random.default_rng(51)
        reg=rng.integers(-1,2,(160,30),dtype=np.int8)
        items=MemoryCandidateSets([f'r{i}' for i in range(160)],{
            1:np.arange(160,dtype=np.uint16).reshape(-1,1),
            2:np.asarray(list(itertools.combinations(range(160),2)),dtype=np.uint16)})
        bit=np.concatenate([reg==1,reg==-1],axis=1).T
        return lambda:oneGeneHlicorn('g',reg[0],reg,items,bit,1/3,reg.T.astype(float),reg[0].astype(float),100,None,False)
    if name=='source_one_gene':
        from pyhlicorn import HLicorn
        root=Path(__file__).resolve().parents[1]
        folder=root/'data/processed/wp1_v2/BRCA/normal_control/prior'
        expression=pd.read_csv(folder/'expression.csv',index_col=0)
        discrete=pd.read_csv(folder/'discrete.csv',index_col=0)
        tfs=(folder/'tfs.txt').read_text().splitlines()
        gene=(folder/'targets.txt').read_text().splitlines()[:1]
        def run():
            model=HLicorn(min_gene_support=.1,min_coreg_support=.1,max_coreg=2,search_thresh=1/3,nGRN=100,verbose=False,memory_budget='16GB')
            model.setLinearModel('lm');model.setSequential()
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                result=model.fit(numerical_expression=expression,tf_list=tfs,discrete_expression=discrete,gene_list=gene,collect=True)
            return result.GRN
        return run
    raise ValueError(name)


def fingerprint(result):
    if isinstance(result,pd.DataFrame):text=result.to_json(orient='split',double_precision=15)
    else:text=json.dumps([a.tolist() for a in result],separators=(',',':'))
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',required=True,type=Path)
    p.add_argument('--case',choices=['pairs','screen','source_one_gene'],required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(args.package.resolve()))
    import pyhlicorn
    if not Path(pyhlicorn.__file__).resolve().is_relative_to(args.package.resolve()):raise RuntimeError('Wrong package imported')
    run=make_case(args.case)
    if args.profile:
        profiler=cProfile.Profile();profiler.runcall(run)
        profiler.dump_stats(str(args.out)+'.prof')
        with Path(str(args.out)+'.profile.txt').open('w') as f:pstats.Stats(profiler,stream=f).sort_stats('cumulative').print_stats(18)
    seconds=[];digests=[]
    for _ in range(args.repeats):
        start=time.perf_counter();result=run();seconds.append(time.perf_counter()-start);digests.append(fingerprint(result))
    report={'case':args.case,'package':str(args.package.resolve()),'seconds':seconds,
            'median_seconds':float(np.median(seconds)),'result_hashes':digests,'result_rows':len(result)}
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
