"""Bounded pyHLicorn resource diagnostics at one candidate configuration; no GRNs."""
import argparse
import json
from pathlib import Path
import sys
import time
import pandas as pd
from pyhlicorn import profile_candidates
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from smallregnet.provenance import json_once

p=argparse.ArgumentParser()
p.add_argument('tissue',choices=['BRCA','LUAD'])
p.add_argument('study',choices=['main','normal_control'])
a=p.parse_args()
base=ROOT/'data/processed/inference_inputs'/a.tissue/a.study
start=time.monotonic()
result=profile_candidates(expression=pd.read_csv(base/'reference_expression.csv',index_col=0),
    discrete=pd.read_csv(base/'reference_discrete.csv',index_col=0),
    tfs=(base/'tfs.txt').read_text().splitlines(),supports=[.1],min_gene_support=.1,max_coreg=3,
    timeout_per_cell=10.,max_candidates_per_cell=5_000_000)
record={'elapsed_seconds':time.monotonic()-start,'no_GRN_inference':True,
        'resource_caps':{'seconds_per_cell':10,'candidates_per_cell':5000000},
        'profile':json.loads(result.to_json(orient='records'))}
json_once(ROOT/'docs/wp1'/f'profile_{a.tissue}_{a.study}.json',record)
print(result.to_string(index=False))
