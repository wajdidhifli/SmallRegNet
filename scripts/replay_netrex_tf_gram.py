"""Replay a completed final NetREX fit with the opt-in TF Gram kernel."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.netrex import load_adapter
from smallregnet.provenance import json_once, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_native_fit', type=Path)
    parser.add_argument('replay_directory', type=Path)
    args = parser.parse_args()
    original = args.original_native_fit
    replay = args.replay_directory
    start = json.loads((original/'started.json').read_text())
    success = json.loads((original/'success.json').read_text())
    if start.get('palm_a_kernel', 'upstream') != 'upstream' or start['native_bootstraps'] != 2:
        raise ValueError('Expected an upstream two-bootstrap baseline')
    for path, digest in success['output_hashes'].items():
        if sha256(original/path) != digest:
            raise ValueError(f'Baseline output changed: {path}')
    config = json.loads((ROOT/'configs/n35_pairs_cap_followup_v1.json').read_text())
    upstream = ROOT/config['netrex']['source']
    if sha256(upstream) != start['upstream_sha256']:
        raise ValueError('Baseline used a different upstream source')
    adapter = load_adapter(upstream, tf_gram=True)
    baseline = pd.read_csv(original/'native_ranks.csv', index_col=0)
    replay.mkdir(parents=True, exist_ok=False)
    np.random.seed(start['seed'])
    begin = time.monotonic()
    with (replay/'solver.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        model = adapter(original/'expression.tsv', original/'prior.tsv', IterNum=start['iterations'])
        model.NumEdge_Keep(start['retention'])
        model.NumEdge_Total(start['total_edge_ratio'])
        model.NetREX_BootStrap()
    ranks = pd.DataFrame(np.asarray(model.SRankFinal), index=model.Genename, columns=model.TFname)
    if not ranks.index.equals(baseline.index) or not ranks.columns.equals(baseline.columns):
        raise ValueError('Replay node order differs')
    ranks.to_csv(replay/'native_ranks.csv')
    seconds = time.monotonic() - begin
    new, old = ranks.to_numpy(), baseline.to_numpy()
    if not np.isfinite(new).all() or (new < 0).any():
        raise ValueError('Replay ranks are invalid')
    report = {
        'baseline': str(original),
        'baseline_success_sha256': sha256(original/'success.json'),
        'upstream_sha256': sha256(upstream),
        'adapter_sha256': sha256(ROOT/'src/smallregnet/netrex.py'),
        'replay_ranks_sha256': sha256(replay/'native_ranks.csv'),
        'baseline_seconds': success['seconds'],
        'tf_gram_seconds': seconds,
        'speedup': success['seconds']/seconds,
        'exact_rank_match': bool(np.array_equal(new, old)),
        'changed_rank_cells': int(np.count_nonzero(new != old)),
        'changed_support_cells': int(np.count_nonzero((new > 0) != (old > 0))),
        'max_absolute_rank_change': float(np.max(np.abs(new-old))),
    }
    json_once(replay/'comparison.json', report)
    print(json.dumps(report, indent=2))
    if not report['exact_rank_match']:
        raise SystemExit('Replay differs from the original ranks. Review before using the optimized kernel.')


if __name__ == '__main__':
    main()
