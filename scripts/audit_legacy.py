"""WP0 only: read legacy artifacts; write evidence in a separate output folder.

No network inference, training sweeps, or edits to the original repositories.
Pickle replay is restricted to the supplied local research cache.
"""
import argparse
import ast
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
from datetime import datetime, timezone

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/smallregnet-mpl')
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def command(*args):
    p = subprocess.run(args, capture_output=True, text=True)
    return dict(command=list(args), returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)


def entries(path):
    """Stream individual objects from the supplied top-level GRN JSON array."""
    decoder = json.JSONDecoder()
    with path.open() as f:
        buf = ''
        while '"GRN"' not in buf:
            chunk = f.read(65536)
            if not chunk:
                raise ValueError('Missing GRN array')
            buf += chunk
        buf = buf[buf.index('[', buf.index('"GRN"')) + 1:]
        while True:
            buf = buf.lstrip(' \n\r\t,')
            if buf.startswith(']'):
                return
            try:
                obj, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                chunk = f.read(65536)
                if not chunk:
                    raise ValueError('Incomplete GRN array')
                buf += chunk
                continue
            yield obj
            buf = buf[end:]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('/Users/wajdi.dhifli/Desktop/GitHub/GRaPE_script'))
    parser.add_argument('--out', type=Path, default=Path('docs/audit'))
    args = parser.parse_args()
    root, out = args.source.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError('Audit output must be outside the source repository')
    out.mkdir(parents=True, exist_ok=True)
    env = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
               python=sys.version, executable=sys.executable, platform=platform.platform(),
               machine=platform.machine(), cpu_count=os.cpu_count(), torch_threads=torch.get_num_threads(),
               packages={d.metadata['Name']: d.version for d in metadata.distributions()},
               source_git=command('git', '-C', str(root), 'rev-parse', 'HEAD'),
               source_status=command('git', '-C', str(root), 'status', '--short'),
               source_log=command('git', '-C', str(root), 'log', '-8', '--oneline'),
               cli=command('pyhlicorn', '--version'), cli_help=command('pyhlicorn', '--help'))
    (out / 'environment.json').write_text(json.dumps(env, indent=2))
    paths = sorted(p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts
                   and '__pycache__' not in p.parts and p.name != '.DS_Store')
    local = Path(__file__).resolve().parents[1] / 'legacy'
    paths += sorted(p for p in local.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != '.DS_Store')
    with (out / 'file_manifest.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'bytes', 'sha256'])
        writer.writeheader()
        for p in paths:
            writer.writerow(dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)))
    print('Hashed', len(paths), 'files', flush=True)
    notebook = json.loads((root / 'result_real_data.ipynb').read_text())
    cells = []
    for i, c in enumerate(notebook['cells']):
        cells.append(dict(cell=i, type=c['cell_type'], execution=c.get('execution_count'),
                          source=''.join(c['source'])))
    (out / 'real_notebook_cells.json').write_text(json.dumps(cells, indent=2))
    frames, data = {}, {}
    for tissue in ['breast', 'bladder']:
        for kind in ['regulators', 'targets']:
            key = tissue + '_' + kind
            p = root / 'matrices_expression_memoire' / (key + '.csv')
            frame = pd.read_csv(p, index_col=0)
            frames[key] = frame
            data[key] = dict(shape=list(frame.shape), duplicate_ids=int(frame.index.duplicated().sum()),
                duplicate_columns=int(frame.columns.duplicated().sum()), missing=int(frame.isna().sum().sum()),
                first_ids=frame.index[:3].astype(str).tolist(),
                unique_sample_ids=int(frame.index.nunique()),
                patient_count=None,
                patient_id_note='UUID sample IDs; a sample-to-patient map is required')
        data[tissue + '_pair_aligned'] = frames[tissue+'_regulators'].index.equals(frames[tissue+'_targets'].index)
    (out / 'data_summary.json').write_text(json.dumps(data, indent=2))
    netinfo = {}
    for tissue in ['breast', 'bladder']:
        targets, tfs, count = set(), set(), 0
        for e in entries(root / 'Breast_Bladder_GRNs' / (tissue + '_GRN.json')):
            targets.add(e['Target']); tfs.update(e.get('coact') or []); tfs.update(e.get('corep') or []); count += 1
        netinfo[tissue] = dict(targets=sorted(targets), tfs=sorted(tfs), records=count)
    regs = sorted(set(frames['breast_regulators']) & set(frames['bladder_regulators']) & set(netinfo['breast']['tfs']) & set(netinfo['bladder']['tfs']))
    tgts = sorted(set(frames['breast_targets']) & set(frames['bladder_targets']) & set(netinfo['breast']['targets']) & set(netinfo['bladder']['targets']))
    ri, ti = {r:i for i,r in enumerate(regs)}, {t:i for i,t in enumerate(tgts)}
    weights = {}
    for tissue in ['breast', 'bladder']:
        W = np.zeros((len(regs), len(tgts)))
        for e in entries(root / 'Breast_Bladder_GRNs' / (tissue + '_GRN.json')):
            j = ti.get(e['Target'])
            if j is None: continue
            for names, coefs, coop, repress in [('coact','Coef_Acts','Coef_coActs',False), ('corep','Coef_Reps','Coef_coReps',True)]:
                names = e.get(names) or []; coef = e.get(coefs) or []; coop = e.get(coop)
                share = coop / len(names) if coop is not None and names else 0.
                for tf, w in zip(names, coef):
                    if tf in ri: W[ri[tf], j] += (-abs(w) if repress else w) + share
        weights[tissue] = W
    W0, WT = weights['breast'], weights['bladder']
    (out / 'network_summary.json').write_text(json.dumps(dict(shape=list(W0.shape),
        source_records={t:netinfo[t]['records'] for t in netinfo}, regulators=regs, targets=tgts,
        prior_density=float((W0 != 0).mean()), silver_density=float((WT != 0).mean())), indent=2))
    # Execute only the original metric definitions, without package/import side effects.
    tree = ast.parse((root / 'grn_compare.py').read_text())
    names = ['_aupr','_wcorr','_density','_gained','_lost','_frob','_cos']
    ns = dict(np=np, pearsonr=pearsonr, average_precision_score=average_precision_score, _TOL=1e-6)
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), str(root/'grn_compare.py'), 'exec'), ns)
    saved = pd.read_csv(root / 'tabs/results_real/recovery_encoder_z_N.csv')
    rows = []
    for _, row in saved[saved.N == 35].iterrows():
        tag = (row.encoder + '_' + row.z).replace('=','').replace('.','')
        folder = root / 'cache/results_real' / ('enc_' + tag)
        method = ''.join(c if c.isalnum() else '_' for c in row.method)
        files = list(folder.glob('delta_'+method+'_N35_*.pkl'))
        if len(files) != 1: raise ValueError((row.method, files))
        with files[0].open('rb') as f: delta = pickle.load(f)
        Wa = W0 + np.asarray(delta, float)
        replay = {m[1:]: ns[m](Wa, W0, WT) for m in names}
        replay['frob_rel'] = replay.pop('frob')
        errors = {k: abs(float(row[k]) - float(v)) for k,v in replay.items() if k in row.index}
        rows.append(dict(encoder=row.encoder, z=row.z, method=row.method, N=35,
                         cache=str(files[0]), **replay, max_abs_error=max(errors.values())))
        print('Replayed', row.encoder, row.z, row.method, 'APnorm', replay['aupr'], flush=True)
    pd.DataFrame(rows).to_csv(out/'replayed_N35.csv', index=False)
    vae = load_module('audit_vae', root/'smallRegNet/src/models/variational_autoencoder.py')
    fen = load_module('audit_fen', root/'smallRegNet/src/finetune_en.py')
    torch.manual_seed(9)
    w = torch.tensor([[1.,0.],[0.,-1.],[.5,.5]])
    model = vae.SmallRegNetVAE(w, (w != 0).float())
    x, r = torch.randn(8,3), torch.randn(8,2)
    rec, mu, lv = model(x)
    loss, _, _ = model.elbo_loss(rec,x,mu,lv,r)
    loss.backward()
    before = model.log_sigma_obs.item()
    grad_none = model.log_sigma_obs.grad is None
    torch.optim.Adam(model.parameters(),lr=.01).step()
    checks = dict(noise_gradient_is_none=grad_none, noise_before=before, noise_after=model.log_sigma_obs.item(),
        no_signal_flagged=fen._select_flagged(np.zeros(10),.5)[0],
        constant_prediction_APnorm=ns['_aupr'](np.zeros((2,3)),w.T.numpy(),w.T.numpy()),
        perfect_prediction_APnorm=ns['_aupr'](w.T.numpy(),w.T.numpy(),w.T.numpy()),
        empty_truth_APnorm=str(ns['_aupr'](np.zeros((2,3)),np.zeros((2,3)),np.zeros((2,3)))))
    (out/'behavior_checks.json').write_text(json.dumps(checks,indent=2))
    print('Completed WP0 evidence:',out,flush=True)


if __name__ == '__main__':
    main()
