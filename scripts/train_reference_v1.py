"""Source-only reference VAE fitting; no A/S/E expression or adapted models.

One explicit tissue/control per invocation. Inputs and attempts are immutable.
Numerical settings are recorded before fitting, independent of tumor outcomes.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.reference_models import ReferenceVAE, fit_reference
from smallregnet.provenance import sha256, json_once
from smallregnet.cohorts import assert_same_tissue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tissue', required=True, choices=['BRCA','LUAD'])
    parser.add_argument('--study', default='main', choices=['main','normal_control'])
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/n35_pilot_candidate_v1.json')
    parser.add_argument('--preflight', type=Path, default=ROOT/'docs/wp1_v2/n35_preflight_v1.json')
    parser.add_argument('--series', choices=['reference_v1', 'reference_v2', 'reference_free_diagnostic_v1', 'reference_optimizer_diagnostic_v1', 'reference_optimizer_free_diagnostic_v1', 'reference_corrected_v1', 'reference_pairs_cap_v1', 'reference_pairs_cap_masked_encoder_v1'], default='reference_v1')
    parser.add_argument('--encoder-mode', choices=['masked', 'free'], help='Recorded source-only diagnostic override; does not change the adopted protocol')
    parser.add_argument('--vae-estimator', choices=['sampled','analytic'])
    parser.add_argument('--noise-optimizer', choices=['adam','profiled_mle'])
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error('Attempt must be positive')
    cfg_file = args.config.resolve()
    cfg = json.loads(cfg_file.read_text())
    settings = dict(cfg['reference_training'])
    if args.encoder_mode is not None:
        if args.series not in ('reference_free_diagnostic_v1', 'reference_optimizer_free_diagnostic_v1',
                               'reference_pairs_cap_masked_encoder_v1'):
            raise ValueError('Encoder overrides require a separate diagnostic output series')
        settings['encoder_mode'] = args.encoder_mode
    if args.vae_estimator is not None or args.noise_optimizer is not None:
        if args.series not in ('reference_optimizer_diagnostic_v1', 'reference_optimizer_free_diagnostic_v1'):
            raise ValueError('Optimization changes require a separate diagnostic series')
        settings['vae_estimator'] = args.vae_estimator or 'sampled'
        settings['noise_optimizer'] = args.noise_optimizer or 'adam'
    preflight = json.loads(args.preflight.read_text())
    if preflight['config_sha256'] != sha256(cfg_file):
        raise ValueError('Configuration differs from preflight; make a new version')
    entry = preflight['studies'][f'{args.tissue}/{args.study}']
    node_path = (ROOT/cfg.get('node_index','manifests/adaptation_v1/index.json')).parent/args.tissue/args.study/'nodes.json'
    if sha256(node_path) != entry['node_manifest_sha256']:
        raise ValueError('Node manifest differs from preflight')
    nodes = json.loads(node_path.read_text())
    prior_path = ROOT/nodes['source_prior']
    if sha256(prior_path) != nodes['source_sha256']:
        raise ValueError('Changed source prior')
    folder = ROOT/'data/processed/wp1_v2'/args.tissue/args.study/'prior'
    for name, digest in entry['source_expression_hashes'].items():
        if sha256(folder/name) != digest:
            raise ValueError('Changed source input')
    pool_name = 'normal_reference' if args.study == 'main' else 'normal_control_reference'
    manifest_file = ROOT/'manifests/wp1_v2'/args.tissue/(pool_name+'.csv')
    frozen = json.loads((ROOT/'manifests/wp1_v2/freeze_index.json').read_text())
    if sha256(manifest_file) != frozen['files'][str(manifest_file.relative_to(ROOT))]:
        raise ValueError('Changed source patient manifest')
    manifest = pd.read_csv(manifest_file)
    assert_same_tissue(manifest, args.tissue, normal=True)
    if args.tissue == 'BRCA' and not manifest.sex.eq('Female').all():
        raise ValueError('BRCA source must be female only')
    if manifest.patient_id.duplicated().any():
        raise ValueError('Duplicate source donor')
    expression = pd.read_csv(folder/'expression.csv', index_col=0)
    if expression.columns.tolist() != manifest.sample_id.tolist():
        raise ValueError('Source expression and donor manifest order differ')
    prior = pd.read_csv(prior_path, index_col=0).loc[nodes['targets'], nodes['regulators']]
    r = torch.tensor(expression.loc[nodes['regulators']].T.to_numpy(), dtype=torch.float32)
    x = torch.tensor(expression.loc[nodes['targets']].T.to_numpy(), dtype=torch.float32)
    model = ReferenceVAE(torch.tensor(prior.to_numpy(), dtype=torch.float32),
                         prior_std=settings['prior_std'], observation_std=settings['initial_observation_std'],
                         encoder_mode=settings['encoder_mode'])
    torch.set_num_threads(settings['torch_threads'])
    destination = ROOT/'outputs'/args.series/args.tissue/args.study/f'attempt_{args.attempt:02d}'
    destination.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    # Record actual implementation content, not merely its commit label.
    source_files = ['src/smallregnet/reference_models.py', 'scripts/train_reference_v1.py']
    json_once(destination/'started.json', {
        'scope': 'reference_normal_only_no_adaptation_or_comparison',
        'started_utc': datetime.now(timezone.utc).isoformat(), 'commit': commit,
        'config_sha256': sha256(cfg_file), 'settings': settings,
        'diagnostic_encoder_override': args.encoder_mode,
        'code_sha256': {f: sha256(ROOT/f) for f in source_files},
        'node_manifest_sha256': sha256(node_path), 'prior_sha256': sha256(prior_path),
        'source_manifest_sha256': sha256(manifest_file),
        'source_expression_sha256': sha256(folder/'expression.csv'),
        'patients': len(manifest), 'target_order': nodes['targets'], 'TF_order': nodes['regulators'],
        'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'command': sys.argv})
    try:
        with (destination/'training.log').open('x', buffering=1) as log:
            def progress(step, terms):
                if step == 1 or step % 100 == 0:
                    line = json.dumps({'step': step, 'elapsed_seconds': time.monotonic()-start, **terms})
                    log.write(line+'\n'); print(line, flush=True)
            history = fit_reference(model, x, r, steps=settings['steps'],
                learning_rate=settings['learning_rate'], seed=settings['seed'],
                beta_schedule=np.concatenate([np.linspace(0, 1, 200), np.ones(settings['steps']-200)]),
                progress=progress, vae_estimator=settings.get('vae_estimator','sampled'),
                noise_optimizer=settings.get('noise_optimizer','adam'))
        model.eval()
        weights = model.learned_weights().detach().numpy()
        variance = float(model.observation_variance.detach())
        if not np.isfinite(weights).all() or not np.isfinite(variance) or variance <= 0:
            raise FloatingPointError('Invalid trained reference output')
        with (destination/'model.pt').open('xb') as handle:
            torch.save(model.state_dict(), handle)
        pd.DataFrame(weights, index=nodes['targets'], columns=nodes['regulators']).to_csv(destination/'decoder_weights.csv')
        json_once(destination/'history.json', history)
        json_once(destination/'success.json', {
            'finished_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.monotonic()-start,
            'observation_variance': variance, 'interpretation': 'source-only fit, no study performance claim',
            'output_hashes': {p.name: sha256(p) for p in destination.iterdir() if p.is_file()}})
        print('Reference fit complete:', destination, flush=True)
    except BaseException:
        json_once(destination/'failure.json', {'seconds': time.monotonic()-start, 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
