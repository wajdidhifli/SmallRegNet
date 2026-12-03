"""Run the first draw or the planned sample-size panel on frozen pairs-cap networks."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from run_remaining_n35 import complete
from run_wp1_inference import verify_frozen_inputs
from smallregnet.pairs_cap import EXTENDED_SIZES, SAMPLE_SIZES, cached_network, draw_key, draw_plan, extended_jobs, panel_jobs, tumor_repeat_jobs
from smallregnet.provenance import json_once, sha256
from smallregnet.reference_registry import registered_reference

PANEL = ROOT/'outputs/pairs_cap_panel_v1'


def successful_attempt(base):
    attempts = sorted(base.glob('attempt_*'), key=lambda p: int(p.name.split('_')[-1]))
    return next((p for p in reversed(attempts) if (p/'success.json').is_file()), None)


def next_attempt(base, retry):
    attempts = [int(p.name.split('_')[-1]) for p in base.glob('attempt_*')]
    if attempts and not retry:
        raise ValueError(f'Incomplete attempts preserved in {base}. Inspect the logs before using --retry-incomplete.')
    return max(attempts, default=0) + 1


def run_panel(args):
    config = ROOT/'configs/n35_pairs_cap_followup_v1.json'
    cfg = json.loads(config.read_text())
    recipe = json.loads((ROOT/cfg['inference_recipe']).read_text())
    if sha256(ROOT/cfg['inference_recipe']) != cfg['inference_recipe_sha256']:
        raise ValueError('Changed inference recipe')
    _, frozen = verify_frozen_inputs()
    job_list = extended_jobs() if args.extended else (panel_jobs() if args.panel else panel_jobs()[:4])
    if args.repeat_size:
        job_list = tumor_repeat_jobs(args.repeat_size)
    jobs = [job for job in job_list if args.n is None or job[2] == args.n]
    scopes = ('N35_A_only_tuning', 'N35_A_refit')
    protocol = PANEL/'protocol' if args.panel else ROOT/'outputs/n35_pairs_cap_protocol_v1'
    if args.extended:
        protocol = PANEL/'extended_protocol'
    if args.repeat_size:
        protocol = PANEL/f'n{args.repeat_size}_repeat_protocol'
    approvals = {scope: protocol/f'{scope}.json' for scope in scopes}
    references = {}
    for tissue, study, n, seed in jobs:
        key = f'{tissue}/{study}'
        references[key] = sha256(registered_reference(ROOT, cfg, key)/'model.pt')
        relative = Path('manifests/wp1_v2')/tissue/('draws' if study == 'main' else 'normal_draws')
        path = relative/f'N{n}_seed{seed}.csv'
        if sha256(ROOT/path) != frozen['files'][str(path)]:
            raise ValueError(f'Changed frozen draw: {path}')
    if args.execute:
        for scope, path in approvals.items():
            record = {
                'status': 'PI_approved', 'scope': scope, 'allowed_seeds': [1001],
                'authority': 'PI authorized proceeding with the new same-tissue follow-up while away',
                'config_sha256': sha256(config),
                'reference_checkpoint_index_sha256': sha256(ROOT/cfg['reference_checkpoint_index']),
            }
            if args.panel or args.extended or args.repeat_size:
                record.update(
                    authority=('PI requested execution commands for the N=50/100 tumor extension' if args.extended
                               else 'PI authorized proceeding with the experiment panel after first-draw review'),
                    allowed_seeds=sorted({job[3] for job in job_list}),
                    allowed_sizes=sorted({job[2] for job in job_list}),
                    allowed_draws=job_list,
                )
            if args.repeat_size:
                record['authority'] = f'PI requested three additional paired N={args.repeat_size} tumor draws per tissue'
            json_once(path, record)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'VECLIB_MAXIMUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}

    def run(script, *options):
        subprocess.run([sys.executable, f'scripts/{script}.py', *options], cwd=ROOT, env=env, check=True)

    for tissue, study, n, seed in jobs:
        key = draw_key(n, seed)
        relative = Path(tissue)/study/key
        raw_base = ROOT/recipe['raw_outputs']/relative
        tuning_base = ROOT/'outputs/n35_pairs_cap_tuning_v1'/relative
        fit_base = ROOT/'outputs/n35_pairs_cap_refits_v1'/relative
        raw = successful_attempt(raw_base)
        tuning = successful_attempt(tuning_base)
        fit = successful_attempt(fit_base)
        identifiers = (tissue, study, seed)
        settings = sha256(config), references[f'{tissue}/{study}']
        if tuning:
            complete(tuning, 'tuning', *settings, expected_job=identifiers, n=n)
        if fit:
            if not tuning:
                raise ValueError(f'Completed refit has no tuning record: {fit}')
            complete(fit, 'refit', *settings, sha256(tuning/'selection.json'), expected_job=identifiers, n=n)
        plan = draw_plan(ROOT, n, seed)
        print(f'{tissue}/{study} N={n} seed={seed}: inputs={plan.is_file()}, '
              f'network={bool(raw)}, tuning={bool(tuning)}, refit={bool(fit)}', flush=True)
        if not args.execute:
            continue
        common = ('--tissue', tissue, '--study', study, '--n', str(n), '--seed', str(seed))
        if not plan.is_file():
            run('prepare_n35_target_inputs', '--pairs-cap', '--n', str(n), '--seed', str(seed))
        omit = raw is None and (args.repeat_size in (5, 10, 20) or
                                (not args.repeat_size and n in (5, 10, *EXTENDED_SIZES)))
        if raw is None and not omit:
            attempt = next_attempt(raw_base, args.retry_incomplete)
            run('time_pyhlicorn_013', *common, '--full', '--cutoff-cap', '--max-coreg', '2',
                '--attempt', str(attempt), '--execute')
            raw = successful_attempt(raw_base)
            if raw is None:
                raise RuntimeError('Network inference produced no completion record')
        job = next(row for row in json.loads(plan.read_text())['jobs']
                   if (row['tissue'], row['study']) == (tissue, study))
        registration = None
        if raw is not None:
            projected = ROOT/recipe['projected_networks']/relative/raw.name/'provenance.json'
            if not projected.is_file():
                run('register_pairs_cap_network', str(raw))
            _, registration = cached_network(ROOT, cfg, tissue, study, key, job)
        if fit:
            meta = json.loads((fit/'started.json').read_text())
            if meta['cached_target_only'] != registration:
                raise ValueError(f'Completed refit used a different network: {fit}')
            continue
        if tuning is None:
            attempt = next_attempt(tuning_base, args.retry_incomplete)
            run('tune_n35_draw', *common, '--pairs-cap', '--execute', '--attempt', str(attempt),
                '--netrex-workers', str(args.netrex_workers), '--approval', str(approvals['N35_A_only_tuning']))
            tuning = successful_attempt(tuning_base)
            if not tuning or not complete(tuning, 'tuning', *settings, expected_job=identifiers, n=n):
                raise RuntimeError('Tuning produced no completion record')
        attempt = next_attempt(fit_base, args.retry_incomplete)
        run('run_n35_execution_check', *common, '--pairs-cap', '--attempt', str(attempt),
            *(['--omit-target-only'] if omit else []),
            '--tuned-selection', str(tuning), '--approval', str(approvals['N35_A_refit']))
        fit = successful_attempt(fit_base)
        if not fit or not complete(fit, 'refit', *settings, sha256(tuning/'selection.json'),
                                   expected_job=identifiers, n=n):
            raise RuntimeError('Refit produced no completion record')
    print(f'{len(jobs)} jobs verified.' if args.execute else 'Dry run only.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--repeat-small', dest='repeat_size', type=int, choices=(5, 10, 20),
                       help='Run or evaluate the additional tumor draws at this small sample size')
    modes.add_argument('--repeat-n100', dest='repeat_size', action='store_const', const=100,
                       help='Use the six additional paired N=100 tumor draws')
    modes.add_argument('--repeat-n50', dest='repeat_size', action='store_const', const=50, help='Run the six additional paired N=50 tumor draws')
    modes.add_argument('--extended', action='store_true', help='Run the four frozen N=50/100 tumor draws')
    modes.add_argument('--panel', action='store_true', help='Run the N=5/10/20/35 paper panel')
    parser.add_argument('--n', type=int, choices=SAMPLE_SIZES, help='Limit the run to one sample size')
    parser.add_argument('--netrex-workers', type=int, choices=range(1, 10), default=3)
    parser.add_argument('--retry-incomplete', action='store_true', help='Use new attempt directories for incomplete jobs')
    args = parser.parse_args()
    if args.repeat_size and args.n is not None:
        parser.error('The repeat option already selects the sample size')
    if args.n is not None and (args.n in EXTENDED_SIZES) != args.extended:
        parser.error('Use --extended for N=50 or N=100 only')
    if args.n not in (None, 35) and not (args.panel or args.extended):
        parser.error('--n below 35 requires --panel')
    if args.execute:
        PANEL.mkdir(parents=True, exist_ok=True)
    lock_name = (f'n{args.repeat_size}_repeat.lock'
                 if args.repeat_size in (5, 10, 20) else 'runner.lock')
    with (PANEL/lock_name).open('a') if args.execute else nullcontext() as lock:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_panel(args)


if __name__ == '__main__':
    main()
