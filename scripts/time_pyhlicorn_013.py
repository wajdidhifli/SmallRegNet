"""Run a timing check on the frozen BRCA normal-control draw."""
import argparse
from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from smallregnet.provenance import sha256, json_once, write_once
from smallregnet.pairs_cap import SAMPLE_SIZES, draw_key, draw_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--cutoff-cap', action='store_true',
                        help='Use the isolated signed-correlation cutoff tie cap')
    parser.add_argument('--max-coreg', type=int, choices=(2, 3), default=3,
                        help='Maximum co-regulator set size for the timing check')
    parser.add_argument('--full', action='store_true',
                        help='Run all 2,000 targets with the validated pairs-only cap')
    parser.add_argument('--tissue', choices=('BRCA', 'LUAD'), default='BRCA')
    parser.add_argument('--study', choices=('main', 'normal_control'), default='normal_control')
    parser.add_argument('--network', choices=('target-only', 'prior', 'silver',
                        'silver_seed2001_half1', 'silver_seed2001_half2'), default='target-only')
    parser.add_argument('--seed', type=int, choices=range(1001, 1005), default=1001)
    parser.add_argument('--n', type=int, choices=SAMPLE_SIZES, default=35)
    args = parser.parse_args()
    if args.n != 35 and (args.network != 'target-only' or not args.full):
        parser.error('Smaller draws require full pairs-cap target-only inference')
    if args.network != 'target-only' and (not args.full or args.seed != 1001):
        parser.error('Reference and silver jobs use their full frozen inputs and no draw seed')
    if args.study == 'normal_control' and ((args.n == 35 and args.seed != 1001) or args.network.startswith('silver')):
        parser.error('Normal controls have one unique draw and no silver network')
    if args.full and (not args.cutoff_cap or args.max_coreg != 2):
        parser.error('--full requires --cutoff-cap and --max-coreg 2')
    if args.attempt < 1:
        parser.error('--attempt must be positive')

    import pyhlicorn
    from pyhlicorn.cpylibs import comblicorn
    version = importlib.metadata.version('pyhlicorn')
    executable = shutil.which('pyhlicorn')
    if version != '0.1.3' or executable is None:
        raise ValueError('Activate the environment with the reviewed pyHLicorn 0.1.3 CLI')
    cli = Path(executable)
    with cli.open() as handle:
        interpreter = handle.readline().strip().removeprefix('#!')
    if Path(interpreter).resolve() != Path(sys.executable).resolve():
        raise ValueError('Python and pyhlicorn CLI resolve to different environments')
    package = Path(pyhlicorn.__file__).resolve().parent
    checkout = package.parent
    def git(*args):
        return subprocess.check_output(['git', '-C', str(checkout), *args], text=True).strip()
    commit = git('rev-parse', 'HEAD')
    subprocess.run(['git','-C',str(checkout),'merge-base','--is-ancestor','ac16f83',commit],check=True)
    if git('status', '--porcelain', '--untracked-files=all', '--', 'pyhlicorn'):
        raise ValueError('The editable pyHLicorn package has source changes. Use the clean reviewed checkout.')
    native = Path(comblicorn.__file__).resolve()
    if not native.is_relative_to(package):
        raise ValueError('Native extension and Python package resolve to different installations')

    if args.network == 'target-only':
        plan_path = draw_plan(ROOT, args.n, args.seed)
        plan = json.loads(plan_path.read_text())
        job = next(j for j in plan['jobs'] if (j['tissue'], j['study'], j['seed']) ==
                   (args.tissue, args.study, args.seed))
        requested_targets = job['full_inference_targets']
        patients = job['N']
        if patients != args.n:
            raise ValueError('Wrong target draw size')
        key = draw_key(args.n, args.seed)
    else:
        plan_path = ROOT/'docs/wp1_v2/diagnostic_plan.json'
        jobs = json.loads(plan_path.read_text())
        job = next(j for j in jobs if (j['cancer'], j['study'], j['job']) ==
                   (args.tissue, args.study, args.network))
        requested_targets = job['targets']
        patients = job['patients']
        key = args.network
    manifest = ROOT/job['manifest']
    frozen_path = ROOT/'manifests/wp1_v2/freeze_index.json'
    frozen = json.loads(frozen_path.read_text())
    if sha256(manifest) != job['manifest_sha256'] or sha256(manifest) != frozen['files'][job['manifest']]:
        raise ValueError('Changed frozen patient draw')
    import pandas as pd
    from smallregnet.cohorts import assert_same_tissue
    cohort = pd.read_csv(manifest)
    assert_same_tissue(cohort, args.tissue, normal=args.network == 'prior' or args.study == 'normal_control')
    if len(cohort) != patients or cohort.patient_id.duplicated().any():
        raise ValueError('Unexpected patient count or duplicate patient')
    if args.tissue == 'BRCA' and not cohort.sex.eq('Female').all():
        raise ValueError('Female-only breast cohort required')
    inputs = ROOT/job['inputs']
    for name, digest in job['input_hashes'].items():
        if sha256(inputs/name) != digest:
            raise ValueError(f'Changed inference input: {name}')
    baseline = ROOT/'configs/wp1_v2.json'
    if sha256(baseline) != frozen['config_sha256'] or (args.network == 'target-only' and sha256(baseline) != plan['inference_config_sha256']):
        raise ValueError('Changed frozen baseline config')
    params = json.loads(baseline.read_text())['pyhlicorn']
    # The PI's previously proposed parameters are candidates for timing only.
    options = {'min-gene-support': params['min_gene_support'], 'min-coreg-support': .2,
               'max-coreg': args.max_coreg, 'n-jobs': 8, 'search-thresh': params['search_thresh'],
               'n-grn': params['n_grn'], 'memory-budget': params['memory_budget']}
    recipe_path = ROOT/'configs/wp1_pairs_cap_v1.json'
    recipe = json.loads(recipe_path.read_text()) if args.full else None
    if recipe is not None and recipe['cli_options'] != options:
        raise ValueError('CLI settings differ from the pairs-cap recipe')
    target_count = requested_targets if args.full else 25
    targets = (inputs/'targets.txt').read_text().splitlines()[:target_count]
    if len(targets) != target_count or len(set(targets)) != target_count:
        raise ValueError(f'Expected {target_count} distinct frozen targets')
    series = 'pyhlicorn_013_cutoff_cap_v1' if args.cutoff_cap else 'pyhlicorn_013_timing_v1'
    if args.max_coreg == 2:
        series += '_pairs'
    if args.full:
        series += '_full'
    dest = ROOT/'outputs'/series/args.tissue/args.study/key/f'attempt_{args.attempt:02d}'
    env = os.environ.copy()
    env.pop('SMALLREGNET_PYHLICORN_CAP_TIES', None)
    launcher = [executable]
    if args.cutoff_cap:
        local = ROOT/'development/pyhlicorn_cutoff_cap'
        metadata = json.loads((local/'snapshot.json').read_text())
        if metadata['base_commit'] != commit:
            raise ValueError('The local patch was prepared against a different pyHLicorn checkout')
        package = local/'pyhlicorn'
        native = package/'cpylibs'/native.name
        for name, digest in metadata['files'].items():
            if sha256(package/name) != digest:
                raise ValueError(f'Local pyHLicorn snapshot changed: {name}')
        env['PYTHONPATH'] = str(local) + (os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        env['SMALLREGNET_PYHLICORN_CAP_TIES'] = '1'
        launcher = [sys.executable, '-m', 'pyhlicorn.cli']
        actual = subprocess.check_output(
            [sys.executable, '-c', 'import pyhlicorn; print(pyhlicorn.__file__)'],
            cwd=ROOT, env=env, text=True).strip()
        if Path(actual).resolve() != (package/'__init__.py').resolve():
            raise ValueError('Python did not resolve the isolated pyHLicorn package')
    build = {'pyhlicorn_checkout': commit, 'native_sha256': sha256(native),
             'python_source_sha256': {str(p.relative_to(package)): sha256(p)
                                      for p in sorted(package.rglob('*.py'))}}
    if recipe is not None:
        first = ROOT/recipe['raw_outputs']/recipe['first_registered_network']/'started.json'
        if first.is_file():
            pinned = json.loads(first.read_text())
            if any(pinned[name] != value for name, value in build.items()):
                raise ValueError('Full inference must reuse the registered pairs-cap build')

    cmd = launcher + ['--expr', str(inputs/'expression.csv'), '--disc', str(inputs/'discrete.csv'),
           '--tf', str(inputs/'tfs.txt'), '--targets', str(dest/'targets.txt')]
    for name, value in options.items():
        cmd.extend([f'--{name}', str(value)])
    cmd.extend(['--out-csv', str(dest/'models.csv'), '--out-json', str(dest/'network.json.gz'), '--compact-json'])
    print(f'pyHLicorn {version}, checkout {commit}\n{args.tissue} {args.study} {key}, {patients} samples, {target_count} targets\n{shlex.join(cmd)}', flush=True)
    if not args.execute:
        print('Dry run. Add --execute to run the timing check.', flush=True)
        return
    dest.mkdir(parents=True)
    write_once(dest/'targets.txt', '\n'.join(targets)+'\n')
    json_once(dest/'started.json', {
        'UTC': datetime.now(timezone.utc).isoformat(), 'scope':'isolated pairs-cap network preparation' if args.full else 'bounded timing check',
        'tissue':args.tissue, 'study':args.study, 'network':args.network, 'draw_seed':args.seed if args.network=='target-only' else None,
        'recipe_sha256': sha256(recipe_path) if recipe is not None else None,
        'version': version, **build, 'python': sys.version, 'command': cmd,
        'cutoff_ties': 'signed_pearson_cap' if args.cutoff_cap else 'all',
        'isolated_package': str(package) if args.cutoff_cap else None,
        'cli_sha256': sha256(package/'cli.py') if args.cutoff_cap else sha256(cli),
        'plan_sha256': sha256(plan_path), 'input_hashes': job['input_hashes'],
        'manifest_sha256': sha256(manifest), 'target_count': len(targets),
        'thread_environment': {k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']}})
    start = time.monotonic()
    try:
        with (dest/'cli.log').open('xb') as log:
            with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                for chunk in iter(child.stdout.read1, b''):
                    log.write(chunk)
                    log.flush()
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                if child.wait() != 0:
                    raise subprocess.CalledProcessError(child.returncode, cmd)
        with gzip.open(dest/'network.json.gz', 'rt') as handle:
            models = json.load(handle)['GRN']
        fitted = {record['Target'] for record in models}
        if not fitted.issubset(targets):
            raise ValueError('Unexpected target in CLI output')
        if args.cutoff_cap:
            from collections import Counter
            if max(Counter(record['Target'] for record in models).values(), default=0) > options['n-grn']:
                raise ValueError('A target exceeded the local candidate cap')
        elapsed = time.monotonic()-start
        json_once(dest/'success.json', {'seconds':elapsed, 'targets_with_models':len(fitted), 'retained_models':len(models),
                  'output_hashes':{p.name:sha256(p) for p in sorted(dest.iterdir()) if p.is_file()}})
        print(f'Complete in {elapsed:.1f}s. {len(models)} models across {len(fitted)}/{target_count} targets. {dest}', flush=True)
    except BaseException as exc:
        json_once(dest/'failure.json', {'seconds':time.monotonic()-start, 'error':type(exc).__name__, 'detail':str(exc)})
        raise


if __name__ == '__main__':
    main()
