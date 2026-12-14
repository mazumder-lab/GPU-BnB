#!/usr/bin/env python3
"""List, preview, or run paper-section experiment recipes."""

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'experiments'


def recipe_paths():
    return sorted(EXPERIMENTS.glob('section_*/*.json')) + sorted(
        EXPERIMENTS.glob('appendix_*/*.json'))


def read_recipe(path):
    recipe = json.loads(path.read_text())
    if recipe.get('schema_version') != 1:
        raise ValueError('Unsupported recipe schema: ' + str(path))
    for field in ('id', 'runner', 'base_args', 'cases', 'methods', 'seeds'):
        if field not in recipe:
            raise ValueError('Recipe is missing ' + field)
    for field in ('cases', 'methods'):
        ids = [item['id'] for item in recipe[field]]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Recipe has missing or duplicate ' + field)
    runner = (ROOT / recipe['runner']).resolve()
    if ROOT not in runner.parents or not runner.is_file():
        raise ValueError('Runner is missing or outside the package: ' + str(runner))
    return recipe


def select(items, ids, label):
    if ids is None:
        return items
    missing = set(ids) - {item['id'] for item in items}
    if missing:
        raise ValueError('Unknown {}: {}. Choices: {}'.format(
            label, ', '.join(sorted(missing)), ', '.join(item['id'] for item in items)))
    return [item for item in items if item['id'] in ids]


def absolute(path):
    return path.expanduser().resolve()


def plans(recipe, args):
    cases = select(recipe['cases'], args.case, 'case')
    methods = select(recipe['methods'], args.method, 'method')
    seeds = recipe['seeds'] if args.seed is None else args.seed
    parent = absolute(args.output_dir or ROOT / 'outputs' / args.recipe_path.parent.name / recipe['id'])
    cache = absolute(args.cache_dir)
    data = absolute(args.data_dir)
    jobs = itertools.product(cases, methods, seeds)
    if args.limit is not None:
        jobs = itertools.islice(jobs, args.limit)
    for case, method, seed in jobs:
        output = parent / case['id'] / method['id'] / ('seed_' + str(seed))
        command = [sys.executable, str(ROOT / recipe['runner'])]
        command += case['args'] + recipe['base_args'] + method['args']
        command += ['--seed', str(seed), '--output-dir', str(output)]
        command += (['--data-dir', str(data)] if recipe.get('dataset') else
                    ['--cache-dir', str(cache)])
        yield dict(case=case['id'], method=method['id'], seed=seed,
                   output=output, command=command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', nargs='?', help='JSON path relative to experiments/, or an absolute path.')
    parser.add_argument('--list', action='store_true', help='List paper recipes without importing solver dependencies.')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without creating files or running solvers.')
    parser.add_argument('--case', action='append', help='Select a case ID; repeat to select several.')
    parser.add_argument('--method', action='append', help='Select a method ID; repeat to select several.')
    parser.add_argument('--seed', type=int, action='append', help='Override seeds; repeat to select several.')
    parser.add_argument('--limit', type=int, help='Maximum number of jobs to run or preview.')
    parser.add_argument('--output-dir', type=Path, help='Override the recipe output directory.')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'outputs' / 'parameter_cache')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'regression_dataset')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be at least 1')
    if args.list:
        for path in recipe_paths():
            recipe = read_recipe(path)
            count = len(recipe['cases']) * len(recipe['methods']) * len(recipe['seeds'])
            print('{} | {} | {} | {} jobs | {}'.format(
                path.relative_to(EXPERIMENTS), recipe['paper_section'],
                recipe['status'], count, recipe['title']))
        return 0
    if args.recipe is None:
        parser.error('provide a recipe or --list')
    path = Path(args.recipe).expanduser()
    if not path.is_absolute():
        path = path if path.is_file() else EXPERIMENTS / path
    args.recipe_path = path.resolve()
    try:
        recipe = read_recipe(args.recipe_path)
        jobs = list(plans(recipe, args))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print('{} — paper {} — {}'.format(recipe['title'], recipe['paper_section'], ', '.join(recipe['paper_labels'])))
    if not args.dry_run:
        if recipe.get('status') == 'incomplete':
            parser.error('This experiment supports --dry-run only.')
        if recipe.get('dataset'):
            folder = absolute(args.data_dir) / recipe['dataset']
            missing = [str(folder / name) for name in ('X.csv', 'Y.csv') if not (folder / name).is_file()]
            if missing:
                parser.error('Missing dataset files: ' + ', '.join(missing))
    for job in jobs:
        command = job['command']
        print(' '.join(shlex.quote(part) for part in command), flush=True)
        if args.dry_run:
            continue
        output = job['output']
        output.mkdir(parents=True, exist_ok=True)
        metadata = {'recipe': str(args.recipe_path.relative_to(ROOT)) if ROOT in args.recipe_path.parents else str(args.recipe_path),
                    'paper_section': recipe['paper_section'], 'paper_labels': recipe['paper_labels'],
                    'case': job['case'], 'method': job['method'], 'seed': job['seed'],
                    'command': command, 'started_utc': datetime.now(timezone.utc).isoformat()}
        metadata_path = output / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.json')
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
        env = os.environ.copy()
        if '--num_thread' in command:
            threads = command[command.index('--num_thread') + 1]
            for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
                env[name] = threads
        result = subprocess.run(command, cwd=str(ROOT), env=env)
        metadata['exit_code'] = result.returncode
        metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
        if result.returncode:
            return result.returncode
    print('{} job(s) {}'.format(len(jobs), 'previewed; nothing executed.' if args.dry_run else 'completed.'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
