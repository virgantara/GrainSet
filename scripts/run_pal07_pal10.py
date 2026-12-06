#!/usr/bin/env python3
"""Run independent morphology PAL07–PAL10 using the existing GrainSet trainer.

Reads training settings from the completed 2% morphology warm-up. Never trains
Random again, never changes acquisition functions, and never rewrites baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'PAL07': 'entropy', 'PAL08': 'least_confidence',
           'PAL09': 'margin', 'PAL10': 'hybrid'}
BUDGETS = (5, 10, 20, 30, 40, 50)
STAGE_KEYS = {'single_pct', 'continue_from_pct'}
BASE_EXCLUDED = {'data_root', 'morphology', 'single_pct', 'continue_from_pct', 'single_eval_test'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def resolve(value):
    p = Path(value).expanduser()
    return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def run_dir(output, method, budget, seed):
    return output / f'single_{budget}pct' / method / f'seed_{seed}'


def locate_output(seed):
    hits = sorted({p.parents[3].resolve() for p in (ROOT/'runs').glob(
        f'**/single_2pct/random/seed_{seed}/result.json')})
    if len(hits) != 1:
        raise ValueError('Specify --output (directory containing single_2pct). '
                         f'Found: {hits}')
    return hits[0]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Baseline:
    def __init__(self, path):
        self.path = path
        self.z = zipfile.ZipFile(path) if path.is_file() else None
        if self.z is None and not path.is_dir():
            raise FileNotFoundError(path)
        self.names = self.z.namelist() if self.z else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.z:
            self.z.close()

    def read(self, method, budget, seed, filename):
        suffix = f'single_{budget}pct/{method}/seed_{seed}/{filename}'
        if self.z:
            hits = [n for n in self.names if n == suffix or n.endswith('/'+suffix)]
            if len(hits) != 1:
                raise FileNotFoundError(f'Expected one baseline {suffix}; found {hits}')
            return self.z.read(hits[0]).decode('utf-8-sig')
        direct = self.path / suffix
        hits = [direct] if direct.is_file() else list(self.path.glob('**/'+suffix))
        if len(hits) != 1:
            raise FileNotFoundError(f'Expected one baseline {suffix}; found {hits}')
        return hits[0].read_text(encoding='utf-8-sig')


def same_config(actual, expected, context):
    # Exact match, mirroring train_al.py; allow missing legacy parent = None.
    actual = dict(actual)
    actual.setdefault('continue_from_pct', None)
    diff = {k: (actual.get(k), expected.get(k)) for k in actual.keys() | expected.keys()
            if k not in actual or k not in expected or actual[k] != expected[k]}
    if diff:
        raise ValueError(f'{context}: configuration mismatch: {diff}')


def expected_config(cfg, budget, parent):
    return {**cfg, 'single_pct': budget, 'continue_from_pct': parent}


def selection_ids(sel, method, seed, initial, count, parent, previous=None):
    ids = list(map(int, sel['labeled_indices']))
    queried = list(map(int, sel['queried_indices']))
    if (sel['method'] != method or int(sel['seed']) != seed or
            list(map(int, sel['initial_indices'])) != initial or
            sel.get('continued_from_pct') != parent or len(ids) != count or
            len(set(ids)) != count or not set(initial) <= set(ids)):
        raise ValueError(f'Invalid selection: {method}, parent={parent}, count={count}')
    if previous is not None:
        if (ids != previous + queried or len(set(queried)) != len(queried) or
                set(previous) & set(queried) or
                int(sel.get('previous_labeled_count', len(previous))) != len(previous)):
            raise ValueError(f'Non-progressive selection: {method}, parent={parent}')
    return ids


def trainer_command(cfg, output, cache, method, budget, parent, seed, args):
    cmd = [sys.executable, '-u', str(ROOT/'src/train_al.py'),
           '--data-root', cfg['data_root'], '--output', str(output),
           '--morphology-cache', str(cache), '--baseline-reference', cfg['morphology']['reference'],
           '--method', method, '--seed', str(seed), '--single-pct', str(budget),
           '--continue-from-pct', str(parent), '--workers', str(args.workers),
           '--device', args.device, '--keep-checkpoints', 'all']
    keys = ('backend', 'epochs', 'patience', 'batch_size', 'pool_batch_size', 'lr',
            'weight_decay', 'image_size', 'candidate_multiplier', 'start_pct',
            'max_pct', 'step_pct', 'single_initial_pct', 'bag_repetitions')
    for key in keys:
        cmd += ['--'+key.replace('_', '-'), str(cfg[key])]
    for key in ('bag_sizes', 'bag_rates'):
        cmd += ['--'+key.replace('_', '-'), *map(str, cfg[key])]
    cmd.append('--pretrained' if cfg['pretrained'] else '--no-pretrained')
    if cfg['deterministic']:
        cmd.append('--deterministic')
    if cfg['single_eval_test']:
        cmd.append('--single-eval-test')
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=os.getenv('OUTPUT'), help='Existing morphology run directory')
    p.add_argument('--morph-cache', default=os.getenv('MORPH_CACHE', 'feature_cache/rice/morphology_v1.npz'))
    p.add_argument('--baseline', default=os.getenv('BASELINE_REFERENCE'), help='Must match the reference path saved at 2%%')
    p.add_argument('--tasks', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--max-budget', type=int, choices=BUDGETS, default=40)
    p.add_argument('--seed', type=int, default=int(os.getenv('SEED', '42')))
    p.add_argument('--workers', type=int, default=int(os.getenv('WORKERS', '0')))
    p.add_argument('--device', default='cuda')
    p.add_argument('--dry-run', action='store_true', help='Validate metadata, cache and checkpoints; print commands without training')
    args = p.parse_args()
    output = resolve(args.output) if args.output else locate_output(args.seed)
    cache = resolve(args.morph_cache)
    seed = args.seed
    warm = run_dir(output, 'random', 2, seed)
    cfg = read_json(warm/'result.json')['config']
    morph = cfg.get('morphology', {})
    if (morph.get('architecture') != 'resnet50_morph30_mlp64' or
            morph.get('selection_protocol') != 'independent' or
            cfg['single_initial_pct'] != 2 or cfg['single_pct'] != 2 or
            cfg.get('continue_from_pct') is not None or cfg['backend'] != 'timm' or
            not cfg['pretrained']):
        raise ValueError('Expected completed independent ImageNet timm ResNet50+Morphology 2% warm-up')
    if cfg.get('single_eval_test'):
        raise ValueError('Expected validation-only protocol, matching the historical baseline')
    baseline = resolve(args.baseline or morph['reference'])
    if str(baseline) != morph['reference']:
        raise ValueError('Baseline path differs from saved warm-up configuration. '
                         f'Use original reference: {morph["reference"]}')
    if output == baseline:
        raise ValueError('Output and baseline must be different')
    if not Path(cfg['data_root']).is_dir():
        raise FileNotFoundError(f'Original dataset root not found: {cfg["data_root"]}')
    if sha256(cache) != morph['cache_sha256']:
        raise ValueError('Morphology cache SHA-256 mismatch; use original Random PAL cache')
    if not (ROOT/'src/train_al.py').is_file():
        raise FileNotFoundError('Install this script into GrainSet/scripts/')
    warm_sel = read_json(warm/'selection.json')
    same_config(warm_sel['config'], cfg, str(warm))
    initial = list(map(int, warm_sel['initial_indices']))
    # Use saved split size; no magic count or dependence on label values.
    experiment = read_json(warm.parents[1]/'experiment.json')
    n_train = int(experiment['split_sizes']['train'])
    selection_ids(warm_sel, 'random', seed, initial, round(n_train*.02), None)
    if warm_sel['labeled_indices'] != initial or warm_sel['queried_indices']:
        raise ValueError('Warm-up selection is not exactly the initial pool')
    tasks = list(dict.fromkeys(args.tasks))
    budgets = [b for b in BUDGETS if b <= args.max_budget]
    plan = []
    with Baseline(baseline) as ref:
        for task in tasks:
            method = METHODS[task]
            parent, previous = 2, initial
            baseline_previous = initial
            for budget in budgets:
                old = json.loads(ref.read(method, budget, seed, 'result.json'))['config']
                sel = json.loads(ref.read(method, budget, seed, 'selection.json'))
                ref.read(method, budget, seed, 'labeled_samples.csv')
                old_parent = sel.get('continued_from_pct')
                if (old_parent or 2) != parent or old.get('continue_from_pct') != old_parent:
                    raise ValueError(f'{task} {budget}%: baseline parent {old_parent} != {parent}%. '
                                     'Repair the baseline or select a smaller --max-budget.')
                for k, v in cfg.items():
                    if k not in BASE_EXCLUDED and old.get(k) != v:
                        raise ValueError(f'{task} {budget}% baseline hyperparameter mismatch: {k}')
                old_ids = list(map(int, sel['labeled_indices']))
                if (sel['method'] != method or int(sel['seed']) != seed or
                        list(map(int, sel['initial_indices'])) != initial or
                        len(old_ids) != round(n_train*budget/100) or len(set(old_ids)) != len(old_ids) or
                        not set(baseline_previous) <= set(old_ids)):
                    raise ValueError(f'{task} {budget}% invalid baseline selection')
                baseline_previous = old_ids
                folder = run_dir(output, method, budget, seed)
                result, selection = folder/'result.json', folder/'selection.json'
                expected = expected_config(cfg, budget, parent)
                complete = result.is_file()
                if complete:
                    same_config(read_json(result)['config'], expected, str(result))
                    if not selection.is_file():
                        raise FileNotFoundError(selection)
                    if previous is None:
                        raise ValueError(f'Completed child follows an incomplete parent: {folder}')
                if selection.is_file():
                    if previous is None:
                        raise ValueError(f'Saved selection follows an incomplete parent: {folder}')
                    current = read_json(selection)
                    same_config(current['config'], expected, str(selection))
                    ids = selection_ids(current, method, seed, initial, round(n_train*budget/100), parent, previous)
                else:
                    ids = None
                if not complete and not selection.is_file() and previous is not None:
                    prev = warm if parent == 2 else run_dir(output, method, parent, seed)
                    if not (prev/'best.pt').is_file():
                        raise FileNotFoundError(f'Acquisition needs original checkpoint: {prev / "best.pt"}')
                if not complete and not selection.is_file() and (folder/'last.pt').exists():
                    raise ValueError(f'Orphan checkpoint without selection: {folder}')
                plan.append((task, method, budget, parent, complete, folder,
                             trainer_command(cfg, output, cache, method, budget, parent, seed, args)))
                previous = ids if complete else None
                parent = budget
    print(f'Output: {output}\nBaseline: {baseline}\nCache: {cache}\nSeed: {seed}; train: {n_train}; initial: {len(initial)}', flush=True)
    for task, method, budget, parent, complete, folder, cmd in plan:
        print(f'[{task}] {method}: {parent}% -> {budget}% | {"SKIP" if complete else "RUN"}', flush=True)
        if args.dry_run and not complete:
            print(shlex.join(cmd), flush=True)
    print(f'Planned: {len(plan)}; completed: {sum(r[4] for r in plan)}; pending: {sum(not r[4] for r in plan)}', flush=True)
    if args.dry_run:
        return
    for task, method, budget, parent, complete, folder, cmd in plan:
        if complete:
            continue
        print(f'\n=== {task}: {method} {parent}% -> {budget}% ===', flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        # Trainer writes result.json last; check output before proceeding.
        same_config(read_json(folder/'result.json')['config'], expected_config(cfg, budget, parent), str(folder))
        prev = warm if parent == 2 else run_dir(output, method, parent, seed)
        previous = list(map(int, read_json(prev/'selection.json')['labeled_indices']))
        selection_ids(read_json(folder/'selection.json'), method, seed, initial,
                      round(n_train*budget/100), parent, previous)
        if not (folder/'best.pt').is_file():
            raise FileNotFoundError(folder/'best.pt')
    print('\nPAL07–PAL10 requested stages complete.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f'PAL stopped: {exc}', file=sys.stderr)
        sys.exit(1)
