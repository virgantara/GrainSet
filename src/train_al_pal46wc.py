#!/usr/bin/env python3
"""GrainSet Rice: sequential pool-based Active Learning or a single-label-budget run.

Single mode trains one target budget directly. Uncertainty methods first require
one shared small labeled-set warmup model; Random needs only one training.
ResNet50 from original GrainSet, supervised ImageNet initial weights, no BYOL.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
import numpy as np
import torch

from al.acquisition import METHODS, select_indices
from al.data import (LabeledDataset, UnlabeledDataset, budgets, complement,
                     make_transforms, read_manifest, verify_manifests)
from al.engine import (classify, inference, load_weights, make_loader,
                       make_model, seed_everything, train_round)
from al.purity import bag_metrics

ROOT = Path(__file__).resolve().parents[1]
TYPICLUST_METHODS = {"typiclust_classifier", "typiclust_morphology"}
from al.tailor import METHODS as LOCAL_TAILOR_METHODS, ARMS as TAILOR_ARMS, VERSION as TAILOR_VERSION
from al import tailor_upstream, upstream_geometry, oo4al_upstream
TAILOR_METHODS = LOCAL_TAILOR_METHODS | {tailor_upstream.METHOD}
MODERN_METHODS = TYPICLUST_METHODS | {"uherding_margin"} | TAILOR_METHODS | upstream_geometry.METHODS | {oo4al_upstream.METHOD}
RAW_MORPH_METHODS = {"typiclust_morphology", upstream_geometry.TM}


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data-root', default=str(ROOT/'datasets/rice'), help='Real image root; e.g. /datasets/rice')
    p.add_argument('--output', default=str(ROOT/'runs/active_learning'))
    p.add_argument('--methods', nargs='+', choices=METHODS, default=None,
                   help='AL methods; in --single-pct mode exactly ONE method is allowed.')
    p.add_argument('--method', choices=METHODS, default=None,
                   help='Single-method shortcut, e.g. --method entropy.')
    p.add_argument('--seeds', nargs='+', type=int, default=None,
                   help='Random seeds. In --single-pct mode exactly ONE seed is allowed.')
    p.add_argument('--seed', type=int, default=None,
                   help='Single-seed shortcut, e.g. --seed 42.')
    p.add_argument('--single-pct', type=int, default=None,
                   help='Train ONLY this labeled budget, e.g. --single-pct 5; no sequential AL rounds.')
    p.add_argument('--continue-from-pct', type=int, default=None,
                   help='Progressive single-budget AL: reuse previous labeled set and checkpoint, e.g. 5 then 10. One classifier training per invocation.')
    p.add_argument('--single-initial-pct', type=int, default=2,
                   help='Initial labeled budget for uncertainty/hybrid queries in single mode. A shared warmup model is trained once per seed.')
    p.add_argument('--single-eval-test', action='store_true',
                   help='Also evaluate the fixed test set for a single-budget run (do not use test results for model selection).')
    p.add_argument('--start-pct', type=int, default=2)
    p.add_argument('--max-pct', type=int, default=50)
    p.add_argument('--step-pct', type=int, default=2)
    p.add_argument('--max-rounds', type=int, default=None, help='Optional quick run; preserves full budget schedule for later resume')
    p.add_argument('--include-full', action='store_true', help='Full supervised 100%% reference (once per seed)')
    p.add_argument('--backend', choices=['timm','torchvision'], default='timm',
                   help='timm uses original repo src/models/model.py; torchvision is a debug fallback')
    p.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                   help='ImageNet supervised initialization, NO BYOL')
    p.add_argument('--morphology-cache', default=None, help='Enable 30-D image-only morphology fusion from offline cache')
    p.add_argument('--baseline-reference', default=None, help='Existing ResNet50 single-budget output directory or ZIP; required for morphology PAL')
    p.add_argument('--replay-selection', action='store_true', help='Reuse baseline labeled IDs for every method; representation-only control')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--pool-batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=0,
                   help='DataLoader worker processes; 0 (default) prevents Too many open files.')
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--uherding-radius', type=float, default=0.0, help='RBF bandwidth; 0=adaptive')
    p.add_argument('--uherding-temperature', type=float, default=1.0)
    p.add_argument('--uherding-device', choices=['model','cpu'], default='model')
    p.add_argument('--typiclust-max-clusters', type=int, default=500)
    p.add_argument('--typiclust-threads', type=int, default=4)
    p.add_argument('--tailor-gamma', type=float, default=0.9)
    p.add_argument('--candidate-multiplier', type=int, default=3)
    p.add_argument('--keep-checkpoints', choices=['latest','all'], default='latest')
    p.add_argument('--device', default='auto', help='auto, cuda, cuda:0 or cpu')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Check manifests and print budgets; do not train')
    p.add_argument('--skip-file-check', action='store_true', help='Only for manifest/planning audit')
    p.add_argument('--bag-repetitions', type=int, default=30)
    p.add_argument('--bag-sizes', type=int, nargs='+', default=[100, 200, 500])
    p.add_argument('--bag-rates', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.10])
    args = p.parse_args()
    if (Path(args.output).resolve().parent != ROOT/'runs/pal46/native_fixed50'
        or Path(args.output).resolve().name not in ('rgb','morphology')
        or args.single_pct not in (5,10,20,30,40) or args.patience != 10
        or args.epochs != 50 or args.single_eval_test or args.replay_selection):
        p.error('PAL46-WC isolated output and 50/10 target protocol required')
    if args.method is not None:
        if args.methods is not None:
            p.error('Use --method OR --methods, not both')
        args.methods = [args.method]
    if args.seed is not None:
        if args.seeds is not None:
            p.error('Use --seed OR --seeds, not both')
        args.seeds = [args.seed]
    if args.methods is None:
        args.methods = ['random'] if args.single_pct is not None else [m for m in METHODS if m not in MODERN_METHODS]
    if args.seeds is None:
        args.seeds = [42] if args.single_pct is not None else [42, 123, 509]
    if args.single_pct is not None:
        if len(args.methods) != 1:
            p.error('Single run accepts ONE method. Use --method entropy (NOT --methods random entropy hybrid).')
        if len(args.seeds) != 1:
            p.error('Single run accepts ONE seed. Use --seed 42.')
    if args.continue_from_pct is not None and args.single_pct is None:
        p.error('--continue-from-pct is only valid with --single-pct')
    if args.morphology_cache and (args.single_pct is None or not args.baseline_reference):
        p.error('Morphology PAL requires --single-pct and --baseline-reference')
    if not args.morphology_cache and (args.baseline_reference or args.replay_selection):
        p.error('Reference/replay options require --morphology-cache')
    if "uherding_margin" in args.methods:
        if args.single_pct is None or args.continue_from_pct is None or args.replay_selection:
            p.error("UHerding requires progressive single-budget mode, without replay")
        if args.single_pct <= args.single_initial_pct:
            p.error("Use random for the shared warmup")
    if TYPICLUST_METHODS.intersection(args.methods):
        if args.single_pct is None or args.continue_from_pct is None or args.replay_selection:
            p.error('TypiClust requires progressive single-budget mode, without replay')
        if args.single_pct <= args.single_initial_pct or args.typiclust_max_clusters < 1 or args.typiclust_threads < 1:
            p.error('Invalid TypiClust budget or settings')
        if 'typiclust_morphology' in args.methods and not args.morphology_cache:
            p.error('Raw morphology acquisition requires morphology cache and fusion classifier')
    if TAILOR_METHODS.intersection(args.methods):
        if args.single_pct is None or args.continue_from_pct is None or args.replay_selection or args.single_pct <= args.single_initial_pct or not 0 < args.tailor_gamma <= 1:
            p.error("TAILOR requires progressive single-budget mode, no replay, gamma in (0,1]")
    if upstream_geometry.METHODS.intersection(args.methods):
        if args.single_pct is None or args.continue_from_pct is None or args.replay_selection or args.single_pct <= args.single_initial_pct:
            p.error('Original selectors require progressive single-budget mode without replay')
        if upstream_geometry.TM in args.methods and not args.morphology_cache:
            p.error('Raw morphology requires the morphology cache')
        if upstream_geometry.UH in args.methods and (args.device not in ('cuda','cuda:0','auto') or args.uherding_device != 'model'):
            p.error('Original UHerding requires CUDA:0 and no CPU selector fallback')
    if oo4al_upstream.METHOD in args.methods:
        if (args.single_pct not in (5,10,20,30,40) or args.single_initial_pct != 2 or args.continue_from_pct != {5:2,10:5,20:10,30:20,40:30}.get(args.single_pct) or args.replay_selection or args.device not in ('cuda','cuda:0','auto')):
            p.error('OO4AL requires CUDA:0, progressive 2->5->10->20->30->40, no replay')
    if tailor_upstream.METHOD in args.methods and args.tailor_gamma != .9:
        p.error("Original TAILOR uses a fixed discount of 0.9")
    return args


def atomic_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def csv_write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def config_key(args, data_root):
    fields = dict(data_root=str(Path(data_root).resolve()), backend=args.backend,
                  pretrained=args.pretrained, epochs=args.epochs, patience=args.patience,
                  batch_size=args.batch_size, pool_batch_size=args.pool_batch_size,
                  lr=args.lr, weight_decay=args.weight_decay, image_size=args.image_size,
                  candidate_multiplier=args.candidate_multiplier, deterministic=args.deterministic,
                  start_pct=args.start_pct, max_pct=args.max_pct, step_pct=args.step_pct,
                  bag_repetitions=args.bag_repetitions, bag_sizes=args.bag_sizes, bag_rates=args.bag_rates)
    if 'uherding_margin' in getattr(args, 'methods', []):
        fields['uherding'] = dict(version='classifier_v1', radius=args.uherding_radius,
                                  temperature=args.uherding_temperature, device=args.uherding_device)
    if TYPICLUST_METHODS.intersection(getattr(args, 'methods', [])):
        fields['typiclust'] = dict(version='grainset_v1', max_clusters=args.typiclust_max_clusters,
                                  threads=args.typiclust_threads,
                                  feature_space='raw_standardized_morphology' if 'typiclust_morphology' in args.methods else 'l2_classifier',
                                  backend='sklearn_cpu', n_init=3)
    for method in upstream_geometry.METHODS.intersection(getattr(args,'methods',[])):
        key = 'uherding' if method == upstream_geometry.UH else 'typiclust'
        fields[key] = upstream_geometry.provenance(method)
        if key == 'uherding': fields[key].update(radius=args.uherding_radius,temperature=args.uherding_temperature,device='cuda:0',kernel='rbf',permute=True)
        else: fields[key].update(max_clusters=500,backend='original_faiss_gpu')
    if oo4al_upstream.METHOD in getattr(args, 'methods', []):
        fields['oo4al'] = oo4al_upstream.provenance()
    if tailor_upstream.METHOD in getattr(args, 'methods', []):
        fields['tailor'] = tailor_upstream.provenance()
    elif LOCAL_TAILOR_METHODS.intersection(getattr(args, 'methods', [])):
        fields['tailor'] = dict(version=TAILOR_VERSION, arms=list(TAILOR_ARMS), gamma=args.tailor_gamma)
    if args.morphology_cache:
        fields['morphology'] = {'architecture': 'resnet50_morph30_mlp64',
                                'cache_sha256': args.morphology_digest,
                                'reference': str(Path(args.baseline_reference).resolve()),
                                'selection_protocol': 'replay' if args.replay_selection else 'independent',
                                'descriptor_view': 'original_unaugmented_image'}
    return fields


def evaluate_and_save(model, manifest, eval_transform, args, device, output_dir, prefix, seed):
    ds = LabeledDataset(manifest, np.arange(len(manifest)), eval_transform)
    loader = make_loader(ds, args.pool_batch_size, args.workers, device=device)
    idx, y, prob, _ = inference(model, loader, device)
    if not np.array_equal(idx, np.arange(len(manifest))):
        raise AssertionError('Evaluation order changed unexpectedly')
    metrics, cm = classify(y, prob)
    purity = bag_metrics(y, prob, bag_sizes=args.bag_sizes, rates=args.bag_rates,
                         repetitions=args.bag_repetitions, seed=2026)
    metrics.update(purity)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/f'{prefix}_predictions.npz', paths=np.array(manifest.paths),
                        y_true=y, probabilities=prob, y_pred=prob.argmax(axis=1))
    np.savetxt(out/f'{prefix}_confusion.csv', cm, fmt='%d', delimiter=',')
    atomic_json(metrics, out/f'{prefix}_metrics.json')
    return metrics


def acquire(model, manifest, labeled, n_required, method, args, eval_tf, device, seed, round_i):
    acquisition_start = time.perf_counter()
    pool = complement(len(manifest), labeled)
    if method == 'random':
        return select_indices('random', pool, n_required, None, None, seed+10007*round_i)
    if method == oo4al_upstream.METHOD:
        from al.engine import move_inputs, forward_model
        ds = UnlabeledDataset(manifest.paths, pool, eval_tf, manifest.morphology)
        loader = make_loader(ds, args.pool_batch_size, args.workers, device=device)
        model.eval(); seen=[]; logits=[]
        with torch.no_grad():
            for images, idx in loader:
                with torch.autocast(device_type='cuda', enabled=str(device).startswith('cuda')):
                    lg, _ = forward_model(model, move_inputs(images, device), False)
                seen.extend(idx.tolist()); logits.append(lg.float().cpu().numpy())
        if not np.array_equal(seen, pool): raise AssertionError('OO4AL pool order mismatch')
        if str(device).startswith('cuda'): torch.cuda.synchronize(device); torch.cuda.empty_cache()
        inference_seconds = time.perf_counter()-acquisition_start
        selected, diagnostics = oo4al_upstream.query(np.concatenate(logits), pool, n_required,
                                                    seed+10007*args.single_pct, args.pool_batch_size)
        diagnostics.update(inference_seconds=inference_seconds, total_acquisition_seconds=time.perf_counter()-acquisition_start)
        args.oo4al_diagnostics = diagnostics
        return selected
    if method in upstream_geometry.METHODS:
        if method == upstream_geometry.TM:
            if manifest.morphology is None: raise ValueError('Missing morphology descriptors')
            z=manifest.morphology; logits=None
        else:
            # Keep original, unrounded logits for upstream UHerding temperature/softmax.
            from al.engine import move_inputs, forward_model
            ids=np.arange(len(manifest),dtype=np.int64)
            ds=UnlabeledDataset(manifest.paths,ids,eval_tf,manifest.morphology)
            loader=make_loader(ds,args.pool_batch_size,args.workers,device=device)
            model.eval(); seen=[]; all_z=[]; all_logits=[]
            with torch.no_grad():
                for images,idx in loader:
                    with torch.autocast(device_type='cuda',enabled=str(device).startswith('cuda')):
                        lg,ft=forward_model(model,move_inputs(images,device),True)
                    seen.extend(idx.tolist()); all_z.append(ft.float().cpu().numpy()); all_logits.append(lg.float().cpu().numpy())
            if not np.array_equal(seen,ids): raise AssertionError('Upstream feature row order mismatch')
            z=np.concatenate(all_z); logits=np.concatenate(all_logits)
            if str(device).startswith('cuda'): torch.cuda.synchronize(device); torch.cuda.empty_cache()
        inference_seconds=time.perf_counter()-acquisition_start
        selected, diagnostics=upstream_geometry.query(method,z,logits,labeled,pool,n_required,seed+10007*args.single_pct,
                                                      args.uherding_radius,args.uherding_temperature)
        diagnostics.update(inference_seconds=inference_seconds,total_acquisition_seconds=time.perf_counter()-acquisition_start)
        args.upstream_geometry_diagnostics=diagnostics
        return selected
    if method in TYPICLUST_METHODS:
        from al.typiclust import query
        labeled_ids = np.asarray(labeled, dtype=np.int64)
        if method == 'typiclust_morphology':
            if manifest.morphology is None:
                raise ValueError('Missing morphology descriptors')
            u_features, l_features = manifest.morphology[pool], manifest.morphology[labeled_ids]
        else:
            def embed(ids):
                ds = UnlabeledDataset(manifest.paths, ids, eval_tf, manifest.morphology)
                loader = make_loader(ds, args.pool_batch_size, args.workers, device=device)
                observed, hidden, _, features = inference(model, loader, device, want_features=True)
                if len(hidden) or not np.array_equal(observed, ids):
                    raise AssertionError('TypiClust feature order/label isolation failed')
                return features
            u_features, l_features = embed(pool), embed(labeled_ids)
            if str(device).startswith('cuda'): torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter()-acquisition_start
        print(f'[TypiClust] feature space {u_features.shape}; beginning clustering', flush=True)
        selected, diagnostics = query(u_features, l_features, n_required,
            seed=seed+10007*args.single_pct, max_clusters=args.typiclust_max_clusters,
            threads=args.typiclust_threads, normalize=method=='typiclust_classifier')
        diagnostics.update(inference_seconds=inference_seconds, feature_space=method,
                           total_acquisition_seconds=time.perf_counter()-acquisition_start)
        args.typiclust_diagnostics = diagnostics
        print(f'[TypiClust] selected {len(selected)} samples in {diagnostics["total_acquisition_seconds"]:.2f}s', flush=True)
        return pool[selected]
    if method == tailor_upstream.METHOD:
        # Original TAILOR takes train-wide probabilities, features and oracle labels.
        # No validation/test rows are included. The original GALAXY subprocedure
        # reveals previously selected labels sequentially within a query batch.
        ids = np.arange(len(manifest), dtype=np.int64)
        ds = UnlabeledDataset(manifest.paths, ids, eval_tf, manifest.morphology)
        loader = make_loader(ds, args.pool_batch_size, args.workers, device=device)
        observed, hidden, probabilities, embeddings = inference(model, loader, device, want_features=True)
        if len(hidden) or not np.array_equal(observed, ids):
            raise AssertionError('Upstream TAILOR inference order/label isolation failed')
        if str(device).startswith('cuda'): torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter()-acquisition_start
        selected, arms, weights, stats_after, counts, source = tailor_upstream.query(
            probabilities, embeddings, manifest.labels, labeled, args.tailor_alpha,
            n_required, seed=seed+10007*args.single_pct)
        args.tailor_record = dict(version=tailor_upstream.VERSION, arms=list(tailor_upstream.ARMS),
            gamma=.9, provenance=source, queried_indices=selected.tolist(), arm_indices=arms.tolist(),
            class_weights=weights.tolist(), stats_before=args.tailor_alpha.tolist(), stats_after=stats_after.tolist(),
            arm_class_counts=counts.tolist(), reward_sum=float(weights[manifest.labels[selected]].sum()),
            inference_seconds=inference_seconds, total_acquisition_seconds=time.perf_counter()-acquisition_start)
        print('[UPSTREAM TAILOR]', dict(zip(tailor_upstream.ARMS, counts.sum(1).tolist())), flush=True)
        return selected
    unlabeled = UnlabeledDataset(manifest.paths, pool, eval_tf, manifest.morphology)
    loader = make_loader(unlabeled, args.pool_batch_size, args.workers, device=device)
    observed, labels, probabilities, embeddings = inference(
        model, loader, device, want_features=(method in {'hybrid','uherding_margin'}))
    if len(labels):
        raise AssertionError('Unlabeled inference must not expose ground-truth labels')
    if not np.array_equal(observed, pool):
        raise AssertionError('Unexpected pool inference order')
    if method in TAILOR_METHODS:
        from al.tailor import query, update, VERSION, ARMS
        if str(device).startswith('cuda'): torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter()-acquisition_start
        # Only already revealed labels enter the decision. Oracle is called after query.
        previous_alpha = args.tailor_alpha
        selected, arms, weights = query(pool, probabilities, manifest.labels[np.asarray(labeled)],
            previous_alpha, n_required, seed=seed+10007*args.single_pct, method=method)
        revealed = manifest.labels[selected]
        alpha, counts = update(previous_alpha, arms, revealed, args.tailor_gamma)
        args.tailor_record = dict(version=VERSION, arms=list(ARMS), gamma=args.tailor_gamma,
            queried_indices=selected.tolist(), arm_indices=arms.tolist(), class_weights=weights.tolist(),
            alpha_before=previous_alpha.tolist(), alpha_after=alpha.tolist(), arm_class_counts=counts.tolist(),
            reward_sum=float(weights[revealed].sum()), inference_seconds=inference_seconds,
            total_acquisition_seconds=time.perf_counter()-acquisition_start)
        print('[TAILOR]', dict(zip(ARMS, counts.sum(1).tolist())), flush=True)
        return selected
    if method == 'uherding_margin':
        from al.uherding import query
        # Use the same checkpoint to embed L and U; no ground-truth labels passed.
        del loader, unlabeled
        labeled_ids = np.asarray(labeled,dtype=np.int64)
        ld = UnlabeledDataset(manifest.paths, labeled_ids, eval_tf, manifest.morphology)
        ll = make_loader(ld, args.pool_batch_size, args.workers, device=device)
        seen, hidden, _, labeled_features = inference(model,ll,device,want_features=True)
        if len(hidden) or not np.array_equal(seen,labeled_ids):
            raise AssertionError('Labeled feature order changed')
        if str(device).startswith('cuda'): torch.cuda.empty_cache()
        inference_seconds = time.perf_counter() - acquisition_start
        selected, diagnostics = query(probabilities, embeddings, labeled_features,
            n_required, device=device if args.uherding_device=='model' else 'cpu',
            radius=args.uherding_radius, temperature=args.uherding_temperature)
        diagnostics['inference_seconds'] = inference_seconds
        diagnostics['total_acquisition_seconds'] = time.perf_counter() - acquisition_start
        args.uherding_diagnostics = diagnostics
        return pool[selected]
    return select_indices(method, pool, n_required, probabilities, embeddings,
                          seed=seed+10007*round_i,
                          candidate_multiplier=args.candidate_multiplier)



def single_settings(args):
    """Settings saved per run; prevents silently resuming with changed hyperparams."""
    return {**config_key(args, args.data_root), 'single_pct': args.single_pct,
            'single_initial_pct': args.single_initial_pct,
            'continue_from_pct': args.continue_from_pct,
            'single_eval_test': args.single_eval_test}


def single_config_matches(saved, current):
    """Backward compatible with single-pct runs saved before progressive mode."""
    old = dict(saved)
    new = dict(current)
    old.setdefault('continue_from_pct', None)
    new.setdefault('continue_from_pct', None)
    return old == new


def can_reuse_legacy_random_target(saved_config, current_config, method, seed,
                                   initial_indices, target_indices, previous_pct,
                                   output_root, train_size):
    """Accept completed legacy Random runs without changing any saved files.

    Legacy single-budget Random sampling used a prefix of a fixed permutation,
    so it is nested: the 2% selection is included in the already trained 5%.
    Only `continue_from_pct` may differ; all model/data hyperparameters must
    match and the requested previous labeled set must be a subset of the target.
    """
    if method != 'random' or previous_pct is None:
        return False, 'not a legacy Random continuation'
    old = dict(saved_config)
    old.setdefault('continue_from_pct', None)
    if old.get('continue_from_pct') is not None:
        return False, 'legacy run was itself progressive from a different percentage'
    current_without_parent = dict(current_config)
    current_without_parent['continue_from_pct'] = None
    if old != current_without_parent:
        return False, 'training settings differ beyond continue-from-pct'

    parent = output_root.parent / f'single_{previous_pct}pct' / method / f'seed_{seed}'
    parent_result, parent_selection = parent / 'result.json', parent / 'selection.json'
    if not parent_result.is_file() or not parent_selection.is_file():
        return False, f'previous {previous_pct}% Random result/selection not found: {parent}'
    parent_info = json.loads(parent_result.read_text(encoding='utf8'))
    parent_pool = json.loads(parent_selection.read_text(encoding='utf8'))
    if parent_pool.get('method') != method or int(parent_pool.get('seed', -1)) != int(seed):
        return False, 'previous method or seed differs'
    if any(parent_info.get('config', {}).get(k) != v
           for k, v in config_key_from_single(current_config).items()):
        return False, 'previous training settings differ'
    parent_indices = [int(i) for i in parent_pool['labeled_indices']]
    expected_parent = round(train_size * previous_pct / 100)
    if len(parent_indices) != expected_parent or len(set(parent_indices)) != expected_parent:
        return False, 'previous labeled pool size is wrong or contains duplicates'
    if not set(initial_indices).issubset(parent_indices):
        return False, 'previous pool does not contain initial labeled samples'
    if not set(parent_indices).issubset(target_indices):
        return False, 'existing target pool does not contain previous labeled pool'
    return True, 'validated nested Random subsets and unchanged model/data settings'


def config_key_from_single(config):
    """Base hyperparameters, excluding metadata specific to the single run."""
    keys = {'single_pct', 'single_initial_pct', 'continue_from_pct', 'single_eval_test'}
    return {k: v for k, v in config.items() if k not in keys}


def single_init_indices(train_size, seed, count):
    # Same initial samples for random and all uncertainty methods at a given seed.
    return np.random.default_rng(seed).permutation(train_size)[:count].tolist()


def save_single_sample_list(file_path, manifest, indices):
    csv_write(file_path, [{'index': int(i), 'path': manifest.paths[i],
                           'revealed_label': int(manifest.labels[i])}
                          for i in indices])


def run_single_warmup(seed, train, val, args, device, train_tf, eval_tf,
                      initial_indices, output_root):
    """Train one shared supervised seed model for uncertainty acquisition.

    A 5% entropy/hybrid experiment cannot acquire 5% labels from an untrained
    classifier; initial 2% supervised warmup is a real prerequisite.
    """
    warm_dir = output_root/'_warmup'/f'seed_{seed}'
    warm_dir.mkdir(parents=True, exist_ok=True)
    result_file = warm_dir/'result.json'
    checkpoint = warm_dir/'best.pt'
    settings = single_settings(args)
    if result_file.exists():
        saved = json.loads(result_file.read_text(encoding='utf8'))
        if not single_config_matches(saved['config'], settings) or saved['initial_indices'] != initial_indices:
            raise RuntimeError(f'Changed warmup settings at {result_file}. Use another --output directory.')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Warmup checkpoint not found: {checkpoint}')
        print(f'[warmup seed={seed}] Reusing trained {len(initial_indices)}-image model: {checkpoint}')
        return checkpoint
    print(f'\n[warmup seed={seed}] Train ResNet50 on {len(initial_indices)} initial labels', flush=True)
    round_seed = int(seed) + 300003
    seed_everything(round_seed, args.deterministic)
    model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=args.pretrained and not (warm_dir/'last.pt').exists()).to(device)
    info = train_round(model,
                       LabeledDataset(train, initial_indices, train_tf),
                       LabeledDataset(val, np.arange(len(val)), eval_tf),
                       args, warm_dir, device, round_seed)
    save_single_sample_list(warm_dir/'initial_samples.csv', train, initial_indices)
    atomic_json({'config': settings, 'seed': seed, 'initial_indices': initial_indices,
                 'best_epoch': info['best_epoch']}, result_file)
    del model
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return checkpoint


def tailor_parent_state(output_root, method, seed, args, train, initial):
    from al.tailor import initial_state, validate_record
    upstream = method == tailor_upstream.METHOD
    if upstream:
        initial_state, validate_record = tailor_upstream.initial_state, tailor_upstream.validate_record
    alpha = initial_state()
    previous = list(initial)
    parent = args.continue_from_pct
    chain = []
    seen = set()
    while parent != args.single_initial_pct:
        if parent in seen or parent is None or not args.single_initial_pct < parent < args.single_pct:
            raise ValueError('Invalid TAILOR lineage')
        seen.add(parent)
        stage = output_root.parent/f'single_{parent}pct'/method/f'seed_{seed}'
        if not (stage/'result.json').is_file(): raise FileNotFoundError(stage/'result.json')
        selection = json.loads((stage/'selection.json').read_text())
        result = json.loads((stage/'result.json').read_text())
        if selection['method'] != method or int(selection['seed']) != seed or selection['config'] != result['config']:
            raise ValueError('TAILOR parent identity mismatch')
        if any(result['config'].get(k) != v for k,v in config_key(args,args.data_root).items()):
            raise ValueError('TAILOR parent config mismatch')
        if len(selection['labeled_indices']) != round(len(train)*parent/100):
            raise ValueError('TAILOR parent budget mismatch')
        chain.append(selection)
        parent = selection['continued_from_pct']
    for selection in reversed(chain):
        queried = selection['queried_indices']
        if selection['labeled_indices'] != previous + queried or len(set(previous+queried)) != len(previous+queried):
            raise ValueError('TAILOR parent selection mismatch')
        if any(not 0 <= i < len(train) for i in queried): raise ValueError('TAILOR index out of range')
        weights = tailor_upstream.class_weights(train.labels[previous]) if upstream else 1.0/(8*np.maximum(np.bincount(train.labels[previous],minlength=8),1))
        alpha = validate_record(selection['tailor_state'], queried, alpha, train.labels[queried], weights, args.tailor_gamma)
        previous += queried
    return alpha, previous


def validate_tailor_selection(selection, previous, alpha, train, args):
    from al.tailor import validate_record
    upstream = selection['method'] == tailor_upstream.METHOD
    if upstream: validate_record = tailor_upstream.validate_record
    queried = selection['queried_indices']
    if selection['labeled_indices'] != previous + queried or len(set(previous+queried)) != len(previous+queried):
        raise ValueError('TAILOR selection mismatch')
    if any(not 0 <= i < len(train) for i in queried): raise ValueError('TAILOR index out of range')
    weights = tailor_upstream.class_weights(train.labels[previous]) if upstream else 1.0/(8*np.maximum(np.bincount(train.labels[previous],minlength=8),1))
    validate_record(selection['tailor_state'], queried, alpha, train.labels[queried], weights, args.tailor_gamma)


def write_tailor_artifacts(selection, out):
    record = selection['tailor_state']
    atomic_json(record, out/'tailor_state.json')
    # State is canonical in selection.json; exports can be regenerated on resume.
    atomic_json({k:v for k,v in record.items() if k not in {'queried_indices','arm_indices'}}, out/'acquisition_diagnostics.json')
    # For upstream multiclass, log positive and negative counts separately.
    if record.get('version') == tailor_upstream.VERSION:
        csv_write(out/'tailor_arm_history.csv', [dict(arm=arm, acquired=sum(record['arm_class_counts'][i]),
            reward=sum(n*w for n,w in zip(record['arm_class_counts'][i],record['class_weights'])),
            **{f'class_{c}_count':n for c,n in enumerate(record['arm_class_counts'][i])},
            **{f'positive_stats_after_{c}':v for c,v in enumerate(record['stats_after'][0][i])},
            **{f'negative_stats_after_{c}':v for c,v in enumerate(record['stats_after'][1][i])})
            for i,arm in enumerate(record['arms'])])
        return
    csv_write(out/'tailor_arm_history.csv', [dict(arm=arm, acquired=sum(record['arm_class_counts'][i]),
        reward=sum(n*w for n,w in zip(record['arm_class_counts'][i],record['class_weights'])),
        **{f'class_{c}_count':n for c,n in enumerate(record['arm_class_counts'][i])},
        **{f'alpha_after_{c}':v for c,v in enumerate(record['alpha_after'][i])})
        for i,arm in enumerate(record['arms'])])


def run_single(method, seed, train, val, test, args, device, train_tf, eval_tf, output_root):
    """Train exactly one TARGET labeled-budget classifier, no prior AL rounds.

    Random:  one classifier training at the requested percentage.
    Others: a shared supervised initial-pct model -> query to target -> one
            target classifier training, for a scientifically valid AL query.
    """
    target = round(len(train) * args.single_pct / 100)
    start_count = round(len(train) * args.single_initial_pct / 100)
    if not (1 <= start_count <= target <= len(train)):
        raise ValueError('Initial labeled count must be >=1 and <= target')
    initial = single_init_indices(len(train), seed, start_count)
    settings = single_settings(args)
    reference = None
    if args.morphology_cache and target == start_count:
        from morphology.reference import Reference
        ref = Reference(args.baseline_reference)
        try:
            baseline_initial = ref.stage(5, 'random', seed, train, args.data_root, settings)['initial_indices']
        finally:
            ref.close()
        if baseline_initial != initial:
            raise ValueError('Initial 2% IDs differ from baseline')
    if args.morphology_cache and target > start_count:
        from morphology.reference import Reference
        ref = Reference(args.baseline_reference)
        try:
            # Margin reference supplies protocol/initial-ID validation for modern AL.
            reference_method = 'margin' if method in MODERN_METHODS else method
            reference_settings = {k:v for k,v in settings.items() if k not in {'uherding','typiclust','tailor','oo4al'}}
            reference = ref.stage(args.single_pct, reference_method, seed, train, args.data_root, reference_settings)
        finally:
            ref.close()
        if reference['initial_indices'] != initial:
            raise ValueError('Initial permutation differs from baseline initial IDs')
        baseline_parent = reference.get('continued_from_pct')
        if args.single_pct == 50 and method == 'entropy' and baseline_parent != 40:
            raise ValueError('Baseline Entropy 50% does not continue from 40%; repair baseline before comparison')
        if args.continue_from_pct != (baseline_parent or args.single_initial_pct):
            raise ValueError(f'Baseline lineage requires parent {baseline_parent or args.single_initial_pct}%')
    out = output_root/method/f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    result_file = out/'result.json'
    selection_file = out/'selection.json'
    if method in TAILOR_METHODS:
        args.tailor_alpha, tailor_previous = tailor_parent_state(output_root, method, seed, args, train, initial)
    if result_file.exists():
        saved = json.loads(result_file.read_text(encoding='utf8'))
        if not single_config_matches(saved['config'], settings):
            # A previously completed random 5% run may have been produced
            # before the explicit progressive option was added. As long as
            # the 2% labeled set is a subset and the model/data settings are
            # identical, it remains a valid Random baseline: do NOT retrain.
            reusable = False
            reason = 'could not inspect the saved sample selection'
            if selection_file.is_file():
                old_selection = json.loads(selection_file.read_text(encoding='utf8'))
                target_ids = [int(i) for i in old_selection.get('labeled_indices', [])]
                if (old_selection.get('method') == method and
                        int(old_selection.get('seed', -1)) == int(seed) and
                        len(target_ids) == target and len(set(target_ids)) == target and
                        single_config_matches(old_selection.get('config', {}), saved['config'])):
                    reusable, reason = can_reuse_legacy_random_target(
                        saved['config'], settings, method, seed, initial,
                        target_ids, args.continue_from_pct, output_root, len(train))
                else:
                    reason = 'existing target selection differs from completed run'
            if reusable:
                print(f'[single {method} seed={seed}] Existing {args.single_pct}% '
                      f'Random model is compatible with progressive '
                      f'{args.continue_from_pct}% -> {args.single_pct}% ({reason}).')
                print('  Reusing completed training unchanged; no checkpoints or results overwritten.')
                return
            raise RuntimeError(
                f'Changed settings at {result_file}. Cannot safely reuse existing '
                f'{args.single_pct}% result ({reason}). Existing files are untouched. '
                f'Use a different --output directory to retrain.')
        if method in TAILOR_METHODS:
            selection = json.loads(selection_file.read_text())
            if selection['config'] != settings or selection['method'] != method or selection['seed'] != seed or len(selection['labeled_indices']) != target:
                raise ValueError('TAILOR completed selection metadata mismatch')
            validate_tailor_selection(selection, tailor_previous, args.tailor_alpha, train, args)
            write_tailor_artifacts(selection, out)
        if method == oo4al_upstream.METHOD:
            selection=json.loads(selection_file.read_text())
            if selection.get('config') != settings: raise ValueError('OO4AL completed config mismatch')
            diagnostics=oo4al_upstream.validate_selection(selection,output_root,len(train),initial,seed,args.continue_from_pct,args.single_pct)
            atomic_json(diagnostics,out/'acquisition_diagnostics.json')
        if method in upstream_geometry.METHODS:
            selection=json.loads(selection_file.read_text())
            diagnostics=selection['upstream_acquisition']
            if selection.get('config')!=settings or selection.get('method')!=method or diagnostics.get('provenance')!=upstream_geometry.provenance(method):
                raise ValueError('Completed upstream selection metadata mismatch')
            atomic_json(diagnostics,out/'acquisition_diagnostics.json')
        print(f'[single {method} seed={seed}] {args.single_pct}% already completed; skipping')
        return

    if selection_file.exists():
        selection = json.loads(selection_file.read_text(encoding='utf8'))
        if not single_config_matches(selection['config'], settings) or selection['seed'] != seed or selection['method'] != method:
            raise RuntimeError(f'Saved selection has different settings: {selection_file}')
        labeled = [int(i) for i in selection['labeled_indices']]
        queried = [int(i) for i in selection['queried_indices']]
        prev_count = int(selection.get('previous_labeled_count', start_count))
        if len(labeled) != target or len(set(labeled)) != target:
            raise AssertionError('Saved target pool has incorrect count / duplicates')
        if not set(initial).issubset(labeled):
            raise AssertionError('Saved selected pool does not contain the initial 2% set')
        if len(queried) != target-prev_count:
            raise AssertionError('Saved acquired sample count is inconsistent')
        print(f'[single {method} seed={seed}] Reusing saved selection {args.single_pct}%')
    else:
        if reference is not None and (method == 'random' or args.replay_selection):
            old_pct = args.continue_from_pct
            if old_pct == args.single_initial_pct:
                previous = initial
            else:
                prev_dir = output_root.parent/f'single_{old_pct}pct'/method/f'seed_{seed}'
                if not (prev_dir/'result.json').is_file():
                    raise FileNotFoundError(f'Complete parent first: {prev_dir}')
                prev_result = json.loads((prev_dir/'result.json').read_text())
                if any(prev_result['config'].get(k)!=v for k,v in config_key(args,args.data_root).items()):
                    raise ValueError('Parent configuration mismatch')
                previous = json.loads((prev_dir/'selection.json').read_text())['labeled_indices']
            labeled = reference['labeled_indices']
            prev_count = len(previous)
            if prev_count != round(len(train)*old_pct/100) or not set(previous).issubset(labeled):
                raise ValueError('Baseline selection is not progressive from requested parent')
            previous_set = set(previous)
            queried = [i for i in labeled if i not in previous_set]
            print(f'[reference replay] {method}: identical baseline labeled IDs ({target})')
        elif args.continue_from_pct is not None:
            old_pct = int(args.continue_from_pct)
            if not (1 <= old_pct < args.single_pct):
                raise ValueError('--continue-from-pct must be lower than --single-pct')
            prev_dir = output_root.parent/f'single_{old_pct}pct'/method/f'seed_{seed}'
            if old_pct == args.single_initial_pct:
                prev_dir = output_root.parent/f'single_{old_pct}pct'/'random'/f'seed_{seed}'
            prev_selection = prev_dir/'selection.json'
            prev_result = prev_dir/'result.json'
            prev_checkpoint = prev_dir/'best.pt'
            # Random acquisition needs the previous selected pool, not model weights.
            required = (prev_selection, prev_result) if method in ({'random'} | RAW_MORPH_METHODS) else (prev_selection, prev_result, prev_checkpoint)
            missing = [str(f) for f in required if not f.is_file()]
            if missing:
                raise FileNotFoundError(
                    f'Cannot continue {old_pct}% -> {args.single_pct}%. Missing: {missing}. '
                    f'Run --single-pct {old_pct} --method {method} --seed {seed} first.')
            sel = json.loads(prev_selection.read_text(encoding='utf8'))
            result = json.loads(prev_result.read_text(encoding='utf8'))
            expected_method = 'random' if old_pct == args.single_initial_pct else method
            if sel.get('method') != expected_method or int(sel.get('seed', -1)) != seed:
                raise RuntimeError('Previous selection does not match method or seed')
            # Prevent silently comparing AL runs with differing model/training settings.
            prev_cfg = result.get('config', {})
            current_cfg = config_key(args, args.data_root)
            # PAL46-WC only: audited Fixed-50 warmup, unchanged target training.
            if old_pct == args.single_initial_pct:
                if (prev_cfg.get('pal46_mode') != 'warmup' or prev_cfg.get('patience') != 50
                    or prev_cfg.get('single_pct') != 2 or current_cfg['patience'] != 10
                    or sel.get('config') != prev_cfg or sel.get('acquisition_executed') is not False
                    or sel.get('labeled_indices') != initial):
                    raise ValueError('PAL46-WC requires audited Fixed-50 warmup')
                prev_cfg = dict(prev_cfg)
                prev_cfg['patience'] = 10  # comparison only; persisted source untouched
                if prev_cfg.get('morphology'):
                    if prev_cfg['morphology'].get('selection_protocol') != 'warmup_audit':
                        raise ValueError('Unexpected warmup morphology protocol')
                    prev_cfg['morphology'] = dict(prev_cfg['morphology'], selection_protocol='independent')
            if any(prev_cfg.get(k) != v for k, v in current_cfg.items()
                   if not (method in MODERN_METHODS and old_pct == args.single_initial_pct and k in {'uherding','typiclust','tailor','oo4al'})):
                raise RuntimeError('Training hyperparameters differ from previous percentage. '
                                   'Use the same parameters and output directory.')
            previous = [int(i) for i in sel['labeled_indices']]
            expected = round(len(train)*old_pct/100)
            if len(previous) != expected or len(set(previous)) != expected:
                raise AssertionError('Previous labeled set size or uniqueness is invalid')
            if not set(initial).issubset(previous):
                raise AssertionError('Previous labeled set differs from initial seed set')
            if method in TAILOR_METHODS and previous != tailor_previous:
                raise ValueError('TAILOR parent IDs differ from validated chain')
            prev_count = len(previous)
            needed = target-prev_count
            if method in ({'random'} | RAW_MORPH_METHODS):
                queried = acquire(None, train, previous, needed, method, args,
                                  eval_tf, device, seed, round_i=(1 if reference is not None and reference.get('continued_from_pct') is None else args.single_pct)).tolist()
            else:
                query_model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=False).to(device)
                load_weights(query_model, prev_checkpoint, device)
                queried = acquire(query_model, train, previous, needed, method, args,
                                  eval_tf, device, seed, round_i=(1 if reference is not None and reference.get('continued_from_pct') is None else args.single_pct)).tolist()
                del query_model
                if str(device).startswith('cuda'): torch.cuda.empty_cache()
            labeled = previous + queried
            print(f'[single {method} seed={seed}] Incremental AL '
                  f'{old_pct}% -> {args.single_pct}%: +{needed} labels', flush=True)
        elif method == 'random':
            labeled = single_init_indices(len(train), seed, target)
            queried = labeled[start_count:]
            prev_count = start_count
        else:
            if target == start_count:
                labeled, queried = initial, []
            else:
                # Direct single-budget mode needs a 2% labeled warmup for
                # uncertainty sampling. For exactly one training per command,
                # first train 2%, then use --continue-from-pct 2.
                checkpoint = run_single_warmup(seed, train, val, args, device,
                                              train_tf, eval_tf, initial, output_root)
                query_model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=False).to(device)
                load_weights(query_model, checkpoint, device)
                queried = acquire(query_model, train, initial, target-start_count,
                                  method, args, eval_tf, device, seed, round_i=1).tolist()
                del query_model
                if str(device).startswith('cuda'): torch.cuda.empty_cache()
                labeled = initial + queried
            prev_count = start_count
        if len(labeled) != target or len(set(labeled)) != target:
            raise AssertionError('Selected pool has incorrect count / duplicates')
        if any(i < 0 or i >= len(train) for i in labeled):
            raise AssertionError('Selected pool contains out-of-bounds index')
        selection = {'config': settings, 'method': method, 'seed': seed,
                     'initial_indices': initial, 'queried_indices': queried,
                     'previous_labeled_count': prev_count,
                     'continued_from_pct': args.continue_from_pct,
                     'labeled_indices': labeled}
        if method == oo4al_upstream.METHOD:
            selection['upstream_acquisition'] = args.oo4al_diagnostics
            oo4al_upstream.validate_selection(selection,output_root,len(train),initial,seed,args.continue_from_pct,args.single_pct)
        if method in upstream_geometry.METHODS:
            selection['upstream_acquisition'] = args.upstream_geometry_diagnostics
        if method in TAILOR_METHODS:
            selection['tailor_state'] = args.tailor_record
            validate_tailor_selection(selection, tailor_previous, args.tailor_alpha, train, args)
        atomic_json(selection, selection_file)
    if method in TAILOR_METHODS:
        validate_tailor_selection(selection, tailor_previous, args.tailor_alpha, train, args)
        write_tailor_artifacts(selection, out)
    if method == 'uherding_margin' and hasattr(args, 'uherding_diagnostics'):
        atomic_json(args.uherding_diagnostics, out/'acquisition_diagnostics.json')
    if method == oo4al_upstream.METHOD:
        diagnostics=oo4al_upstream.validate_selection(selection,output_root,len(train),initial,seed,args.continue_from_pct,args.single_pct)
        atomic_json(diagnostics,out/'acquisition_diagnostics.json')
    if method in upstream_geometry.METHODS:
        diagnostics=selection['upstream_acquisition']
        if diagnostics.get('provenance') != upstream_geometry.provenance(method):
            raise ValueError('Upstream acquisition provenance mismatch')
        atomic_json(diagnostics,out/'acquisition_diagnostics.json')
    if method in TYPICLUST_METHODS and hasattr(args, 'typiclust_diagnostics'):
        atomic_json(args.typiclust_diagnostics, out/'acquisition_diagnostics.json')
    save_single_sample_list(out/'labeled_samples.csv', train, labeled)
    print(f'\n[single {method} seed={seed}] Target={args.single_pct}% '
          f'({target} labels); initial={start_count}, queried={len(queried)}', flush=True)
    round_seed = int(seed) + 300003
    seed_everything(round_seed, args.deterministic)
    model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=args.pretrained and not (out/'last.pt').exists()).to(device)
    tic = time.perf_counter()
    info = train_round(model, LabeledDataset(train, labeled, train_tf),
                       LabeledDataset(val, np.arange(len(val)), eval_tf),
                       args, out, device, round_seed)
    val_info = evaluate_and_save(model, val, eval_tf, args, device, out, 'val', seed)
    row = {'method': method, 'seed': seed, 'round': 0,
           'label_pct': args.single_pct, 'labeled_count': target,
           'initial_count': start_count, 'acquired': len(queried),
           'training_seconds': round(time.perf_counter()-tic,2),
           'best_epoch': info['best_epoch'],
           **{f'val_{k}': v for k, v in val_info.items()}}
    if args.single_eval_test:
        test_info = evaluate_and_save(model, test, eval_tf, args, device, out, 'test', seed)
        row.update({f'test_{k}': v for k, v in test_info.items()})
    csv_write(out/'history.csv', [row])
    atomic_json({'config': settings, 'metrics': row}, result_file)
    print(f"  val top1={val_info['top1']:.2f} top2={val_info['top2']:.2f} "
          f"macro_f1={val_info['macro_f1']:.2f} MAPE={val_info['clean_mape_soft']:.3f}%", flush=True)
    del model
    if str(device).startswith('cuda'): torch.cuda.empty_cache()



def run_al(method, seed, train, val, test, args, device, train_tf, eval_tf, schedule, output_root):
    output_dir = output_root/method/f'seed_{seed}'
    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = output_dir/'state.json'
    settings = config_key(args, args.data_root)
    initial = np.random.default_rng(seed).permutation(len(train))[:schedule[0][1]].tolist()
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding='utf8'))
        if state['config'] != settings:
            raise RuntimeError(f'Changed settings at {state_file}. Use another --output directory.')
        labeled = list(map(int, state['labeled_indices']))
        completed = int(state['completed_round'])
        history = state['history']
        if completed >= 0 and len(labeled) != schedule[completed][1]:
            raise AssertionError('Saved pool size differs from expected budget')
        if not set(initial).issubset(set(labeled)):
            raise AssertionError('Initial pool differs from stored state')
    else:
        labeled, completed, history = initial, -1, []
        atomic_json({'config': settings, 'method': method, 'seed': seed,
                     'initial_indices': initial, 'labeled_indices': labeled,
                     'completed_round': completed, 'history': history}, state_file)
    limit = len(schedule) if args.max_rounds is None else min(args.max_rounds, len(schedule))
    for i in range(completed+1, limit):
        pct, target = schedule[i]
        round_dir = output_dir/f'round_{i:02d}'
        round_dir.mkdir(parents=True, exist_ok=True)
        query_file = round_dir/'queried_indices.json'
        needed = target-len(labeled)
        if needed < 0: raise AssertionError('Invalid label budget/state')
        if query_file.exists():
            new_ids = [int(j) for j in json.loads(query_file.read_text())]
        elif i == 0:
            new_ids = []
            atomic_json(new_ids, query_file)
        else:
            # Earlier checkpoint is indispensable for uncertainty queries.
            previous = output_dir/f'round_{i-1:02d}'/'best.pt'
            if method != 'random' and not previous.exists():
                raise FileNotFoundError(f'Previous AL checkpoint missing: {previous}')
            if method == 'random':
                new_ids = acquire(None, train, labeled, needed, method, args,
                                  eval_tf, device, seed, i).tolist()
            else:
                previous_model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=False).to(device)
                load_weights(previous_model, previous, device)
                new_ids = acquire(previous_model, train, labeled, needed, method, args,
                                  eval_tf, device, seed, i).tolist()
                del previous_model
                if str(device).startswith('cuda'): torch.cuda.empty_cache()
            atomic_json(new_ids, query_file)
        if len(new_ids) != needed or len(set(new_ids)) != len(new_ids):
            raise AssertionError('Wrong number of acquired samples or duplicated acquisition')
        if set(new_ids).intersection(labeled):
            raise AssertionError('Already-labeled sample acquired again')
        if any(j < 0 or j >= len(train) for j in new_ids):
            raise AssertionError('Out-of-range acquired sample')
        updated = labeled + new_ids
        print(f'\n[{method} seed={seed}] R{i:02d}, {pct}% labels, '
              f'count={len(updated)} (+{needed}), pool={len(train)-len(updated)}', flush=True)
        round_seed = int(seed) + 300003  # exactly same random init across rounds and methods
        seed_everything(round_seed, args.deterministic)
        model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=args.pretrained and not (round_dir/'last.pt').exists()).to(device)
        # If checkpoint exists from interrupted training, model loads it in train_round.
        tic = time.perf_counter()
        train_ds = LabeledDataset(train, updated, train_tf)
        val_ds = LabeledDataset(val, np.arange(len(val)), eval_tf)
        train_info = train_round(model, train_ds, val_ds, args, round_dir, device, round_seed)
        val_info = evaluate_and_save(model, val, eval_tf, args, device, round_dir, 'val', seed)
        elapsed = time.perf_counter() - tic
        row = {'method': method, 'seed': seed, 'round': i, 'label_pct': pct,
               'labeled_count': len(updated), 'acquired': len(new_ids),
               'training_seconds': round(elapsed, 2),
               'best_epoch': train_info['best_epoch'],
               **{f'val_{k}': v for k, v in val_info.items()}}
        if i == len(schedule)-1:
            test_info = evaluate_and_save(model, test, eval_tf, args, device, round_dir, 'test', seed)
            row.update({f'test_{k}': v for k, v in test_info.items()})
        # Store revealed query labels only AFTER acquisition (never available to query methods).
        queried = [{'index': k, 'path': train.paths[k], 'revealed_label': int(train.labels[k])}
                   for k in new_ids]
        csv_write(round_dir/'queried_samples.csv', queried)
        history.append(row)
        labeled = updated
        atomic_json({'config': settings, 'method': method, 'seed': seed,
                     'initial_indices': initial, 'labeled_indices': labeled,
                     'completed_round': i, 'history': history}, state_file)
        csv_write(output_dir/'history.csv', history)
        if args.keep_checkpoints == 'latest' and i > 0:
            (output_dir/f'round_{i-1:02d}'/'best.pt').unlink(missing_ok=True)
        print(f"  val top1={val_info['top1']:.2f} top2={val_info['top2']:.2f} "
              f"macro_f1={val_info['macro_f1']:.2f} MAPE={val_info['clean_mape_soft']:.3f}%", flush=True)
        del model
        if str(device).startswith('cuda'): torch.cuda.empty_cache()
    if completed >= limit-1:
        print(f'[{method} seed={seed}] Already completed through requested limit.')


def run_full(seed, train, val, test, args, device, train_tf, eval_tf, output_root):
    full_dir = output_root/'full_supervised'/f'seed_{seed}'
    full_dir.mkdir(parents=True, exist_ok=True)
    state_file = full_dir/'result.json'
    if state_file.exists():
        existing = json.loads(state_file.read_text())
        if existing['config'] != config_key(args, args.data_root):
            raise RuntimeError('Full supervised config changed; use another output path')
        print(f'[full_supervised seed={seed}] Completed, skip')
        return
    print(f'\n[full_supervised seed={seed}] 100%, n={len(train)}', flush=True)
    round_seed = int(seed)+300003
    seed_everything(round_seed, args.deterministic)
    model = make_model(args.backend, morphology=bool(args.morphology_cache), pretrained=args.pretrained and not (full_dir/'last.pt').exists()).to(device)
    t = time.perf_counter()
    info = train_round(model,
                       LabeledDataset(train, np.arange(len(train)), train_tf),
                       LabeledDataset(val, np.arange(len(val)), eval_tf),
                       args, full_dir, device, round_seed)
    val_info = evaluate_and_save(model, val, eval_tf, args, device, full_dir, 'val', seed)
    test_info = evaluate_and_save(model, test, eval_tf, args, device, full_dir, 'test', seed)
    row = {'method': 'full_supervised', 'seed': seed, 'round': 0,
           'label_pct': 100, 'labeled_count': len(train), 'acquired': len(train),
           'training_seconds': round(time.perf_counter()-t,2),
           'best_epoch': info['best_epoch'],
           **{f'val_{k}': v for k,v in val_info.items()},
           **{f'test_{k}': v for k,v in test_info.items()}}
    atomic_json({'config': config_key(args, args.data_root), 'metrics': row}, state_file)
    csv_write(full_dir/'history.csv', [row])
    del model
    if str(device).startswith('cuda'): torch.cuda.empty_cache()


def main():
    args = args_parser()
    if args.device == 'auto': args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)
    data_root = Path(args.data_root).expanduser().resolve()
    args.data_root = str(data_root)
    print('Data root:', data_root, 'Device:', device, 'Backend:', args.backend)
    print('No BYOL. ImageNet supervised pretrained:', args.pretrained)
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.pool_batch_size < 1:
        raise ValueError('Epochs, patience and batch sizes must be positive')
    if args.single_pct is not None:
        if args.continue_from_pct is not None and not (1 <= args.continue_from_pct < args.single_pct):
            raise ValueError('--continue-from-pct must be smaller than --single-pct')
        if not (1 <= args.single_pct <= 100):
            raise ValueError('--single-pct must be between 1 and 100')
        if not (1 <= args.single_initial_pct <= args.single_pct):
            raise ValueError('--single-initial-pct must be between 1 and --single-pct')
        if args.max_rounds is not None:
            raise ValueError('--max-rounds is only for sequential AL mode, not --single-pct')
    train = read_manifest(args.data_root, 'train')
    val = read_manifest(args.data_root, 'val')
    test = read_manifest(args.data_root, 'test')
    verify_manifests(train, val, test, check_files=not args.skip_file_check and not args.dry_run)
    if args.morphology_cache:
        from morphology.cache import attach, digest
        cache = Path(args.morphology_cache).expanduser().resolve()
        args.morphology_digest = digest(cache)
        manifests = attach(data_root, {'train':train,'val':val,'test':test}, cache)
        train,val,test = (manifests[s] for s in ('train','val','test'))
        if args.single_pct == args.single_initial_pct and args.methods != ['random']:
            raise ValueError('Use random for the shared initial morphology warmup')
        if Path(args.output).resolve() == Path(args.baseline_reference).resolve():
            raise ValueError('Morphology output must differ from baseline reference')
        # Refuse mixing architectures even when different methods/stages are requested.
        for existing in Path(args.output).glob('single_*pct/*/seed_*/result.json'):
            cfg = json.loads(existing.read_text())['config']
            m = cfg.get('morphology')
            if (existing.parent.parent.parent.name == 'single_2pct' and cfg.get('pal46_mode') == 'warmup'
                and cfg.get('patience') == 50 and m and m.get('selection_protocol') == 'warmup_audit'):
                m = dict(m, selection_protocol='independent')
            if m != config_key(args,args.data_root)['morphology']:
                raise ValueError(f'Output contains incompatible experiment: {existing}')
        print('Morphology fusion enabled; original-image descriptors + baseline RGB augmentation')

    if args.single_pct is not None:
        count = round(len(train) * args.single_pct / 100)
        initial_count = round(len(train) * args.single_initial_pct / 100)
        if not (1 <= initial_count <= count):
            raise ValueError('Rounded initial label count must be >=1 and <= target count')
        print(f'Train={len(train)}, val={len(val)}, test={len(test)}')
        print(f'SINGLE MODE: {args.single_pct}% = {count} labeled images, '
              f'{args.single_initial_pct}% initial = {initial_count}; '
              f'methods={args.methods}; seeds={args.seeds}')
        if args.continue_from_pct is not None:
            print(f'PROGRESSIVE MODE: target {args.single_pct}%, '
                  f'continue from completed {args.continue_from_pct}%.')
        elif any(m != 'random' for m in args.methods) and count > initial_count:
            print('Note: uncertainty/hybrid methods train one shared '
                  f'{args.single_initial_pct}% warmup model per seed before the target model.')
        if args.dry_run:
            print('DRY RUN: no training started. (Image existence check skipped.)')
            return
        if args.skip_file_check:
            print('WARNING: Image file checks skipped; loader may fail if paths are missing.')
        train_tf, eval_tf = make_transforms(args.image_size)
        output_root = Path(args.output).expanduser().resolve()/f'single_{args.single_pct}pct'
        output_root.mkdir(parents=True, exist_ok=True)
        atomic_json({'mode':'single', 'data_root': args.data_root,
                     'split_sizes': {'train':len(train),'val':len(val),'test':len(test)},
                     'settings': single_settings(args), 'methods':args.methods,
                     'seeds': args.seeds, 'label_pct': args.single_pct,
                     'labeled_count': count, 'initial_count': initial_count},
                    output_root/'experiment.json')
        for seed in args.seeds:
            if args.include_full:
                run_full(seed, train, val, test, args, device, train_tf, eval_tf, output_root)
            for method in args.methods:
                run_single(method, seed, train, val, test, args, device, train_tf,
                           eval_tf, output_root)
        print('\nFinished single-budget experiment. Run: python src/plot_al.py --input', output_root)
        return
    schedule = budgets(len(train), args.start_pct, args.max_pct, args.step_pct)
    print(f'Train={len(train)}, val={len(val)}, test={len(test)}, rounds={len(schedule)}')
    print('Budget:', ' '.join(f'R{i}:{pct}%={count}' for i,(pct,count) in enumerate(schedule)))
    if args.dry_run:
        print('DRY RUN: no training started. (Image existence check skipped.)')
        return
    if args.skip_file_check:
        print('WARNING: Image file checks skipped; loader may fail if paths are missing.')
    train_tf, eval_tf = make_transforms(args.image_size)
    output_root = Path(args.output).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json({'data_root': args.data_root, 'split_sizes': {'train': len(train),
                 'val':len(val),'test':len(test)}, 'settings': config_key(args,args.data_root),
                 'methods': args.methods, 'seeds': args.seeds,
                 'schedule': [{'round': i, 'label_pct': pct, 'n': n}
                              for i,(pct,n) in enumerate(schedule)]}, output_root/'experiment.json')
    for seed in args.seeds:
        if args.include_full:
            run_full(seed, train, val, test, args, device, train_tf, eval_tf, output_root)
        for method in args.methods:
            run_al(method, seed, train, val, test, args, device, train_tf, eval_tf, schedule, output_root)
    print('\nFinished requested experiments. Run: python src/plot_al.py --input', output_root)


if __name__ == '__main__':
    main()