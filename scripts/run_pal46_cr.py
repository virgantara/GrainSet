#!/usr/bin/env python3
"""PAL46-CR: fixed replay of revised native PAL46-WC selections (seed 42)."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import run_pal46 as base

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'runs/pal46/native_fixed50'
OUT = ROOT / 'runs/pal46/replay_fixed50'
ARCHS = ('rgb', 'morphology')
BUDGETS = base.BUDGETS
METHODS = base.METHODS
METRICS = ('val_macro_f1', 'val_top1', 'val_balanced_accuracy',
           'val_recall_im', 'val_impurity_mae_pp_soft', 'val_impurity_mae_pp_hard',
           'val_im_brier', 'val_im_ece_pp', 'val_multiclass_ece_pp')
FILES = ('result.json', 'selection.json', 'labeled_samples.csv', 'history.csv',
         'val_predictions.npz', 'val_metrics.json', 'val_confusion.csv')
SEED = 42
require = base.require
read = base.read


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path, expected):
    require(path.is_file() and sha(path) == expected, f'Fingerprint mismatch: {path}')


def audit_sources(native, train, data_root, protocol, methods, budgets,
                  *, check_checkpoints=True):
    """Offline tests may omit .pt; CLI always checks checkpoints."""
    warm, sources, provenance = {}, {}, {}
    hashes = {}
    def cached_sha(p):
        if p not in hashes:
            hashes[p] = sha(p)
        return hashes[p]
    for i, arch in enumerate(ARCHS):
        root = native / arch
        pv = read(root / 'wc_provenance.json')
        require(pv['profile'] == 'pal46_wc_fixed50_warmup_only' and pv['seed'] == SEED
                and pv['architecture'] == arch and pv['target_patience'] == 10
                and pv['target_epochs'] == 50, f'{root}: wrong WC provenance')
        provenance[i] = pv
        w = base.stage(root, 2, 'random', SEED)
        for name, expected in pv['warmup_files_sha256'].items():
            if name == 'best.pt' and not check_checkpoints:
                continue
            require(cached_sha(w / name) == expected, f'{w}: changed {name}')
        warm[i] = base.load_source(w, train, data_root, 2, 'random', SEED, None,
                                   dict(protocol, patience=50), bool(i))
        cfg = warm[i]['config']
        require(cfg['pal46_mode'] == 'warmup' and cfg['patience'] == 50,
                f'{w}: not audited Fixed-50 warmup')
        for method in methods:
            parent, previous = w, warm[i]['ids']
            for b in budgets:
                path = base.stage(root, b, method, SEED)
                s = base.load_source(path, train, data_root, b, method, SEED,
                                     previous, protocol, bool(i))
                require(not s['legacy_5pct_parent_none'], f'{path}: legacy selection is forbidden')
                bind = read(path / 'wc_parent.json')
                require(bind['parent_result_sha256'] == cached_sha(parent / 'result.json')
                        and bind['parent_selection_sha256'] == cached_sha(parent / 'selection.json'),
                        f'{path}: parent metadata mismatch')
                if check_checkpoints:
                    require(bind['parent_checkpoint_sha256'] == cached_sha(parent / 'best.pt'),
                            f'{path}: parent checkpoint mismatch')
                    require((path / 'best.pt').is_file(), f'{path}: missing best.pt')
                for f in FILES:
                    require((path / f).is_file(), f'{path}: missing {f}')
                require(s['config']['data_root'] == str(data_root), f'{path}: data root mismatch')
                if i:
                    require(s['config']['morphology']['cache_sha256'] ==
                            cfg['morphology']['cache_sha256'], f'{path}: cache mismatch')
                if method == 'oo4al_upstream_rankedms':
                    oo = s['config']['oo4al']
                    require(oo['upstream_selector_unmodified'] is True and
                            oo['training'] == 'unified_grainset_no_cmam', f'{path}: wrong RMS protocol')
                r = s['metrics']
                require(r['method'] == method and r['seed'] == SEED and r['label_pct'] == b
                        and r['labeled_count'] == len(s['ids']) and r['acquired'] == len(s['query']),
                        f'{path}: metric metadata mismatch')
                s['source_prediction_sha256'] = cached_sha(path / 'val_predictions.npz')
                sources[i, method, b] = s
                parent, previous = path, s['ids']
    require(warm[0]['ids'] == warm[1]['ids'], 'RGB and morphology warm-up IDs differ')
    return warm, sources, provenance


def verify_code(warm, provenance):
    for i in range(2):
        pv = provenance[i]
        for f, expected in warm[i]['config']['source_code_sha256'].items():
            verify_hash(ROOT / f, expected)
        for f, expected in pv['dependency_sha256'].items():
            verify_hash(ROOT / f, expected)
        for f, k in [('src/train_al.py', 'original_train_sha256'),
                     ('src/train_al_pal46wc.py', 'wc_entrypoint_sha256'),
                     ('scripts/run_pal46_wc.py', 'runner_sha256')]:
            verify_hash(ROOT / f, pv[k])
    paths = ('src/train_al.py', 'src/al/engine.py', 'src/al/data.py', 'src/al/purity.py',
             'src/morphology/model.py', 'scripts/run_pal46.py', 'scripts/run_pal46_cr.py')
    return {p: sha(ROOT / p) for p in paths}


def csv_atomic(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def prediction_metrics(path, manifest=None):
    """15 equal-width bins; IM ECE uses positive-class probability, not max-confidence."""
    with np.load(path, allow_pickle=False) as z:
        y=z['y_true']; p=z['probabilities'].astype(np.float64); pred=z['y_pred']; paths=z['paths']
    require(y.shape==(3095,) and p.shape==(3095,8) and pred.shape==y.shape
            and paths.shape==y.shape and np.all((y>=0)&(y<8)) and np.isfinite(p).all()
            and np.all((p>=0)&(p<=1)) and np.allclose(p.sum(1),1,atol=1e-6)
            and np.array_equal(pred,p.argmax(1)),f'{path}: invalid validation predictions')
    if manifest is not None:
        require(np.array_equal(paths,np.asarray(manifest.paths)) and np.array_equal(y,np.asarray(manifest.labels)),
                f'{path}: validation manifest mismatch')
    def ece(q,t):
        bins=np.minimum((q*15).astype(int),14)
        return float(100*sum(np.count_nonzero(bins==k)*abs(q[bins==k].mean()-t[bins==k].mean())
                             for k in range(15) if np.any(bins==k))/len(q))
    q=p[:,7]; t=(y==7).astype(float)
    return dict(val_im_brier=float(np.mean((q-t)**2)),val_im_ece_pp=ece(q,t),
                val_multiclass_ece_pp=ece(p.max(1),(pred==y).astype(float)))


def contrasts(cells, method, budget):
    rows = []
    for metric in METRICS:
        a, b, c, d = (cells[k][metric] for k in ('F00', 'F01', 'F10', 'F11'))
        rows.append(dict(method=method, budget=budget, metric=metric,
                         F00=a, F01=b, F10=c, F11=d,
                         representation_rgb_selection=b-a,
                         representation_morph_selection=d-c,
                         acquisition_rgb_classifier=c-a,
                         acquisition_morph_classifier=d-b,
                         representation_main_effect=((b-a)+(d-c))/2,
                         acquisition_main_effect=((c-a)+(d-b))/2,
                         interaction=d-c-b+a))
    return rows


def summarize_curves(rows, methods, budgets):
    result = []
    for method in methods:
        for interval in ((5,10), (5,40)):
            bs = [b for b in budgets if interval[0] <= b <= interval[1]]
            if not bs or bs[0] != interval[0] or bs[-1] != interval[1]:
                continue
            for metric in METRICS:
                cells = {}
                for cell in ('F00','F01','F10','F11'):
                    series = {r['label_pct']:r[metric] for r in rows if r['method']==method and r['cell']==cell}
                    if not all(b in series for b in bs): break
                    cells[cell] = sum((y-x)*(series[x]+series[y])/2 for x,y in zip(bs,bs[1:]))/(bs[-1]-bs[0])
                if len(cells)!=4: continue
                a,b,c,d=(cells[k] for k in ('F00','F01','F10','F11'))
                result.append(dict(method=method,interval=f'{bs[0]}-{bs[-1]}',metric=metric,**cells,
                                   representation_main_effect=((b-a)+(d-c))/2,
                                   acquisition_main_effect=((c-a)+(d-b))/2,interaction=d-c-b+a))
    return result


def build_plans(sources, methods, budgets, code, out=OUT):
    plans = []
    for b in budgets:
        for method in methods:
            for i in range(2):
                j=1-i; s=sources[i,method,b]; target=sources[j,method,b]
                path=out/method/f'F{i}{j}'/f'single_{b}pct'/f'seed_{SEED}'
                # Preserve target classifier settings, but record the actual acquisition source.
                config=dict(target['config'], pal46_mode='revised_fixed_replay',
                            source_code_sha256=code, replay_source={k:s[k] for k in
                            ('source','source_selection_sha256','source_result_sha256','source_prediction_sha256')},
                            target_native_selection_sha256=target['source_selection_sha256'],
                            acquisition_architecture=ARCHS[i], training_architecture=ARCHS[j])
                if j: config['morphology']=dict(config['morphology'],selection_protocol='fixed_replay')
                # OO4AL is the source selection method, not an acquisition executed in replay.
                selection=dict(config=config, method=method, seed=SEED, labeled_indices=s['ids'],
                               initial_indices=s['initial'], queried_indices=s['query'],
                               previous_labeled_count=len(s['ids'])-len(s['query']),
                               continued_from_pct=config['continue_from_pct'],acquisition_executed=False)
                plans.append((path,i,j,b,method,config,selection))
    return plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-budget', type=int, choices=BUDGETS, default=5)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    methods = list(dict.fromkeys(a.methods)); budgets = [b for b in BUDGETS if b <= a.max_budget]
    require(NATIVE.resolve()!=OUT.resolve() and NATIVE.resolve() not in OUT.resolve().parents
            and OUT.resolve() not in NATIVE.resolve().parents, 'Unsafe output directory')
    cfg = read(base.stage(NATIVE/'rgb', 5, methods[0], SEED)/'result.json')['config']
    protocol = {k: cfg[k] for k in base.KEYS}
    require(protocol['epochs']==50 and protocol['patience']==10 and protocol['single_initial_pct']==2
            and not protocol['single_eval_test'], 'Unexpected target training protocol')
    sys.path.insert(0, str(ROOT/'src'))
    import train_al as al
    from morphology.cache import attach, digest
    data_root = Path(cfg['data_root']).resolve()
    manifests = {s:al.read_manifest(str(data_root), s) for s in ('train','val','test')}
    require([len(manifests[s]) for s in ('train','val','test')]==[24767,3095,3100], 'Dataset sizes differ')
    al.verify_manifests(*manifests.values(), check_files=not a.dry_run)
    # Include prior replay outputs in the audit so subset reruns never discard summaries.
    existing_methods = [m for m in METHODS if (OUT/m).is_dir()]
    existing_budgets = [b for b in BUDGETS if any((OUT/m/c/f'single_{b}pct'/f'seed_{SEED}'/'result.json').exists()
                        for m in existing_methods for c in ('F01','F10'))]
    all_methods = [m for m in METHODS if m in methods or m in existing_methods]
    all_budgets = [b for b in BUDGETS if b <= max(budgets + existing_budgets)]
    warm, sources, pv = audit_sources(NATIVE, manifests['train'], data_root, protocol, all_methods, all_budgets)
    code = verify_code(warm, pv)
    for src in sources.values():
        prediction_metrics(Path(src['source'])/'val_predictions.npz', manifests['val'])
    cache = ROOT/'feature_cache/rice/morphology_v1.npz'
    require(digest(cache)==warm[1]['config']['morphology']['cache_sha256'], 'Morphology cache mismatch')
    morph = attach(data_root, manifests, cache)
    data = {0:manifests, 1:morph}
    plans = build_plans(sources, methods, budgets, code)
    print(f'[PASS] revised WC sources, Fixed-50 warmup, parent hashes, code, manifests, cache: {len(plans)} crossed trainings',flush=True)
    for path,i,j,b,m,c,s in plans:
        print(f'[PLAN] {m} {b}% F{i}{j}: {ARCHS[i]} selection -> {ARCHS[j]} classifier, labels={len(s["labeled_indices"])}',flush=True)
    if a.dry_run: return
    require(al.torch.cuda.is_available(),'CUDA unavailable')
    device=al.torch.device('cuda:0')
    for path,i,j,b,m,c,s in plans:
        print('[TRAIN]',path,flush=True)
        base.train_fixed(path,c,s,data[j]['train'],data[j]['val'],device,al)
    # Summarize all audited cells, including previously completed subset runs.
    # Native selections are immutable and were validated before training.
    all_sources = sources
    all_plans={(p[1],p[4],p[3]):p for p in build_plans(sources,all_methods,all_budgets,code)}
    rows=[]; cs=[]
    for method in all_methods:
        for b in all_budgets:
            cellrows={}
            for i in range(2):
                s=all_sources[i,method,b]; target=all_sources[1-i,method,b]
                row=dict(s['metrics'],cell=f'F{i}{i}',acquisition_architecture=ARCHS[i],training_architecture=ARCHS[i],
                         result_origin='native_fixed50',source_selection_sha256=s['source_selection_sha256'],
                         result_path=s['source'],**prediction_metrics(Path(s['source'])/'val_predictions.npz',manifests['val'])); rows.append(row); cellrows[row['cell']]=row
                j=1-i; path=OUT/method/f'F{i}{j}'/f'single_{b}pct'/f'seed_{SEED}'
                if not (path/'result.json').exists(): continue
                sel=read(path/'selection.json'); res=read(path/'result.json'); conf=res['config']
                _,_,_,_,_,expected_cfg,expected_sel = all_plans[i,method,b]
                require(sel==expected_sel and conf==expected_cfg,
                        f'{path}: replay provenance mismatch')
                require(res['metrics']['method']==method and res['metrics']['seed']==SEED
                        and res['metrics']['label_pct']==b and res['metrics']['labeled_count']==len(s['ids']),
                        f'{path}: replay result metadata mismatch')
                for f in FILES: require((path/f).is_file(),f'{path}: missing {f}')
                row=dict(res['metrics'],cell=f'F{i}{j}',acquisition_architecture=ARCHS[i],training_architecture=ARCHS[j],
                         result_origin='fixed_replay',source_selection_sha256=s['source_selection_sha256'],result_path=str(path),**prediction_metrics(path/'val_predictions.npz',manifests['val']))
                rows.append(row);cellrows[row['cell']]=row
            if len(cellrows)==4: cs.extend(contrasts(cellrows,method,b))
    csv_atomic(OUT/'summary.csv',rows)
    csv_atomic(OUT/'factorial_contrasts.csv',cs)
    csv_atomic(OUT/'factorial_nAULC.csv',summarize_curves(rows,all_methods,all_budgets))
    print(f'[COMPLETED] PAL46-CR: {len(plans)} requested crossed runs; {len(cs)//len(METRICS)} complete factorial blocks',flush=True)

if __name__ == '__main__': main()
