#!/usr/bin/env python3
"""PAL58: STR-AL vs committee BADGE vs fixed fine schedule. New files only; PAL46-57 stay untouched.

Every method: same 2% random start (PAL50 initial IDs), same RGB ResNet50 trainer, same BADGE
law (PAL54), same labels at 5/10/20/30/40%. Only committee size and retraining times differ.
"""
from __future__ import annotations
import argparse, csv, fcntl, json, shutil, time
from pathlib import Path
import numpy as np
import run_pal50_final as p
import run_pal54 as old
import pal54_joint as badge
import pal58_str as s

a, ROOT = p.a, p.ROOT
require, read, sha = p.require, p.read, p.sha
MEMBER_SEED_STEP = 1000   # member 0 keeps the seed used by PAL50-57


def member_seed(seed, k):
    return seed + MEMBER_SEED_STEP * k


# ---------------------------------------------------------------- committee training
def binding_of(path):
    """Fingerprint of a finished member. Also valid after its checkpoint was pruned."""
    r = read(path / "result.json")
    for f, h in r["artifact_sha256"].items():
        if f != "best.pt":
            a.cr.verify_hash(path / f, h)
    return dict(path=str(path.relative_to(ROOT)), result_sha256=sha(path / "result.json"),
                checkpoint_sha256=r["artifact_sha256"]["best.pt"])


def fit(stage, ids, seed, size, budget, proto, ctx, bind, data, device):
    out = []
    for k in range(size):
        path = stage / f"member_{k}"
        if (path / "pruned.json").exists():
            r = read(path / "result.json"); c = r["config"]
            require(read(path / "selection.json")["labeled_indices"] == ids and c["context"] == ctx and c["binding"] == bind
                    and all(c[x] == v for x, v in proto.items() if x != "patience"), f"{path}: pruned member lineage changed")
            print("[SKIP TRAIN, PRUNED]", path, flush=True)
        else:
            r = p.train(path, "rgb", ids, member_seed(seed, k), budget, proto, ctx, bind, data, device)
        out.append(r)
    return out


def prune(stage, size):
    for k in range(size):
        path = stage / f"member_{k}"; f = path / "best.pt"
        if f.exists():
            if not (path / "pruned.json").exists():
                a.al.atomic_json(dict(checkpoint_sha256=read(path / "result.json")["artifact_sha256"]["best.pt"]), path / "pruned.json")
            f.unlink()


# ---------------------------------------------------------------- acquisition
def committee_infer(stage, size, manifest, ids, proto, device):
    """Mean posterior of the committee, and member-0 features for the BADGE embedding."""
    probs, features = [], None
    for k in range(size):
        path = stage / f"member_{k}"
        a.cr.verify_hash(path / "best.pt", read(path / "result.json")["artifact_sha256"]["best.pt"])
        model = a.p47.make_model(a.al, "rgb", proto["backend"], False).to(device)
        a.al.load_weights(model, path / "best.pt", device); model.eval()
        h, z = old.infer(path, "rgb", manifest, ids, proto, device, model)
        probs.append(s.softmax(z))
        if k == 0:
            features = h
        del model
        if str(device).startswith("cuda"):
            p.torch.cuda.empty_cache()
    return features, s.consensus(probs)


def choose(order, prediction, labels, previous, limit, schedule, cfg, n):
    """The only place where pool labels are revealed: one by one, in order, until the stop."""
    if schedule != "str":
        got = order[:limit]
        return got, sum(int(labels[i]) != prediction[i] for i in got)
    got, _, wrong = s.next_batch(order, prediction, lambda i: labels[i], len(previous), limit,
                                 alpha=cfg["alpha"], minimum=max(1, round(cfg["min_batch"] * n)))
    return got, wrong


def acquire(path, parent, previous, seed, method, proto, ctx, data, device, cfg):
    schedule, size = s.METHODS[method]
    manifest = data["rgb"][0]; n = len(manifest)
    pool = a.al.complement(n, previous); limit = s.limit_for(schedule, len(previous), n)
    meta = dict(seed=seed, method=method, limit=limit, context=ctx, protocol=proto,
                parent=[binding_of(parent / f"member_{k}") for k in range(size)])
    f, art = path / "acquisition.json", path / "pool_state.npz"
    if not f.exists():
        require(not any(path.glob("member_*")), f"{path}: training without acquisition; move this round aside")
        require(read(parent / "member_0/selection.json")["labeled_indices"] == previous, "parent labels differ")
        path.mkdir(parents=True, exist_ok=True); a.reset_peak(device); t = time.perf_counter()
        h, q = committee_infer(parent, size, manifest, pool, proto, device); infer_s = time.perf_counter() - t
        order, diag = badge.select(pool, h, s.consensus_logits(q), limit, seed + 10007 * len(previous), device=device)
        order = [int(i) for i in order]; pred = dict(zip(pool.tolist(), q.argmax(1).tolist()))
        got, wrong = choose(order, pred, manifest.labels, previous, limit, schedule, cfg, n)
        alloc, reserved = a.peak(device)
        a.save_npz(art, pool_indices=pool, probabilities=q.astype(np.float32), prediction=q.argmax(1), badge_order=np.asarray(order))
        diag.update(inference_seconds=infer_s, total_acquisition_seconds=time.perf_counter() - t, peak_allocated_bytes=alloc,
                    peak_reserved_bytes=reserved, committee_wrong=wrong, trigger_threshold=cfg["alpha"] * len(previous),
                    triggered=bool(schedule == "str" and len(got) < limit))
        a.al.atomic_json(dict(metadata=meta, previous_labeled_count=len(previous), queried_indices=got,
                              labeled_indices=previous + got, diagnostics=diag, artifact_sha256=sha(art)), f)
        a.al.atomic_json(dict(sha256=sha(f)), path / "acquisition_digest.json")
    q = read(f); got = q["queried_indices"]
    require((path / "acquisition_digest.json").exists() and read(path / "acquisition_digest.json")["sha256"] == sha(f), f"{path}: acquisition checksum")
    require(q["metadata"] == meta, f"{path}: acquisition parent/config changed")
    a.cr.verify_hash(art, q["artifact_sha256"])
    with np.load(art, allow_pickle=False) as z:
        require(np.array_equal(z["pool_indices"], pool), "pool drift")
        again, wrong = choose(z["badge_order"].tolist(), dict(zip(pool.tolist(), z["prediction"].tolist())),
                              manifest.labels, previous, limit, schedule, cfg, n)
    require(again == got and wrong == q["diagnostics"]["committee_wrong"], f"{path}: stopping rule replay differs")
    require(q["labeled_indices"] == previous + got and 0 < len(got) == len(set(got)) <= limit and set(got) <= set(pool.tolist()), "invalid selection")
    return q


# ---------------------------------------------------------------- metrics
def score(y, prob, proto):
    m, _ = a.al.classify(y, prob)
    m.update(a.al.bag_metrics(y, prob, bag_sizes=proto["bag_sizes"], rates=proto["bag_rates"],
                              repetitions=proto["bag_repetitions"], seed=2026))
    m.update(a.calibration(np.asarray(y), np.asarray(prob)))
    return m


def committee_metrics(stage, size, val, proto):
    probs = []
    for k in range(size):
        with np.load(stage / f"member_{k}/val_predictions.npz", allow_pickle=False) as z:
            require(np.array_equal(z["y_true"], val.labels), "validation order"); probs.append(z["probabilities"])
    return score(val.labels, s.consensus(probs), proto), score(val.labels, s.consensus(probs[:1]), proto)


# ---------------------------------------------------------------- trajectory
def trajectory(out, seed, method, proto, ctx, data, device, cfg, max_budget, do_prune):
    schedule, size = s.METHODS[method]
    train, val = data["rgb"]; n = len(train); reported = {round(n * b / 100): b for b in s.REPORTED}
    previous = [int(i) for i in a.base.initial_ids(n, seed)]
    parent = out / f"seed_{seed}/shared/warmup_2pct"
    warm = fit(parent, previous, seed, size, 2, proto, dict(ctx, role="warmup"), {"kind": "shared_random_initial"}, data, device)
    branch = out / f"seed_{seed}/{method}"; branch.mkdir(parents=True, exist_ok=True)
    cc = dict(ctx, case=method); rows, rounds = [], []; done = 0
    cost = dict(training_seconds=sum(r["metrics"]["training_seconds"] for r in warm), total_acquisition_seconds=0.)
    while len(previous) < round(n * max_budget / 100):
        done += 1; path = branch / f"round_{done:02d}"
        q = acquire(path, parent, previous, seed, method, proto, cc, data, device, cfg)
        if do_prune and parent.parent == branch and len(previous) not in reported:
            prune(parent, size)
        ids = q["labeled_indices"]; budget = reported.get(len(ids), round(100 * len(ids) / n, 4))
        rr = fit(path, ids, seed, size, budget, proto, cc, {"acquisition_sha256": sha(path / "acquisition.json")}, data, device)
        d = q["diagnostics"]; cost["training_seconds"] += sum(r["metrics"]["training_seconds"] for r in rr)
        cost["total_acquisition_seconds"] += d["total_acquisition_seconds"]
        full, single = committee_metrics(path, size, val, proto)
        rounds.append(dict(seed=seed, method=method, round=done, labeled_count=len(ids), label_pct=100 * len(ids) / n,
                           query_count=len(q["queried_indices"]), committee_wrong=d["committee_wrong"], triggered=d["triggered"],
                           val_macro_f1=full["macro_f1"], val_impurity_mae_pp_soft=full["impurity_mae_pp_soft"]))
        a.cr.csv_atomic(branch / "rounds.csv", rounds)
        print(f"[PAL58] seed={seed} {method} round={done} labels={len(ids)} ({100*len(ids)/n:.2f}%) "
              f"wrong={d['committee_wrong']}/{len(q['queried_indices'])} F1={full['macro_f1']:.3f} "
              f"impurity_soft={full['impurity_mae_pp_soft']:.4f}", flush=True)
        if len(ids) in reported:
            rows.append(dict(seed=seed, method=method, label_pct=reported[len(ids)], labeled_count=len(ids), committee_size=size,
                             retrainings=done, **{"val_" + k: v for k, v in full.items()}, **{"single_val_" + k: v for k, v in single.items()},
                             **cost, timing_partial=any(r["metrics"]["timing_partial"] for r in (*warm, *rr)), result_path=str(path)))
            a.cr.csv_atomic(branch / "curve.csv", rows); cost = dict.fromkeys(cost, 0.)
        parent, previous = path, ids
    return rows


def evaluate_test(out, seeds, methods, max_budget, proto, test, device, digest):
    """Opens the test split once. The plan is locked and training is refused afterwards."""
    plan = []
    for seed in seeds:
        for m in methods:
            f = out / f"seed_{seed}/{m}/curve.csv"; require(f.exists(), f"missing {f}")
            with f.open(newline="") as h:
                rr = {int(r["label_pct"]): r for r in csv.DictReader(h)}
            for b in s.REPORTED:
                if b <= max_budget:
                    require(b in rr, f"incomplete: seed {seed} {m} {b}%"); path = Path(rr[b]["result_path"])
                    plan.append((seed, m, b, path, [binding_of(path / f"member_{k}") for k in range(s.METHODS[m][1])]))
    record = dict(provenance=digest, plan=[[x[0], x[1], x[2], x[4]] for x in plan]); lock = out / "test_lock.json"
    require(not lock.exists() or read(lock) == record, "test plan already locked with another plan")
    a.al.atomic_json(record, lock); rows = []
    for seed, m, b, path, _ in plan:
        dest = out / f"test/seed_{seed}/{m}"; dest.mkdir(parents=True, exist_ok=True)
        _, prob = committee_infer(path, s.METHODS[m][1], test, np.arange(len(test)), proto, device)
        a.save_npz(dest / f"predictions_{b}pct.npz", y_true=test.labels, probabilities=prob)
        rows.append(dict(seed=seed, method=m, label_pct=b, **{"test_" + k: v for k, v in score(test.labels, prob, proto).items()}))
        a.cr.csv_atomic(out / "test/test_combined.csv", rows); print("[TEST]", seed, m, b, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[45, 46, 47, 48, 49])
    ap.add_argument("--methods", nargs="+", choices=list(s.METHODS), default=list(s.PILOT))
    ap.add_argument("--max-budget", type=int, choices=s.REPORTED, default=40)
    ap.add_argument("--alpha", type=float, default=.1, help="retrain after alpha*|L| committee mistakes")
    ap.add_argument("--min-batch", type=float, default=.005, help="smallest STR batch, fraction of the training pool")
    ap.add_argument("--run-name", default="pal58_str", help="output folder in runs/; use a new one for another alpha")
    ap.add_argument("--prune-internal", action="store_true",
                    help="delete best.pt of rounds between reported budgets once the next acquisition is saved")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true"); mode.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        ap.error("duplicate seeds or methods")
    if max(args.seeds) - min(args.seeds) >= MEMBER_SEED_STEP - 60:
        ap.error("seed range would collide with committee member seeds")
    if not 0 < args.alpha <= 1 or not 0 < args.min_batch <= .03 or Path(args.run_name).name != args.run_name:
        ap.error("invalid alpha, min-batch or run name")
    proto, base, data, test, device = p.setup(args.dry_run)
    cfg = dict(alpha=args.alpha, min_batch=args.min_batch)
    ctx = dict(base, version=s.VERSION, pal58_config=cfg, member_seed_step=MEMBER_SEED_STEP, fixed_schedule=list(s.FIXED),
               reported=list(s.REPORTED), pal58_code={f: sha(Path(__file__).with_name(f)) for f in ("run_pal58.py", "pal58_str.py", "pal54_joint.py", "run_pal54.py")},
               evaluation="validation is also used for early stopping; test separate")
    ctx = json.loads(json.dumps(ctx))   # same types as after reading provenance.json
    out = ROOT / "runs" / args.run_name; f = out / "provenance.json"; n = len(data["rgb"][0])
    if f.exists():
        require(read(f) == ctx, "PAL58 code/config changed; use another --run-name")
    print("[PLAN]", out, "seeds", args.seeds, "methods", args.methods, "max", args.max_budget, "train pool", n, cfg, flush=True)
    print("[DISK GiB FREE]", round(shutil.disk_usage(ROOT).free / 2**30, 1), flush=True)
    if args.dry_run:
        print("[PASS] dry run; nothing trained", flush=True); return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not f.exists():
            a.al.atomic_json(ctx, f)
        if args.test_only:
            evaluate_test(out, args.seeds, args.methods, args.max_budget, proto, test, device, sha(f)); return
        require(not (out / "test_lock.json").exists(), "test already opened; training is locked")
        for seed in args.seeds:
            for m in args.methods:
                trajectory(out, seed, m, proto, ctx, data, device, cfg, args.max_budget, args.prune_internal)
    print("[DONE] run scripts/report_pal58.py", flush=True)


if __name__ == "__main__":
    main()
