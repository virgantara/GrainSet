#!/usr/bin/env python3
"""PAL59: PASS-AL (audit labels + purity-aware stopping) and its cascade, against PAL58 FIXED-K3.

All methods: same 2% start, trainer, full 50 epochs (no early stopping) and same label counts.
  PAL59-FIXED-K3  BADGE only, fixed fine schedule (the PAL58 v2 winner)
  PAL59-PASS-K3   up to --audit labels per round are audit draws until the purity rule is met, then BADGE only
  PAL59-CASC-K3   identical to PASS until the rule is met, then BADGE on the damage type only
  PAL59-BADGE-K1  one model, 5/10/20/30/40%
The run continues after the stop so that Macro-F1 can be compared at 5 and 10%. The stop is recorded in stop.json.
"""
from __future__ import annotations
import argparse, csv, fcntl, json, shutil, time
from pathlib import Path
import numpy as np
import run_pal58 as r
import pal59_pass as c

s, a, p = r.s, r.a, r.p
require, read, sha = r.require, r.read, r.sha
PASS, CASC = "PAL59-PASS-K3", "PAL59-CASC-K3"
CODE = ("run_pal59.py", "pal59_pass.py", "run_pal58.py", "pal58_str.py", "pal54_joint.py", "run_pal54.py")
s.METHODS.update(c.METHODS)


def draw_audit(p32, seed, count, limit, cfg):
    """Pool positions of the audit draws (with repeats) and their probabilities. Label-free."""
    q = np.clip(p32[:, c.IM].astype(np.float64), 0, 1); w = c.proposal(q, cfg["eps"])
    return q, w, np.random.default_rng(seed + 20011 * count).choice(len(q), min(cfg["audit"], limit // 2), p=w / w.sum())


def acquire(path, parent, previous, seed, phase, proto, ctx, data, device, cfg):
    """phase: audit (stage 1), badge (PASS after the stop) or cascade (CASC after the stop)."""
    size = 3; manifest = data["rgb"][0]; n = len(manifest); pool = a.al.complement(n, previous); limit = s.limit_for("fixed", len(previous), n)
    meta = dict(seed=seed, phase=phase, limit=limit, context=ctx, protocol=proto, parent=[r.binding_of(parent / f"member_{k}") for k in range(size)])
    f, art = path / "acquisition.json", path / "pool_state.npz"; bound = c.limit_curve(cfg["grains"], cfg["kappa"])

    def audit(p32):
        q, w, draws = draw_audit(p32, seed, len(previous), limit, cfg)
        return list(dict.fromkeys(pool[draws].tolist())), c.certificate(q, w, draws, manifest.labels[pool[draws]] == c.IM, bound, cfg["z"])

    if not f.exists():
        require(not any(path.glob("member_*")), f"{path}: training without acquisition; move this round aside")
        require(read(parent / "member_0/selection.json")["labeled_indices"] == previous, "parent labels differ")
        path.mkdir(parents=True, exist_ok=True); a.reset_peak(device); t = time.perf_counter()
        h, q = r.committee_infer(parent, size, manifest, pool, proto, device); infer_s = time.perf_counter() - t
        p32 = q.astype(np.float32); ids, cert = audit(p32) if phase == "audit" else ([], None)
        left = ~np.isin(pool, ids); hh, zz = c.defect_view(h, q) if phase == "cascade" else (h, s.consensus_logits(q))
        order, diag = r.badge.select(pool[left], hh[left], zz[left], limit - len(ids), seed + 10007 * len(previous), device=device)
        got = ids + [int(i) for i in order]; alloc, reserved = a.peak(device)
        a.save_npz(art, pool_indices=pool, probabilities=p32, prediction=q.argmax(1), audit_ids=np.asarray(ids, np.int64))
        diag.update(inference_seconds=infer_s, total_acquisition_seconds=time.perf_counter() - t, peak_allocated_bytes=alloc, peak_reserved_bytes=reserved)
        a.al.atomic_json(dict(metadata=meta, previous_labeled_count=len(previous), queried_indices=got, labeled_indices=previous + got,
                              audit_unique=len(ids), certificate=cert, diagnostics=diag, artifact_sha256=sha(art)), f)
        a.al.atomic_json(dict(sha256=sha(f)), path / "acquisition_digest.json")
    q = read(f); got = q["queried_indices"]
    require((path / "acquisition_digest.json").exists() and read(path / "acquisition_digest.json")["sha256"] == sha(f), f"{path}: acquisition checksum")
    require(q["metadata"] == meta, f"{path}: acquisition parent/config changed"); a.cr.verify_hash(art, q["artifact_sha256"])
    with np.load(art, allow_pickle=False) as z:
        require(np.array_equal(z["pool_indices"], pool), "pool drift")
        if phase == "audit":
            ids, cert = audit(z["probabilities"])
            require(ids == got[:q["audit_unique"]] and cert["stop"] == q["certificate"]["stop"], f"{path}: audit replay differs")
    require(q["labeled_indices"] == previous + got and len(got) == len(set(got)) == limit and set(got) <= set(pool.tolist()), "invalid selection")
    return q


def val_ratio(stage, val, cfg):
    probs = []
    for k in range(3):
        with np.load(stage / f"member_{k}/val_predictions.npz", allow_pickle=False) as z:
            probs.append(z["probabilities"][:, c.IM].astype(float))
    return c.true_ratio(np.mean(probs, 0), np.asarray(val.labels) == c.IM, c.limit_curve(cfg["grains"], cfg["kappa"]))


def trajectory(out, seed, method, proto, ctx, data, device, cfg, max_budget, do_prune):
    train, val = data["rgb"]; n = len(train); reported = {round(n * b / 100): b for b in s.REPORTED}; root = out / f"seed_{seed}"
    previous = [int(i) for i in a.base.initial_ids(n, seed)]; parent = root / "shared/warmup_2pct"
    warm = r.fit(parent, previous, seed, 3, 2, proto, dict(ctx, role="warmup"), {"kind": "shared_random_initial"}, data, device)
    own = root / method; own.mkdir(parents=True, exist_ok=True); stop, rows, rounds, done, keep = None, [], [], 0, set()
    cost = dict(training_seconds=sum(x["metrics"]["training_seconds"] for x in warm), total_acquisition_seconds=0.)
    while len(previous) < round(n * max_budget / 100):
        done += 1; phase = "audit" if stop is None else "badge" if method == PASS else "cascade"
        case = PASS if phase != "cascade" else CASC      # CASC reuses the PASS rounds up to and including the stop
        path = root / case / f"round_{done:02d}"; cc = dict(ctx, case=case)
        q = acquire(path, parent, previous, seed, phase, proto, cc, data, device, cfg); cert = q["certificate"] or {}
        ids = q["labeled_indices"]
        if cert.get("stop"):
            keep |= {parent, path}      # certified committee (for the test split) and the branching point of PASS/CASC
            stop = dict(seed=seed, method=method, round=done, certified_stage=str(parent.relative_to(r.ROOT)), committee_labels=len(previous),
                        committee_label_pct=100 * len(previous) / n, labels_spent=len(previous) + q["audit_unique"],
                        labels_spent_pct=100 * (len(previous) + q["audit_unique"]) / n, certificate=cert, val_true_ratio=val_ratio(parent, val, cfg))
            m, _ = r.committee_metrics(parent, 3, val, proto); stop.update(val_macro_f1=m["macro_f1"], val_impurity_mae_pp_soft=m["impurity_mae_pp_soft"])
            a.al.atomic_json(stop, own / "stop.json")
            print(f"[PAL59 STOP] seed={seed} {method} committee at {stop['committee_label_pct']:.2f}% passes; labels spent {stop['labels_spent_pct']:.2f}%", flush=True)
        if do_prune and parent not in keep and parent.parent != root / "shared" and len(previous) not in reported:
            r.prune(parent, 3)
        budget = reported.get(len(ids), round(100 * len(ids) / n, 4))
        rr = r.fit(path, ids, seed, 3, budget, proto, cc, {"acquisition_sha256": sha(path / "acquisition.json")}, data, device)
        cost["training_seconds"] += sum(x["metrics"]["training_seconds"] for x in rr); cost["total_acquisition_seconds"] += q["diagnostics"]["total_acquisition_seconds"]
        full, single = r.committee_metrics(path, 3, val, proto)
        rounds.append(dict(seed=seed, method=method, round=done, phase=phase, labeled_count=len(ids), label_pct=100 * len(ids) / n, query_count=len(q["queried_indices"]),
                           audit_unique=q["audit_unique"], parent_ratio_upper_bound=cert.get("worst_ratio"), stop=bool(cert.get("stop")),
                           val_macro_f1=full["macro_f1"], val_impurity_mae_pp_soft=full["impurity_mae_pp_soft"], val_true_ratio=val_ratio(path, val, cfg)))
        a.cr.csv_atomic(own / "rounds.csv", rounds); x = rounds[-1]
        print(f"[PAL59] seed={seed} {method} round={done} {phase} labels={len(ids)} ({x['label_pct']:.2f}%) audit={x['audit_unique']} F1={x['val_macro_f1']:.3f} "
              f"impurity_soft={x['val_impurity_mae_pp_soft']:.4f} ratio={x['val_true_ratio']:.2f}", flush=True)
        if len(ids) in reported:
            rows.append(dict(seed=seed, method=method, label_pct=reported[len(ids)], labeled_count=len(ids), committee_size=3, retrainings=done,
                             **{"val_" + k: v for k, v in full.items()}, **{"single_val_" + k: v for k, v in single.items()}, **cost,
                             timing_partial=any(y["metrics"]["timing_partial"] for y in (*warm, *rr)), result_path=str(path)))
            a.cr.csv_atomic(own / "curve.csv", rows); cost = dict.fromkeys(cost, 0.)
        parent, previous = path, ids


def evaluate_test(out, seeds, methods, max_budget, proto, test, device, digest):
    """Opens the test split once: every reported budget, plus the certified committee of PASS/CASC."""
    plan = []
    for seed in seeds:
        for m in methods:
            own = out / f"seed_{seed}/{m}"; require((own / "curve.csv").exists(), f"missing {own}/curve.csv")
            with (own / "curve.csv").open(newline="") as h:
                found = {int(x["label_pct"]): Path(x["result_path"]) for x in csv.DictReader(h)}
            want = [b for b in s.REPORTED if b <= max_budget]; require(all(b in found for b in want), f"incomplete: seed {seed} {m}")
            stages = [(str(b), found[b]) for b in want]
            if (own / "stop.json").exists():
                stages.append(("stop", r.ROOT / read(own / "stop.json")["certified_stage"]))
            plan += [(seed, m, tag, path, [r.binding_of(path / f"member_{k}") for k in range(s.METHODS[m][1])]) for tag, path in stages]
    record = dict(provenance=digest, plan=[[x[0], x[1], x[2], x[4]] for x in plan]); lock = out / "test_lock.json"
    require(not lock.exists() or read(lock) == record, "test plan already locked with another plan"); a.al.atomic_json(record, lock); rows = []
    for seed, m, tag, path, _ in plan:
        dest = out / f"test/seed_{seed}/{m}"; dest.mkdir(parents=True, exist_ok=True)
        _, prob = r.committee_infer(path, s.METHODS[m][1], test, np.arange(len(test)), proto, device)
        a.save_npz(dest / f"predictions_{tag}.npz", y_true=test.labels, probabilities=prob)
        rows.append(dict(seed=seed, method=m, label_pct=tag, **{"test_" + k: v for k, v in r.score(test.labels, prob, proto).items()}))
        a.cr.csv_atomic(out / "test/test_combined.csv", rows); print("[TEST]", seed, m, tag, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[55, 56, 57, 58, 59]); ap.add_argument("--methods", nargs="+", choices=list(c.METHODS), default=list(c.PILOT))
    ap.add_argument("--max-budget", type=int, choices=s.REPORTED, default=10); ap.add_argument("--run-name", default="pal59")
    ap.add_argument("--audit", type=int, default=100, help="audit draws per round (at most half of the batch)")
    ap.add_argument("--grains", type=int, default=500, help="grains inspected per purity test"); ap.add_argument("--kappa", type=float, default=.5)
    ap.add_argument("--z", type=float, default=2.33); ap.add_argument("--eps", type=float, default=.1)
    ap.add_argument("--prune-internal", action="store_true", help="delete best.pt of rounds that are no longer needed")
    mode = ap.add_mutually_exclusive_group(); mode.add_argument("--dry-run", action="store_true"); mode.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods) or max(args.seeds) - min(args.seeds) >= r.MEMBER_SEED_STEP - 60:
        ap.error("bad seeds or methods")
    if args.audit < 1 or args.grains < 1 or not 0 < args.kappa <= 2 or args.z < 0 or not 0 < args.eps <= 1 or Path(args.run_name).name != args.run_name:
        ap.error("invalid PASS parameters or run name")
    proto, base, data, test, device = p.setup(args.dry_run); proto = dict(proto, patience=proto["epochs"])      # no early stopping, as in PAL58 v2
    cfg = dict(audit=args.audit, grains=args.grains, kappa=args.kappa, z=args.z, eps=args.eps, alpha=.1, min_batch=.005)
    ctx = json.loads(json.dumps(dict(base, version=c.VERSION, pal59_config=cfg, member_seed_step=r.MEMBER_SEED_STEP, fixed_schedule=list(s.FIXED), reported=list(s.REPORTED),
                                     pal59_code={f: sha(Path(__file__).with_name(f)) for f in CODE}, evaluation="validation also selects checkpoints; test separate")))
    out = r.ROOT / "runs" / args.run_name; f = out / "provenance.json"
    if f.exists():
        require(read(f) == ctx, "PAL59 code/config changed; use another --run-name")
    print("[PLAN]", out, "seeds", args.seeds, "methods", args.methods, "max", args.max_budget, "train pool", len(data["rgb"][0]), cfg, flush=True)
    print("[DISK GiB FREE]", round(shutil.disk_usage(r.ROOT).free / 2**30, 1), flush=True)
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
                (trajectory if m in (PASS, CASC) else r.trajectory)(out, seed, m, proto, ctx, data, device, cfg, args.max_budget, args.prune_internal)
    print("[DONE] run scripts/report_pal59.py", flush=True)


if __name__ == "__main__":
    main()
