#!/usr/bin/env python3
"""PAL60: PASS-AL whose audit starts at 4% labels, against FIXED-K3 on new seeds.

Same code, trainer, schedule and stopping rule as PAL59. The only change: committees with fewer than
--audit-from percent labels get a pure BADGE batch, because the rule never stopped at 2-3% in the PAL59
feasibility study. run_pal59.py is reused unchanged, so finished PAL59 folders stay valid.
In rounds.csv these early rounds have audit_unique=0; acquisition.json records phase "badge".

python scripts/run_pal60.py --seeds 60 61 --run-name pal60_a --prune-internal
Other options are those of run_pal59.py. Report: python scripts/report_pal59.py --pattern "pal60*"
"""
import argparse, sys
from pathlib import Path
import run_pal59 as r59

CODE = r59.CODE + ("run_pal60.py",)
_acquire, _code = r59.acquire, r59.CODE


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--audit-from", type=float, default=4.); ap.add_argument("--run-name", default="pal60")
    ap.add_argument("--seeds", nargs="+", default=["60", "61", "62", "63", "64"])
    ap.add_argument("--methods", nargs="+", default=["PAL59-FIXED-K3", r59.PASS])
    own, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__); return
    if not own.run_name.startswith("pal60") or not 2 <= own.audit_from < 10:
        ap.error("--run-name must start with pal60 and --audit-from must be in [2, 10)")
    setup = r59.p.setup

    def acquire(path, parent, previous, seed, phase, proto, ctx, data, device, cfg):
        if phase == "audit" and len(previous) < round(len(data["rgb"][0]) * own.audit_from / 100):
            phase = "badge"
        return _acquire(path, parent, previous, seed, phase, proto, ctx, data, device, cfg)

    def with_start(dry):
        proto, base, *other = setup(dry)
        return proto, dict(base, pal60_audit_from_pct=own.audit_from), *other      # recorded in provenance.json

    argv = sys.argv
    try:
        r59.acquire, r59.CODE, r59.p.setup = acquire, CODE, with_start
        sys.argv = [argv[0], *rest, "--seeds", *own.seeds, "--methods", *own.methods, "--run-name", own.run_name]
        r59.main()
    finally:
        r59.acquire, r59.CODE, r59.p.setup, sys.argv = _acquire, _code, setup, argv


if __name__ == "__main__":
    main()
