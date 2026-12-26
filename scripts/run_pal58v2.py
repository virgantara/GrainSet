#!/usr/bin/env python3
"""PAL58 v2: PAL58 without early stopping, for every method and every stage.

PAL47-57 use patience=50 at 2% labels and patience=10 elsewhere. PAL58 also trains between 2% and
5%, where patience=10 can stop a model before it learns (v1: validation Macro-F1 11-20 at 2.5%).
v2 always runs the full 50 epochs and the full cosine schedule. The best validation checkpoint is
still the one that is kept. Trigger, alpha and schedules are unchanged. Use a separate output folder.
"""
import sys
from pathlib import Path
import run_pal58 as r

_fit = r.fit


def fit(stage, ids, seed, size, budget, proto, ctx, bind, data, device):
    # The first epoch always improves on the initial score, so patience == epochs can never trigger.
    return _fit(stage, ids, seed, size, budget, dict(proto, patience=proto["epochs"]), ctx, bind, data, device)


def main():
    if not any(x == "--run-name" or x.startswith("--run-name=") for x in sys.argv[1:]):
        sys.argv += ["--run-name", "pal58v2"]
    r.fit = fit
    r.s.VERSION = "pal58_str_v2_no_early_stopping_" + r.sha(Path(__file__))[:16]   # recorded in provenance.json
    r.main()


if __name__ == "__main__":
    main()
