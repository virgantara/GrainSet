"""PAL61 on CPU: acquisition rules, TAILOR state across rounds, matched budgets, resume and test lock."""
import json, sys, unittest
from pathlib import Path
from unittest import mock
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")]
import test_pal58_offline as base


class Run61(base.MiniRun):
    test_full_pipeline = None

    def test_rules(self):
        import run_pal61 as m
        p = np.array([[.5, .4, .1], [.9, .05, .05], [.4, .39, .21], [.6, .3, .1]]); ids = np.array([10, 11, 12, 13])
        self.assertEqual(m.margin_select(ids, None, np.log(p), 3, 0)[0].tolist(), [12, 10, 13])
        a = m.random_select(ids, None, None, 3, 5)[0]; self.assertEqual(a.tolist(), m.random_select(ids, None, None, 3, 5)[0].tolist()); self.assertEqual(len(set(a)), 3)

    def test_runs(self):
        import run_pal61 as m, report_pal61 as rep
        T = ("PAL61-TAILOR-FIXED-K3", "PAL61-TAILOR-K1"); name = lambda x: ("--seeds", "50", "--run-name", x, "--max-budget", "10", "--prune-internal")
        select, methods, version, fit = m.r.badge.select, dict(m.r.s.METHODS), m.r.s.VERSION, m.r.fit
        with mock.patch.object(rep.f, "ROOT", self.tmp):
            self.go(*name("pal61_a"), "--dry-run", module=m); self.assertFalse((self.tmp / "runs/pal61_a").exists())
            self.go(*name("pal61_a"), module=m); root = self.tmp / "runs/pal61_a/seed_50"
            read = lambda f: json.loads(f.read_text()); last = {}
            for k, (schedule, size) in m.METHODS.items():
                rounds = sorted((root / k).glob("round_*")); self.assertEqual(len(rounds), 6 if schedule == "fixed" else 2)
                last[k] = read(rounds[-1] / "acquisition.json")["labeled_indices"]; self.assertEqual(len(last[k]), 40)
                self.assertEqual(len(list(rounds[-1].glob("member_*"))), size); self.assertEqual(read(rounds[-1] / "member_0/result.json")["config"]["patience"], 2)
            states = [read(x / "acquisition.json")["diagnostics"]["tailor"] for x in sorted((root / T[0]).glob("round_*"))]
            for a, b in zip(states, states[1:]): self.assertEqual(a["stats_after"], b["stats_before"])
            self.go(*name("pal61_a"), module=m); self.assertEqual(self.trained, [])                                      # resume
            with self.assertRaises(base.Stop): self.go(*name("pal61_b"), "--methods", *T, module=m, stop_after=9)
            self.go(*name("pal61_b"), "--methods", *T, module=m)
            for k in T:
                f = sorted((self.tmp / "runs/pal61_b/seed_50" / k).glob("round_*"))[-1]; self.assertEqual(read(f / "acquisition.json")["labeled_indices"], last[k])
            self.assertIn("TAILOR-FIXED-K3", self.go(module=rep))
            self.go(*name("pal61_a"), "--test-only", module=m); self.assertIn("MARGIN-K1", self.go("--split", "test", module=rep))
            with self.assertRaises(Exception): self.go(*name("pal61_a"), module=m)                                       # locked after test
        self.assertIs(m.r.badge.select, select); self.assertEqual((m.r.s.METHODS, m.r.s.VERSION), (methods, version)); self.assertIs(m.r.fit, fit)


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromNames(["Run61.test_rules", "Run61.test_runs"], sys.modules[__name__])


if __name__ == "__main__":
    unittest.main()
