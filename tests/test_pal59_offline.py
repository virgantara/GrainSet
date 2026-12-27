"""PAL59 on CPU: audit estimator, stopping rule, cascade view, and a miniature end-to-end run."""
import json, sys, unittest
from pathlib import Path
from unittest import mock
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")]
import test_pal58_offline as base
import pal59_pass as c


class Math(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0); self.y = g.random(20000) < .07
        self.q = 1 / (1 + np.exp(-np.where(self.y, 1, -1) * 6 + g.normal(size=20000) * 2.5)); self.w = c.proposal(self.q, .1); self.limit = c.limit_curve(500, .5)
        self.truth = c.error_curve((1 - self.q[self.y]).mean(), self.q[~self.y].mean())

    def test_estimator_is_centred_and_bound_covers(self):
        g = np.random.default_rng(1); est, cover = [], []
        for _ in range(600):
            d = g.choice(len(self.q), 100, p=self.w); x = c.certificate(self.q, self.w, d, self.y[d], self.limit, 2.33)
            est.append(np.array(x["estimated_error_pp"]) / 100); cover.append((np.abs(self.truth) * 100 <= np.array(x["upper_bound_pp"])).all())
        self.assertLess(np.abs(np.mean(est, 0) - self.truth).max(), .0015); self.assertGreater(np.mean(cover), .85)

    def test_bad_model_and_small_audit_never_stop(self):
        bad = np.full(20000, .07); d = np.random.default_rng(2).choice(20000, 100, p=c.proposal(bad, .1))
        self.assertFalse(c.certificate(bad, c.proposal(bad, .1), d, self.y[d], self.limit, 2.33)["stop"])
        d = np.random.default_rng(3).choice(20000, 20, p=self.w); self.assertFalse(c.certificate(self.q, self.w, d, self.y[d], self.limit * 100, 2.33)["stop"])

    def test_cascade_ignores_normal_and_impurity(self):
        p = np.zeros((4, 8)); p[0, [0, 7]] = .5; p[1, [1, 3]] = .5; p[2, 1] = 1; p[3, 0], p[3, 1], p[3, 3] = .8, .1, .1
        h, z = c.defect_view(np.ones((4, 5)), p); from pal54_joint import residual
        size = (h**2).sum(1) * (residual(z)**2).sum(1); self.assertEqual(int(size.argmax()), 1); self.assertTrue(size[0] < 1e-9 and size[2] < 1e-9 and 0 < size[3] < size[1])


class Run59(base.MiniRun):
    test_full_pipeline = None

    def test_pass_and_cascade(self):
        import run_pal59 as r59, report_pal59 as rep
        name = lambda x: ("--seeds", "55", "--methods", *c.METHODS, "--run-name", x, "--kappa", "2", "--grains", "1", "--z", "0", "--max-budget", "20")
        with mock.patch.object(c, "MIN_AUDIT", 2), mock.patch.object(c, "MIN_IM", 0), mock.patch.object(rep, "ROOT", self.tmp):
            self.go(*name("pal59_a"), "--dry-run", module=r59); self.assertFalse((self.tmp / "runs/pal59_a").exists())
            self.go(*name("pal59_a"), module=r59); a = self.tmp / "runs/pal59_a/seed_55"
            stop = json.loads((a / "PAL59-PASS-K3/stop.json").read_text()); self.assertEqual(stop["round"], json.loads((a / "PAL59-CASC-K3/stop.json").read_text())["round"])
            phases = [json.loads((a / f"PAL59-PASS-K3/round_{i:02d}/acquisition.json").read_text())["metadata"]["phase"] for i in range(1, 9)]
            self.assertEqual(phases, ["audit"] * stop["round"] + ["badge"] * (8 - stop["round"]))
            casc = sorted(x.name for x in (a / "PAL59-CASC-K3").glob("round_*")); self.assertEqual(casc, [f"round_{i:02d}" for i in range(stop["round"] + 1, 9)])
            ids = {m: json.loads((a / m / "round_08/acquisition.json").read_text())["labeled_indices"] for m in ("PAL59-FIXED-K3", "PAL59-PASS-K3", "PAL59-CASC-K3")}
            self.assertEqual({len(v) for v in ids.values()}, {80})
            self.go(*name("pal59_a"), module=r59); self.assertEqual(self.trained, [])                                   # resume
            for n in (12, 25):
                with self.assertRaises(base.Stop): self.go(*name("pal59_b"), "--prune-internal", module=r59, stop_after=n)
            self.go(*name("pal59_b"), "--prune-internal", module=r59); b = self.tmp / "runs/pal59_b/seed_55"
            for m, v in ids.items(): self.assertEqual(json.loads((b / m / "round_08/acquisition.json").read_text())["labeled_indices"], v)
            self.assertLess(len(list(b.glob("**/best.pt"))), len(list(a.glob("**/best.pt"))))
            self.go(*name("pal59_b"), "--prune-internal", module=r59); self.assertEqual(self.trained, [])
            with self.assertRaises(Exception): self.go(*name("pal59_b"), "--audit", "50", module=r59)                    # config drift
            self.assertIn("TITIK BERHENTI", self.go(module=rep))
            self.go(*name("pal59_b"), "--test-only", module=r59); self.assertIn("PASS-K3  vs FIXED-K3", self.go("--split", "test", module=rep))
            with self.assertRaises(Exception): self.go(*name("pal59_b"), module=r59)                                     # locked after test


def load_tests(loader, tests, pattern):
    t = loader.loadTestsFromTestCase(Math); t.addTests(loader.loadTestsFromName("Run59.test_pass_and_cascade", sys.modules[__name__])); return t


if __name__ == "__main__":
    unittest.main()
