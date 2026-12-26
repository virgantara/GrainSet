"""PAL58 checks on CPU: stopping rule, plus a full miniature run through the real GrainSet trainer.

The miniature run uses 400 generated 16-px images, a tiny CNN and a temporary folder.
It checks plumbing (budgets, lineage, resume, pruning, test lock), not accuracy.
"""
import contextlib, csv, io, shutil, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pal54_joint as badge
import pal58_str as s


class Selector(unittest.TestCase):
    def test_trigger_stops_and_reveals_nothing_more(self):
        seen = []
        got, y, wrong = s.next_batch(range(50), {i: 0 for i in range(50)}, lambda i: (seen.append(i), i % 2)[1], 50, 40, alpha=.1, minimum=2)
        self.assertEqual((got, wrong, y), (list(range(10)), 5, [i % 2 for i in range(10)])); self.assertEqual(seen, got)

    def test_limit_tail_and_minimum(self):
        wrong_all, right = {i: 1 for i in range(50)}, {i: 0 for i in range(50)}; y = lambda i: 0
        self.assertEqual(len(s.next_batch(range(50), right, y, 50, 40)[0]), 40)                                   # never triggered
        self.assertEqual(len(s.next_batch(range(50), wrong_all, y, 10, 40, alpha=.1, minimum=7)[0]), 7)           # minimum batch
        self.assertEqual(len(s.next_batch(range(50), wrong_all, y, 100, 12, alpha=.1, minimum=5)[0]), 12)         # short tail absorbed

    def test_consensus_is_what_badge_sees(self):
        z = np.random.default_rng(0).normal(size=(3, 40, 8)); q = s.consensus([s.softmax(x) for x in z])
        np.testing.assert_allclose(s.softmax(s.consensus_logits(q)), q, atol=1e-12)
        h = np.random.default_rng(1).normal(size=(40, 6)); one = s.consensus([s.softmax(z[0])])
        self.assertEqual(badge.select(np.arange(40), h, z[0], 9, 5)[0].tolist(), badge.select(np.arange(40), h, s.consensus_logits(one), 9, 5)[0].tolist())

    def test_schedules_hit_reported_budgets(self):
        n = 24767
        for schedule in ("coarse", "fixed", "str"):
            have, hit = round(.02 * n), []
            while have < round(.4 * n):
                have += s.limit_for(schedule, have, n); hit.append(have)
            self.assertTrue({round(n * b / 100) for b in s.REPORTED} <= set(hit))


class Stop(Exception):
    pass


class MiniRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from PIL import Image
        import run_pal58, report_pal58
        from al.data import Manifest
        cls.r, cls.report = run_pal58, report_pal58
        cls.tmp = Path(tempfile.mkdtemp(prefix="pal58_")); rng = np.random.default_rng(0); colour = rng.integers(40, 215, (8, 3))
        def split(name, n):
            y = np.concatenate([np.arange(8).repeat(max(4, n // 25)), np.zeros(n, int)])[:n]; y = rng.permutation(y); files = []
            for i, c in enumerate(y):
                f = cls.tmp / f"{name}_{i}.png"; files.append(str(f))
                Image.fromarray(np.clip(colour[c] + rng.normal(0, 45, (16, 16, 3)), 0, 255).astype(np.uint8)).save(f)
            return Manifest(tuple(files), y.astype(np.int64))
        cls.data = dict(rgb=(split("train", 400), split("val", 160))); cls.test = split("test", 160)
        cls.proto = dict(backend="tiny", pretrained=False, epochs=2, patience=2, batch_size=16, pool_batch_size=64, lr=.003, weight_decay=1e-4,
                         image_size=16, candidate_multiplier=3, deterministic=False, bag_repetitions=2, bag_sizes=[20, 40], bag_rates=[.05, .1])

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, 2), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten()); self.fc = torch.nn.Linear(32, 8)
            def forward_features(self, x): return self.net(x)
            def forward_head(self, z, pre_logits=False): return z if pre_logits else self.fc(z)
            def forward(self, x): return self.fc(self.net(x))
        cls.trained = []; real = run_pal58.p.train
        def train(path, *args):
            fresh = not (path / "result.json").exists()
            if fresh and cls.stop_after is not None and len(cls.trained) >= cls.stop_after:
                raise Stop
            out = real(path, *args); cls.trained += [path] * fresh; return out
        cls.stop_after = None
        cls.patches = [mock.patch.object(run_pal58, "ROOT", cls.tmp), mock.patch.object(report_pal58, "ROOT", cls.tmp),
                       mock.patch.object(run_pal58.p, "setup", lambda dry: (cls.proto, dict(version="selftest"), cls.data, cls.test, torch.device("cpu"))),
                       mock.patch.object(run_pal58.p, "train", train), mock.patch.object(run_pal58.a.p47, "make_model", lambda *x: Tiny())]
        for x in cls.patches: x.start()

    @classmethod
    def tearDownClass(cls):
        for x in cls.patches: x.stop()
        shutil.rmtree(cls.tmp)

    def go(self, *args, module=None, stop_after=None):
        type(self).stop_after = stop_after; self.trained.clear(); log = io.StringIO()
        with mock.patch.object(sys, "argv", ["x", *args]), contextlib.redirect_stdout(log):
            (module or self.r).main()
        return log.getvalue()

    def curves(self, name):
        out = {}
        for f in sorted((self.tmp / "runs" / name).glob("seed_*/PAL58-*/curve.csv")):
            with f.open(newline="") as h: out[f.parent.name] = [{k: v for k, v in r.items() if "seconds" not in k and k not in ("result_path", "timing_partial")} for r in csv.DictReader(h)]
        return out

    def test_full_pipeline(self):
        opts = ("--seeds", "45", "--methods", *s.METHODS)
        self.go(*opts, "--dry-run"); self.assertFalse((self.tmp / "runs").exists())
        self.go(*opts, "--run-name", "a", "--max-budget", "10"); self.go(*opts, "--run-name", "a")      # pilot, then extend
        full = self.curves("a"); self.assertEqual(set(full), set(s.METHODS))
        for m, rows in full.items():
            self.assertEqual([(int(r["label_pct"]), int(r["labeled_count"])) for r in rows], [(b, 4 * b) for b in s.REPORTED], m)
            self.assertEqual(int(rows[-1]["committee_size"]), s.METHODS[m][1])
        self.assertEqual(int(full["PAL58-BADGE-K3"][-1]["retrainings"]), 5); self.assertEqual(int(full["PAL58-FIXED-K3"][-1]["retrainings"]), 12)
        self.assertGreater(int(full["PAL58-STR-K3"][-1]["retrainings"]), 5)
        self.go(*opts, "--run-name", "a"); self.assertEqual(self.trained, [])                           # resume trains nothing
        # Interrupted twice, with pruning: identical result to the uninterrupted run.
        for stop in (7, 20):
            with self.assertRaises(Stop): self.go(*opts, "--run-name", "b", "--prune-internal", stop_after=stop)
        self.go(*opts, "--run-name", "b", "--prune-internal"); self.assertEqual(self.curves("b"), full)
        self.go(*opts, "--run-name", "b", "--prune-internal"); self.assertEqual(self.trained, [])
        size = lambda name: len(list((self.tmp / "runs" / name).glob("**/best.pt"))); self.assertLess(size("b"), size("a"))
        with self.assertRaises(Exception): self.go(*opts, "--run-name", "a", "--alpha", "0.2")          # config drift refused
        text = self.go("--run-name", "b", module=self.report); self.assertIn("PAL58-STR-K3 vs PAL58-BADGE-K3", text)
        self.go(*opts, "--run-name", "b", "--test-only"); self.go("--run-name", "b", module=self.report)
        self.assertTrue((self.tmp / "runs/b/test_paired.csv").exists())
        with self.assertRaises(Exception): self.go(*opts, "--run-name", "b")                            # locked after test
        q = next((self.tmp / "runs/a/seed_45/PAL58-STR-K3").glob("round_01")) / "acquisition.json"; q.write_text(q.read_text().replace('"limit"', '"Limit"'))
        with self.assertRaises(Exception): self.go(*opts, "--run-name", "a")                            # tampering refused


if __name__ == "__main__":
    unittest.main()
