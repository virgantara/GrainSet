"""PAL58 v2 on CPU: early stopping is off at every stage, for every method; v1 folders are refused."""
import json, sys, unittest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")]
import test_pal58_offline as base


class V2(base.MiniRun):
    test_full_pipeline = None          # covered by test_pal58_offline.py

    def test_patience_and_resume(self):
        import run_pal58 as r, run_pal58v2 as v2
        old_fit, old_version = r.fit, r.s.VERSION
        self.proto.update(epochs=3, patience=1)
        opts = ("--seeds", "50", "--methods", *r.s.PILOT, "--max-budget", "10")
        try:
            self.go(*opts, "--run-name", "v1")
            self.go(*opts, "--prune-internal", module=v2)
            seen = set()
            for f in (self.tmp / "runs/pal58v2").glob("**/selection.json"):
                c = json.loads(f.read_text())["config"]; seen.add((c["single_pct"] == 2, c["patience"]))
            self.assertEqual(seen, {(True, 50), (False, self.proto["epochs"])})      # 50 at 2% is set by the trainer
            self.go(*opts, "--prune-internal", module=v2); self.assertEqual(self.trained, [])
            with self.assertRaises(Exception): self.go(*opts, "--run-name", "v1", module=v2)
        finally:
            r.fit, r.s.VERSION = old_fit, old_version


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromName("V2.test_patience_and_resume", sys.modules[__name__])


if __name__ == "__main__":
    unittest.main()
