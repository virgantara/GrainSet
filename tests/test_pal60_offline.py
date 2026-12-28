"""PAL60 on CPU: audit starts at 4%, matched labels, resume after an interruption, config drift, test lock."""
import json, sys, unittest
from pathlib import Path
from unittest import mock
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")]
import test_pal58_offline as base
import pal59_pass as c


class Run60(base.MiniRun):
    test_full_pipeline = None

    def test_late_audit(self):
        import run_pal60 as r60, report_pal59 as rep
        F, P = "PAL59-FIXED-K3", "PAL59-PASS-K3"
        name = lambda x: ("--seeds", "60", "--run-name", x, "--kappa", "2", "--grains", "1", "--z", "0", "--max-budget", "10")
        with mock.patch.object(c, "MIN_AUDIT", 2), mock.patch.object(c, "MIN_IM", 0), mock.patch.object(rep, "ROOT", self.tmp):
            self.go(*name("pal60_a"), "--dry-run", module=r60); self.assertFalse((self.tmp / "runs/pal60_a").exists())
            self.go(*name("pal60_a"), module=r60); a = self.tmp / "runs/pal60_a/seed_60"
            self.assertFalse((a / "PAL59-CASC-K3").exists())
            q = [json.loads((a / P / f"round_{i:02d}/acquisition.json").read_text()) for i in range(1, 7)]
            for x in q:
                if x["previous_labeled_count"] < 16: self.assertEqual((x["metadata"]["phase"], x["audit_unique"], x["certificate"]), ("badge", 0, None))
            first = next(x for x in q if x["previous_labeled_count"] >= 16)
            self.assertEqual(first["previous_labeled_count"], 16); self.assertEqual(first["metadata"]["phase"], "audit"); self.assertGreater(first["audit_unique"], 0)
            stop = json.loads((a / P / "stop.json").read_text()); self.assertGreaterEqual(stop["committee_labels"], 16)
            ids = {m: json.loads((a / m / "round_06/acquisition.json").read_text())["labeled_indices"] for m in (F, P)}
            self.assertEqual({len(v) for v in ids.values()}, {40})
            self.go(*name("pal60_a"), module=r60); self.assertEqual(self.trained, [])                                    # resume
            for n in (8, 20):
                with self.assertRaises(base.Stop): self.go(*name("pal60_b"), "--prune-internal", module=r60, stop_after=n)
            self.go(*name("pal60_b"), "--prune-internal", module=r60); b = self.tmp / "runs/pal60_b/seed_60"
            for m, v in ids.items(): self.assertEqual(json.loads((b / m / "round_06/acquisition.json").read_text())["labeled_indices"], v)
            with self.assertRaises(Exception): self.go(*name("pal60_b"), "--audit-from", "3", module=r60)                # config drift
            with self.assertRaises(SystemExit): self.go(*name("pal59_x"), module=r60)                                    # never mixes with PAL59
            self.assertIn("'audit': 50", self.go(*name("pal60_c"), "--audit", "50", "--dry-run", module=r60))                   # --audit is not --audit-from
            self.assertIn("TITIK BERHENTI\x20", self.go("--pattern", "pal60*", module=rep))
            self.go(*name("pal60_b"), "--test-only", module=r60)
            with self.assertRaises(Exception): self.go(*name("pal60_b"), module=r60)                                     # locked after test


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromName("Run60.test_late_audit", sys.modules[__name__])


if __name__ == "__main__":
    unittest.main()
