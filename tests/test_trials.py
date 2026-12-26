"""Isolated trial lifecycle, champion promotion and confirmed deletion. No GPU work."""
import fcntl
import itertools
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from unittest.mock import patch

import run
import series
from delete_run import delete_run, identity


class Lifecycle(unittest.TestCase):
    def test_trials(self):
        scores = iter([1.0, 1.0, 0.9])
        steps = iter([321, 344, 402])

        def process(out, script, timeout):
            if script == "score":
                meta = json.loads((out / "final/meta.json").read_text())
                (out / "score.log").write_text(json.dumps(dict(step=meta["step"], val_bpb=next(scores))))
                return
            step = next(steps)
            meta = dict(step=step, tokens_seen=(step + 20 * (run.BAG - 1)) * run.BATCH)
            cfg = dict(layers=8, d=256, heads=4, moe_topk=3, moe_experts=128)
            (out / "settings.json").write_text(json.dumps(dict(config=cfg)))
            records = [dict(event="start", budget_seconds=300, cold_updates=11, flops_per_token=100, params=1_111_156_062),
                       dict(step=step-1, skipped=0, loss=2),
                       dict(event="done", bag_updates=20, previous=299.9, elapsed=300.1, **meta)]
            (out / "log.jsonl").write_text("\n".join(map(json.dumps, records)))
            (out / "final").mkdir()
            (out / "final/meta.json").write_text(json.dumps(meta))
            (out / "final/model.safetensors").write_bytes(b"fixture")

        def suite(out, *args, **kwargs):
            meta = json.loads((out / "final/meta.json").read_text())
            json.dump(dict(step=meta["step"], tokens=meta["tokens_seen"],
                           bench={k: 0.5 for k in series.METRICS}), kwargs["stdout"])

        with tempfile.TemporaryDirectory() as d, patch.object(run, "inputs"), \
             patch.object(run, "device", return_value="fixture"), \
             patch.object(run, "process", process), patch.object(run, "child", suite), \
             patch.object(run.time, "monotonic", side_effect=itertools.count(0, 302)):
            root = Path(d)
            for name in ("chrysalis", "data", "chrysalis/kernels", "tokenizer"):
                (root / name).mkdir()
            for name in (*run.FROZEN, "chrysalis/kernels/example.py", "chrysalis/model.py", "chrysalis/optim.py"):
                (root / name).write_text("fixture")
            first = run.trial("baseline", root)
            self.assertEqual(first["geometry"], "8L × 256d · 4H · MoE 3/128 · 1.11B")
            for change, decision in [("tie", "discard"), ("better", "keep")]:
                run.prepare(root)
                self.assertEqual((root / "candidate/model.py").read_text(), "fixture")
                (root / "candidate/model.py").write_text(change)
                (root / "candidate/optim.py").write_text("optimizer-" + change)
                row = run.trial(change, root)
                self.assertEqual(row["parent"], first["run"])
                self.assertEqual(row["status"], decision)
                expected = ("better", "optimizer-better") if decision == "keep" else ("fixture", "fixture")
                self.assertEqual(tuple((root / "chrysalis" / f).read_text() for f in series.SOURCES), expected)
                self.assertEqual(run.verify(root)["run"], row["run"] if decision == "keep" else first["run"])
                self.assertTrue((root / row["source"] / "kernels/example.py").is_file())
                self.assertEqual(row["diag_state"], "complete")
                self.assertEqual((root / "runs" / row["run"] / "final").exists(), decision == "keep")
            self.assertEqual(series.current(root)["steps"], "402")
            run.prepare(root)
            self.assertEqual((root / "candidate/model.py").read_text(), "better")
            (root / row["checkpoint"] / "model.safetensors").unlink()
            self.assertFalse(series.checkpoints(root))
            self.assertEqual(len(series.history(root)), 3)


class DeleteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lock = self.root / "logs/trial.lock"
        self.lock.parent.mkdir()
        self.lock.touch()
        (self.root / "data").mkdir()
        (self.root / "data/input").touch()
        self.names = [f"20000101T000000Z-{i:06d}" for i in range(5)]
        a, b, c, d, e = self.names
        rows = []
        for name, status, value, parent in [(a,"keep","1",""), (b,"discard","1.1",a),
                                             (c,"keep","0.9",a), (d,"failed","",c)]:
            out = self.make(name)
            row = dict(run=name, parent=parent, status=status, val_bpb=value, steps=12, tokens=456,
                       source=f"runs/{name}/chrysalis", diag_state="pending" if value else "")
            if status == "keep":
                (out / "final").mkdir()
                (out / "final/model.safetensors").write_bytes(b"fixture")
                (out / "final/meta.json").write_text(json.dumps(dict(step=12,tokens_seen=456)))
                row["checkpoint"] = f"runs/{name}/final"
            rows.append(row)
        series.write_rows(self.root, rows)
        (self.root / "chrysalis").mkdir()
        for file in series.SOURCES:
            (self.root / "chrysalis" / file).write_text(c)

    def make(self, name):
        out = self.root / "runs" / name
        (out / "chrysalis").mkdir(parents=True)
        for f in ("chrysalis/model.py", "chrysalis/optim.py", "settings.json", "train.py", "chrysalis/recipe.py", "score.py", "log.jsonl"):
            (out / f).write_text(name)
        (out / "data").symlink_to("../../data")
        return out

    def remove(self, name):
        out = self.root / "runs" / name
        delete_run(self.root, name, identity(out))
        self.assertFalse(out.exists())
        self.assertNotIn(name, (self.root / "results.tsv").read_text())
        self.assertTrue((self.root / "data/input").is_file())
        self.assertNotIn(name, (self.root / "progress.svg").read_text())

    def test_fallback_and_empty(self):
        a, b, c, d, _ = self.names
        self.remove(d)
        self.remove(c)
        self.assertEqual(list(series.checkpoints(self.root)), [a + "/final"])
        for file in series.SOURCES:
            self.assertEqual((self.root / "chrysalis" / file).read_text(), a)
        self.remove(a)
        self.assertEqual(series.checkpoints(self.root), {})
        rejected, = series.history(self.root)
        self.assertEqual((rejected["parent"], rejected["status"]), ("","discard"))
        self.assertIn("No champion", (self.root / "progress.svg").read_text())
        self.remove(b)
        self.assertEqual(series.history(self.root), [])
        self.assertIn("No completed experiments yet", (self.root / "progress.svg").read_text())

    def test_fresh_baseline_with_orphaned_discard(self):
        a, b, c, d, e = self.names
        self.remove(c)
        self.remove(a)
        self.assertIsNone(series.champion(self.root))
        series.append(self.root, dict(run=e, status="keep", val_bpb="1.2", diag_state="pending", checkpoint="runs/" + e + "/final"))
        self.assertEqual(series.champion(self.root)["run"], e)
        self.assertEqual(next(r for r in series.history(self.root) if r["run"] == b)["status"], "discard")

    def test_preserve_edits(self):
        local = self.root / "chrysalis/optim.py"
        local.write_text("work in progress")
        original = series.history(self.root)
        with self.assertRaisesRegex(ValueError, "preserve edits"):
            self.remove(self.names[2])
        self.assertEqual(series.history(self.root), original)
        self.assertEqual(local.read_text(), "work in progress")
        self.assertEqual((self.root / "chrysalis/model.py").read_text(), self.names[2])

    def test_ancestor(self):
        a, b, c, d, _ = self.names
        before = series.history(self.root)
        self.remove(a)
        self.assertEqual(series.history(self.root), [dict(r, parent="") if r["parent"] == a else r for r in before[1:]])
        self.assertEqual(list(series.checkpoints(self.root)), [c + "/final"])

    def test_stale_and_paths(self):
        d = self.names[3]
        out = self.root / "runs" / d
        for name in (d, "../data"):
            with self.assertRaises(ValueError):
                delete_run(self.root, name, "invalid")
        (out / "escape").symlink_to("../../data")
        with self.assertRaises(ValueError):
            self.remove(d)
        out.rename(self.root / "saved")
        out.symlink_to("../saved")
        with self.assertRaises(ValueError):
            self.remove(d)
        self.assertTrue((self.root / "saved/train.py").exists())

    def test_unrelated_writer(self):
        with ThreadPoolExecutor() as pool:
            with self.lock.open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                request = pool.submit(self.remove, self.names[3])
                run.child(self.root / "runs" / self.names[0], [sys.executable,"-c","pass"], 2)
                self.assertFalse(request.done())
            request.result(timeout=5)

    def test_cancel_active(self):
        for name in (self.names[4], self.names[2]):
            out = self.make(name) if name == self.names[4] else self.root / "runs" / name
            code = """import time, subprocess, sys, pathlib
subprocess.Popen([sys.executable, '-c', 'import time,pathlib; time.sleep(1); pathlib.Path("../escaped").touch()'])
pathlib.Path('ready').touch()
time.sleep(6)"""
            def run_job():
                with self.lock.open() as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    run.child(out, [sys.executable, "-c", code], 8)
            with ThreadPoolExecutor() as pool:
                task = pool.submit(run_job)
                for _ in range(100):
                    if (out / "ready").exists():
                        break
                    time.sleep(.02)
                self.assertTrue((out / "ready").exists())
                self.remove(name)
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    task.result()
        time.sleep(1)
        self.assertFalse((self.root / "runs/escaped").exists())
