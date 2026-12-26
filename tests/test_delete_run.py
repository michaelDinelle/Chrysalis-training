"""Isolated rental-only fixtures. No real trials, GPUs or live dashboard writes."""
import fcntl
import json
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from delete_run import delete_run, identity
from progress import render
from run import child
from series import append, champion, checkpoints, history, write_rows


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
        write_rows(self.root, rows)
        render(self.root)

    def make(self, name):
        out = self.root / "runs" / name
        (out / "chrysalis").mkdir(parents=True)
        for f in ("chrysalis/model.py", "chrysalis/optim.py", "settings.json", "train.py", "budget.py", "log.jsonl"):
            (out / f).write_bytes(b"fixture")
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
        self.assertEqual(list(checkpoints(self.root)), [a + "/final"])
        self.remove(a)
        self.assertEqual(checkpoints(self.root), {})
        rejected, = history(self.root)
        self.assertEqual((rejected["parent"], rejected["status"]), ("","discard"))
        self.assertIn("No champion", (self.root / "progress.svg").read_text())
        self.remove(b)
        self.assertEqual(history(self.root), [])
        self.assertIn("No completed experiments yet", (self.root / "progress.svg").read_text())

    def test_fresh_baseline_with_orphaned_discard(self):
        a, b, c, d, e = self.names
        self.remove(c)
        self.remove(a)
        self.assertIsNone(champion(self.root))
        append(self.root, dict(run=e, status="keep", val_bpb="1.2", diag_state="pending", checkpoint="runs/" + e + "/final"))
        self.assertEqual(champion(self.root)["run"], e)
        self.assertEqual(next(r for r in history(self.root) if r["run"] == b)["status"], "discard")

    def test_ancestor(self):
        a, b, c, d, _ = self.names
        before = history(self.root)
        self.remove(a)
        self.assertEqual(history(self.root), [dict(r, parent="") if r["parent"] == a else r for r in before[1:]])
        self.assertEqual(list(checkpoints(self.root)), [c + "/final"])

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
                child(self.root / "runs" / self.names[0], [sys.executable,"-c","pass"], 2)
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
                    child(out, [sys.executable, "-c", code], 8)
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
