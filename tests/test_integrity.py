"""Exercise the real controller with CPU fixtures in a disposable directory."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
import series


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
            records = [dict(event="start", budget_seconds=300, cold_updates=11, flops_per_token=100),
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
             patch.object(run, "settings", return_value={}), patch.object(run, "device", return_value="fixture"), \
             patch.object(run, "process", process), patch.object(run, "child", suite), \
             patch.object(run.time, "monotonic", side_effect=itertools.count(0, 302)):
            root = Path(d)
            for name in ("chrysalis", "data", "kernels", "tokenizer"):
                (root / name).mkdir()
            for name in (*run.FROZEN, "diagnostics.py", "chrysalis/model.py", "chrysalis/optim.py"):
                (root / name).write_text("fixture")
            first = run.trial("baseline", root)
            for change, decision in [("tie", "discard"), ("better", "keep")]:
                run.prepare(root)
                (root / "candidate/model.py").write_text(change)
                row = run.trial(change, root)
                self.assertEqual(row["parent"], first["run"])
                self.assertEqual(row["status"], decision)
                self.assertEqual(row["diag_state"], "complete")
                self.assertEqual((root / "runs" / row["run"] / "final").exists(), decision == "keep")
            self.assertEqual(series.current(root)["steps"], "402")
            (root / row["checkpoint"] / "model.safetensors").unlink()
            self.assertFalse(series.checkpoints(root))
            self.assertEqual(len(series.history(root)), 3)
