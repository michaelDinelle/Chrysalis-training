"""Read-only live checks plus isolated CPU regression tests. Never starts a trial."""
import contextlib
import io
import json
import xml.etree.ElementTree as ET
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import progress
import run
import series

KEYS = {"CORE", "MMLU bits per byte",
        "GSM8K bits per byte", "MATH bits per byte", "HumanEval bits per byte",
        "Validation bits per byte"}


class Evaluation(unittest.TestCase):
    def test_live(self):
        with urllib.request.urlopen("http://127.0.0.1:8686/api/state", timeout=10) as response:
            state = json.load(response)
        self.assertEqual(Path("progress.svg").read_text(),progress.chart(series.snapshot()))
        panels=ET.parse("progress.svg").findall(".//{*}g[@id]")
        self.assertEqual(len(panels),len(KEYS))
        self.assertEqual({key for key, *_ in progress.PANELS}, KEYS)
        rows = series.history()
        self.assertEqual(state["champion"], (series.champion() or {}).get("run"))
        self.assertEqual(state["history"], [
            dict(experiment=i, bpb=float(r["val_bpb"])) for i,r in enumerate(rows,1) if r["val_bpb"]])
        cards = {r["name"]: r for r in state["runs"]}
        for i,row in enumerate(rows,1):
            if not row["val_bpb"]:
                self.assertFalse(cards.get(row["run"], {}).get("evals"))
                continue
            point, = cards[row["run"]]["evals"]
            self.assertEqual(point["diagnostics"], "complete")
            self.assertEqual(point["step"], int(row["steps"]))
            self.assertEqual(point["tokens"], int(row["tokens"]))
            self.assertEqual(set(point["bench"]), KEYS)
            for panel, (key,*_) in zip(panels,progress.PANELS,strict=True):
                dot, = panel.findall(f'{{*}}circle[@data-experiment="{i}"]')
                self.assertEqual(float(dot.get("data-value")),point["bench"][key])
            self.assertEqual(point["bench"], {**series.diagnostics(row),
                                              "Validation bits per byte": float(row["val_bpb"])})

    def test_core_accuracy(self):
        try:
            import diagnostics as d
        except ModuleNotFoundError as exc:
            self.skipTest(f"Use the rental .venv for the CORE test ({exc})")
        items = [dict(gold=1), dict(gold=0)]
        # A tie goes to the first choice. Language modeling requires an exact match.
        choices = [[(.3, None, 1), (.1, None, 1)], [(.2, None, 1), (.2, None, 1)]]
        completions = [[(.1, False, 2)], [(.5, True, 1)]]
        for kind in ("multiple_choice", "schema", "language_modeling"):
            exact = kind == "language_modeling"
            task = dict(num_fewshot=[0], icl_task_type=kind)
            with self.subTest(kind=kind), patch.object(d, "_score", return_value=completions if exact else choices) as score:
                self.assertEqual(d._core_task(None, None, items, task, 2), .5 if exact else 1.)
                self.assertEqual(score.call_args.kwargs["track_hits"], exact)

    def test_ranking_and_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            winner = dict(status="keep", checkpoint="runs/20260101T000000Z-aaaaaa/final",
                          steps="20", tokens="100", gpu="fixture", diag_state="complete",
                          **{k: 0.5 for k in series.COLUMNS})
            winner.update(run="20260101T000000Z-aaaaaa", parent="", val_bpb="1.0")
            loser = dict(winner, run="20260101T000001Z-bbbbbb", parent=winner["run"],
                         status="discard", val_bpb="1.1", checkpoint="", diag_state="pending",
                         diag_s="", diag_cad="", **{k:"" for k in series.COLUMNS})
            out = root / "runs" / loser["run"]
            (out / "final").mkdir(parents=True)
            series.write_rows(root,[winner,loser])
            progress.render(root)
            def primary():
                return ET.tostring(ET.parse(root / "progress.svg").find(".//{*}g[@id='metric-0']"))
            graph = primary()
            with self.assertRaisesRegex(RuntimeError,"Finish evaluation"):
                run.trial("blocked pending evaluation", root)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), patch.object(run,"check_snapshot",return_value=out), \
                 patch.object(run,"device",return_value=winner["gpu"]), \
                 patch.object(run,"child") as invoke:
                (root / "diagnostics.py").write_text("# isolated")
                scored = dict(step=int(loser["steps"]), tokens=int(loser["tokens"]),
                              bench={k: 0.1 for k in series.METRICS})
                for bad in [dict(scored, bench={"CORE":1}), dict(scored,step=0),
                            dict(scored,bench={**scored["bench"],"CORE":float("nan")})]:
                    invoke.side_effect = lambda *a, **kw: kw["stdout"].write(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        run.diagnose(loser["run"],root)
                    self.assertTrue((out / "final").is_dir())
                    self.assertEqual(series.history(root)[-1]["diag_state"],"incomplete")
                invoke.side_effect = lambda *a, **kw: kw["stdout"].write(json.dumps(scored))
                run.diagnose(loser["run"],root)
                self.assertFalse((out / "final").exists())
                with self.assertRaises(ValueError):
                    run.diagnose(loser["run"],root)
            self.assertEqual(run.pending(root),[])
            self.assertEqual(len(series.history(root)),2)
            self.assertEqual(series.champion(root)["run"],winner["run"])
            progress.render(root)
            self.assertEqual(primary(),graph)
            rows = series.history(root)
            rows[0].update({k:0.9 for k in series.COLUMNS})
            series.write_rows(root,rows)
            progress.render(root)
            self.assertEqual(series.champion(root)["run"],winner["run"])
            self.assertEqual(primary(),graph)


if __name__ == "__main__":
    unittest.main()
