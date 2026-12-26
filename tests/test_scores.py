"""Final scoring, missing diagnostics and retry. Real tokenizer, CPU stand-ins for GPU work."""
import contextlib
import io
import json
import xml.etree.ElementTree as ET
import tempfile
import unittest
import math
import random
from pathlib import Path
from unittest.mock import patch

import run
import score as scoring
import series


class Evaluation(unittest.TestCase):
    def test_core_accuracy(self):
        items = [dict(gold=1), dict(gold=0)]
        # A tie goes to the first choice. Language modeling requires an exact match.
        choices = [[(.3, None, 1), (.1, None, 1)], [(.2, None, 1), (.2, None, 1)]]
        completions = [[(.1, False, 2)], [(.5, True, 1)]]
        for kind in ("multiple_choice", "schema", "language_modeling"):
            exact = kind == "language_modeling"
            task = dict(num_fewshot=[0], icl_task_type=kind)
            with self.subTest(kind=kind), patch.object(scoring, "_score", return_value=completions if exact else choices) as score:
                self.assertEqual(scoring._core_task(None, None, items, task, 2), .5 if exact else 1.)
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
            def primary():
                return ET.tostring(ET.parse(root / "progress.svg").find(".//{*}g[@id='metric-0']"))
            graph = primary()
            with self.assertRaisesRegex(RuntimeError,"Finish evaluation"):
                run.trial("blocked pending evaluation", root)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), patch.object(run,"check_snapshot",return_value=out), \
                 patch.object(run,"device",return_value=winner["gpu"]), \
                 patch.object(run,"child") as invoke:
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
            self.assertEqual(primary(),graph)
            rows = series.history(root)
            rows[0].update({k:0.9 for k in series.COLUMNS})
            series.write_rows(root,rows)
            self.assertEqual(series.champion(root)["run"],winner["run"])
            self.assertEqual(primary(),graph)


class MMLU(unittest.TestCase):
    def test_gold_only(self):
        path = Path(scoring.BUNDLE) / "eval_data/world_knowledge/mmlu.jsonl"
        tok = scoring.load_tokenizer(scoring.TOKENIZER)
        with path.open() as f:
            data = [json.loads(line) for line in f]
        ordered = data.copy()
        random.Random(1337).shuffle(ordered)
        expected, nats, nbytes, options = [], 0., 0, 0

        def loss(targets):
            return sum(targets) / max(1, len(targets)) / 10000

        for question in ordered[:1000]:
            query, opts = question["query"].split("\nChoices\n")
            gold = question["gold"]
            item = dict(query=query + "\nAnswer:", choices=[o[3:] for o in opts.split("\n")], gold=gold)
            toks, spans = scoring.build(item, "multiple_choice", " ", [], tok)
            options += len(toks)
            start, end = spans[gold]
            targets = toks[gold][start:end]
            expected.append((toks[gold], list(range(start-1, end-1)), targets))
            nats += loss(targets) * len(targets)
            nbytes += len(tok.decode(targets).encode())

        seen = []

        def forward(model, pack, *, track_hits):
            self.assertFalse(track_hits)
            offset, losses = 0, []
            for a, b, size in zip(pack.cu, pack.cu[1:], pack.sizes):
                targets = pack.targets[offset:offset+size]
                seen.append((pack.tokens[a:b], [r-a for r in pack.rows[offset:offset+size]], targets))
                losses.append(loss(targets))
                offset += size
            return losses, [None] * len(losses)

        with patch.object(scoring, "forward_packed", forward):
            actual = scoring._mmlu_bpb(None, tok, data)
        self.assertEqual((options, len(seen)), (4000, 1000))
        self.assertEqual(seen, expected)
        self.assertEqual(actual, nats / math.log(2) / nbytes)
