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

import torch
import yaml

import compare
import run
import score as scoring
import series


class Evaluation(unittest.TestCase):
    def test_reference_uses_training_pools(self):
        from chrysalis.recipe import MIXES
        with patch("chrysalis.data.Rows") as rows, patch("chrysalis.data.Prefetcher") as prefetch:
            loader = compare.training_batches()
            rows.assert_called_once_with(series.ROOT / "data/train", [(0, p, w) for p, w in MIXES.items()],
                                         2048, 16, seed=0, bag=8)
            prefetch.assert_called_once_with(rows.return_value)
            self.assertEqual(len(set().union(*MIXES.values())), 20)
            for progress, ph in [(0, "bag"), (0.20, "tok"), (0.55, "decay_meta"), (0.85, "decay")]:
                compare.queue_step(loader, 0 if not progress else 100, progress)
                count, phase, mix, window, _ = loader.begin.call_args.args
                self.assertEqual((count, phase, mix), (8, ph, MIXES[ph]))
                if not progress:
                    self.assertEqual(window(0), 8)
                if progress == 0.85:
                    self.assertIsNone(window)

    def test_reference_checkpoint(self):
        data = dict(seed=0, phases=dict(bag=20, tok=30, decay_meta=35, decay=15))
        cfg = dict(n_layer=6, vocab_size=65536, sequence_len=2048)
        meta = dict(dataloader_state_dict=data, model_config=cfg, step=100, total_batch_size=262144,
                    loop_state=dict(total_training_time=300.2))
        self.assertEqual(compare.check_training(meta), (20 * 8 + 80) * 262144)
        for bad in (dict(step=99), dict(loop_state=dict(total_training_time=299.9)),
                    dict(model_config=dict(cfg, vocab_size=32768)), dict(dataloader_state_dict=dict(data, seed=42)),
                    dict(dataloader_state_dict=dict(epoch=1, pq_idx=0, rg_idx=1))):
            with self.assertRaises(ValueError):
                compare.check_training({**meta, **bad})

    def test_core_accuracy(self):
        items = [dict(gold=1), dict(gold=0)]
        # A tie goes to the first choice. Language modeling requires an exact match.
        choices = [[(.3, None, 1), (.1, None, 1)], [(.2, None, 1), (.2, None, 1)]]
        completions = [[(.1, False, 2)], [(.5, True, 1)]]
        for kind in ("multiple_choice", "schema", "language_modeling"):
            exact = kind == "language_modeling"
            task = dict(num_fewshot=[0], icl_task_type=kind)
            with self.subTest(kind=kind), patch.object(scoring, "_score", return_value=completions if exact else choices) as score:
                self.assertEqual(scoring._core_hits(None, items, task, []), [not exact, True])
                self.assertEqual(score.call_args.kwargs["track_hits"], exact)

    def test_full_core_bundle(self):
        root = Path(scoring.BUNDLE)
        tasks = yaml.safe_load((root / "core.yaml").read_text())["icl_tasks"]
        self.assertEqual(len({t["label"] for t in tasks}), 22)
        sizes = [(root / "eval_data" / t["dataset_uri"]).read_bytes().count(b"\n") for t in tasks]
        self.assertEqual(sum(sizes), 91037)

    def test_core_prompts(self):
        tok = scoring.load_tokenizer(scoring.TOKENIZER)
        rng = random.Random(1337)
        items = [dict(query=f"Question {i}?", choices=["Answer 1", "Answer 2"], gold=i % 2) for i in range(17)]
        rng.shuffle(items)
        task = dict(icl_task_type="multiple_choice", num_fewshot=[4], continuation_delimiter="\nAnswer: ")
        units = list(scoring._core_units(tok, items, task))
        self.assertEqual(len(units), len(items))
        for i, (seqs, spans) in enumerate(units):
            # Independent full-string rendering, sampling without the query in the population.
            pop = [x for j, x in enumerate(items) if j != i]
            shots = random.Random(1234 + i).sample(pop, 4)
            prefix = "".join(x["query"] + "\nAnswer: " + x["choices"][x["gold"]] + "\n\n" for x in shots)
            expected = [tok.encode(prefix + items[i]["query"] + "\nAnswer: " + c).ids for c in items[i]["choices"]]
            self.assertEqual([x.tolist() for x in seqs], expected)
            start = next(j for j, pair in enumerate(zip(*expected)) if pair[0] != pair[1])
            self.assertEqual(spans, [(start, len(s)) for s in expected])
        # Schema scores the common suffix. LM scores every continuation token, with no 4096-token crop.
        task = dict(icl_task_type="schema", num_fewshot=[0])
        data = [dict(context_options=["The man", "A woman"], continuation="was here")]
        seqs, spans = next(scoring._core_units(tok, data, task))
        for seq, (a, b) in zip(seqs, spans):
            self.assertEqual(tok.decode(seq[a:b]), " was here")
        task = dict(icl_task_type="language_modeling", num_fewshot=[0])
        data = [dict(context=" world" * 5200 + " ", continuation="the end")]
        (seq,), ((a, b),) = next(scoring._core_units(tok, data, task))
        self.assertGreater(a, 4096)
        self.assertEqual(tok.decode(seq[a:b]), " the end")

    def test_single_token_options(self):
        def forward(model, pack, *, track_hits):
            self.assertEqual(pack.cu, [0, 3, 6, 10])
            self.assertEqual(pack.rows, [1, 1, 4, 7, 8])
            self.assertEqual(pack.targets, [4, 5, 6, 7, 8])
            return torch.tensor([2., 1., 3., 2., 6.])

        units = [([[0, 9, 4], [0, 9, 5]], [(2, 3), (2, 3)]),
                 ([[0, 9, 6], [0, 9, 7, 8]], [(2, 3), (2, 4)])]
        with patch.object(scoring, "forward_packed", forward):
            scores = scoring._score(None, units, multiple_choice=True)
        self.assertEqual([[s[0] for s in group] for group in scores], [[2., 1.], [3., 4.]])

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
            toks = [tok.encode(item["query"] + " " + c).ids for c in item["choices"]]
            begin = next((j for j, col in enumerate(zip(*toks)) if len(set(col)) > 1), min(map(len, toks)))
            spans = [(begin, len(t)) for t in toks]
            options += len(toks)
            start, end = spans[gold]
            targets = toks[gold][start:end]
            expected.append((toks[gold], list(range(start-1, end-1)), targets))
            nats += loss(targets) * len(targets)
            nbytes += len(tok.decode(targets).encode())

        seen = []

        def forward(model, pack, *, track_hits):
            self.assertFalse(track_hits)
            losses = []
            for t, a, b in zip(pack.tokens, pack.cu, pack.cu[1:]):
                pos = [i for i, r in enumerate(pack.rows) if a <= r < b]
                targets = [pack.targets[i] for i in pos]
                seen.append((t, [pack.rows[i]-a for i in pos], targets))
                losses.extend([loss(targets)] * len(targets))
            return torch.tensor(losses, dtype=torch.float64)

        with patch.object(scoring, "forward_packed", forward):
            actual = scoring._mmlu_bpb(None, tok, data)
        self.assertEqual((options, len(seen)), (4000, 1000))
        self.assertEqual(seen, expected)
        self.assertAlmostEqual(actual, nats / math.log(2) / nbytes, places=12)
