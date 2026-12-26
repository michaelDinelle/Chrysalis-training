"""Check the real tokenizer and ordered gold spans with a CPU stand-in for CUDA."""
import json
import math
import random
import unittest
from pathlib import Path
from unittest.mock import patch


class MMLU(unittest.TestCase):
    def test_gold_only(self):
        try:
            import diagnostics as d
        except ModuleNotFoundError as exc:
            self.skipTest(f"Use the rental .venv for the tokenizer test ({exc})")
        path = Path(d.BUNDLE) / "eval_data/world_knowledge/mmlu.jsonl"
        if not path.exists():
            self.skipTest("Requires the prepared rental questions")
        tok = d.load_tokenizer(d.TOKENIZER)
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
            toks, spans = d.build(item, "multiple_choice", " ", [], tok)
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

        with patch.object(d, "forward_packed", forward):
            actual = d._mmlu_bpb(None, tok, data)
        self.assertEqual((options, len(seen)), (4000, 1000))
        self.assertEqual(seen, expected)
        self.assertEqual(actual, nats / math.log(2) / nbytes)
