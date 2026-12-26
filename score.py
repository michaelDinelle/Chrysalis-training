"""Evaluate the same final checkpoint in two stages. Only validation BPB ranks trials."""
import csv
import gc
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from jinja2 import Template

from chrysalis import model as architecture
from chrysalis.model import TOKENIZER, Seq
from chrysalis.tok import load as load_tokenizer

DEVICE = torch.device("cuda")
TRAIN = "data/train"
BUDGET, SEQ = 16384, 2048


class Pack:
    def __init__(self):
        self.tokens, self.cu, self.pos = [], [0], []
        self.size = 0
        self.rows, self.targets, self.sizes = [], [], []

    def doc(self, t):
        self.tokens += t
        self.pos += range(len(t))
        self.cu.append(self.cu[-1] + len(t))
        self.size += -(-len(t) // 64) * 64
        return self.cu[-2]


@torch.no_grad()
def forward_packed(model, pack, chunk=256, *, track_hits=True):
    tokens, rows, targets, cu, pos = (
        pack.tokens,
        pack.rows,
        pack.targets,
        pack.cu,
        pack.pos,
    )
    pad, extra = -len(tokens) % 256, -len(rows) % chunk
    tokens, cu, pos = (
        tokens + [0] * pad,
        cu + [cu[-1] + pad] * bool(pad),
        pos + list(range(pad)),
    )
    rows, targets = rows + [0] * extra, targets + [0] * extra
    idx, cu = torch.tensor(tokens, device=DEVICE), torch.tensor(cu)
    seq = Seq(
        cu.int().to(DEVICE),
        cu.to(DEVICE),
        torch.tensor(pos, device=DEVICE),
        int((cu[1:] - cu[:-1]).max()),
        cu_cpu=cu,
    )
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        h = model.trunk(idx, seq)
    mix = model.mixture(h, idx, seq)
    rows, targets = torch.tensor(rows, device=DEVICE), torch.tensor(targets, device=DEVICE)
    losses, hits = [], []
    for a in range(0, len(rows), chunk):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = model.logits(h[rows[a : a + chunk]])
        logits = mix(logits, rows[a : a + chunk])
        t = targets[a : a + chunk]
        losses.append(F.cross_entropy(logits, t, reduction="none"))
        if track_hits:
            hits.append(logits.argmax(-1) == t)
    n = sum(pack.sizes)
    losses = torch.cat(losses)[:n].cpu().split(pack.sizes)
    hit_flags = [bool(x.all()) for x in torch.cat(hits)[:n].cpu().split(pack.sizes)] if track_hits else [None] * len(losses)
    del h, seq, logits, mix
    return [x.mean().item() for x in losses], hit_flags


def validation(model, tok):
    from chrysalis.data import BOS, META_CLOSE, META_OPEN, PAD

    per_source = []
    for src in sorted(os.listdir(TRAIN)):
        rows = np.fromfile(f"{TRAIN}/{src}/val.bin", np.uint16).reshape(-1, SEQ + 1).astype(np.int64)
        nats, nbytes, pack = 0.0, 0, Pack()
        for k, r in enumerate(rows):
            meta = (np.cumsum(r == META_OPEN) - np.cumsum(r == META_CLOSE) > 0) | (r == META_CLOSE)
            x, y = r[:-1], np.where(meta | (r == PAD), -1, r)[1:]
            starts = np.union1d([0], np.flatnonzero(x == BOS))
            count = 0
            for a, b in zip(starts, np.append(starts[1:], len(x))):
                keep = np.flatnonzero(y[a:b] >= 0)
                at = pack.doc(x[a:b].tolist())
                pack.rows += (at + keep).tolist()
                pack.targets += y[a:b][keep].tolist()
                count += len(keep)
            if count:
                pack.sizes.append(count)
            if pack.size >= BUDGET or k == len(rows) - 1:
                losses, _ = forward_packed(model, pack)
                nats += sum(loss * n for loss, n in zip(losses, pack.sizes))
                nbytes += int(tok.nbytes[pack.targets].sum())
                pack = Pack()
        per_source.append(nats / math.log(2) / nbytes)
    return sum(per_source) / len(per_source)


def load(path, arch=architecture):
    from safetensors.torch import load_file

    meta = json.load(open(os.path.join(path, "meta.json")))
    model = arch.Model(arch.saved_config(meta["config"])).eval()
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()
    for m in model.modules():
        if isinstance(m, arch.MoE):
            m.sync()
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
    model = model.to(DEVICE)
    gc.collect()
    return model, meta


BUNDLE = "data/eval_bundle"
MAX_LEN = 4096
CORE_N = dict(squad=100, coqa=100, arc_easy=150, lambada_openai=150, bigbench_qa_wikidata=150, bigbench_operators=150,
              piqa=250, openbook_qa=300, hellaswag=300, hellaswag_zeroshot=300, boolq=300, commonsense_qa=300,
              bigbench_language_identification=200)
MC = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
SCHEMA = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
LM = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()


def common(seqs, right=False):
    n = min(len(s) for s in seqs)
    for i in range(n):
        j = -1 - i if right else i
        if any(s[j] != seqs[0][j] for s in seqs):
            return i
    return n


def build(item, kind, delim, shots, tok):
    ctx = dict(fewshot_examples=shots, continuation_delimiter=delim, item=item)
    enc = lambda texts: [e.ids for e in tok.encode_batch(texts)]
    if kind == "multiple_choice":
        toks = enc([Template(MC).render(choice=c, **ctx) for c in item["choices"]])
        start = common(toks)
        spans = [(start, len(t)) for t in toks]
    elif kind == "schema":
        toks = enc([Template(SCHEMA).render(context=c, **ctx) for c in item["context_options"]])
        suffix = common(toks, right=True)
        spans = [(len(t) - suffix, len(t)) for t in toks]
    else:
        without = Template(LM).render(include_continuation=False, **ctx).strip()
        with_ = Template(LM).render(include_continuation=True, **ctx)
        a, b = enc([without, with_])
        assert b[: len(a)] == a and len(a) < len(b), "prompt without continuation must be a token prefix"
        toks, spans = [b], [(len(a), len(b))]
    out_t, out_s = [], []
    for t, (s, e) in zip(toks, spans):
        cut = max(0, len(t) - MAX_LEN)
        out_t.append(t[cut:])
        out_s.append((s - cut, e - cut))
    return out_t, out_s



def _score(model, units, *, track_hits=True):
    # CUDA needs the full context for each choice. Preserve the original answer spans.
    pack, pending, out = Pack(), [], []

    def flush():
        loss, hit = forward_packed(model, pack, track_hits=track_hits)
        assert len(loss) == len(hit) == len(pack.sizes) == sum(pending)
        values = iter(zip(loss, hit, pack.sizes))
        out.extend([[next(values) for _ in range(n)] for n in pending])

    for toks, spans in units:
        for t, (s, e) in zip(toks, spans, strict=True):
            assert 1 <= s <= e <= len(t)
            b = pack.doc(t)
            pack.rows += range(b + s - 1, b + e - 1)
            pack.targets += t[s:e]
            pack.sizes.append(e - s)
        pending.append(len(toks))
        if pack.size >= BUDGET:
            flush()
            pack, pending = Pack(), []
    if pending:
        flush()
    return out


def _core_task(model, tok, data, t, n):
    k, kind, delim = t["num_fewshot"][0], t["icl_task_type"], t.get("continuation_delimiter", " ")
    taken = set(random.Random(1234).sample(range(len(data)), k)) if k else set()
    shots = [data[j] for j in sorted(taken)]
    items = [d for j, d in enumerate(data) if j not in taken][:n]
    exact_match = kind == "language_modeling"
    res = _score(model, (build(d, kind, delim, shots, tok) for d in items), track_hits=exact_match)
    assert len(res) == len(items)
    if exact_match:
        return sum(r[0][1] for r in res) / len(items)
    # Each choice still needs a score to identify the model's preferred answer.
    correct = 0
    for d, options in zip(items, res):
        losses = [option[0] for option in options]
        correct += losses.index(min(losses)) == d["gold"]
    return correct / len(items)


def _lm_unit(tok, ctx, cont):
    enc = tok.encode(ctx + cont)
    ids, cut = enc.ids, max(0, len(enc.ids) - MAX_LEN)
    s = next(i for i, (a, _) in enumerate(enc.offsets) if i > 0 and a >= len(ctx))
    return [ids[cut:]], [(s - cut, len(ids) - cut)], len(tok.decode(ids[s:]).encode())


def _bpb(model, tok, pairs):
    units = [_lm_unit(tok, ctx, cont) for ctx, cont in pairs]
    nats = sum(r[0][0] * r[0][2] for r in _score(model, (u[:2] for u in units)))
    return nats / math.log(2) / sum(u[2] for u in units)


def _mmlu_bpb(model, tok, questions):
    random.Random(1337).shuffle(questions)
    assert len(questions) >= 1000
    units, nbytes = [], 0
    for d in questions[:1000]:
        q, opts = d["query"].split("\nChoices\n")
        item = dict(query=q + "\nAnswer:", choices=[o[3:] for o in opts.split("\n")], gold=d["gold"])
        # All options determine the common token prefix. Only the gold span goes to CUDA.
        toks, spans = build(item, "multiple_choice", " ", [], tok)
        gold = d["gold"]
        t, (start, end) = toks[gold], spans[gold]
        units.append(([t], [(start, end)]))
        nbytes += len(tok.decode(t[start:end]).encode())
    results = _score(model, units, track_hits=False)
    nats = sum(r[0][0] * r[0][2] for r in results)
    return nats / math.log(2) / nbytes


def diagnostics(path):
    start = time.monotonic()
    model, meta = load(path)
    tok = load_tokenizer(TOKENIZER)
    ev = lambda p: [json.loads(line) for line in open(f"{BUNDLE}/eval_data/{p}")]
    baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(open(f"{BUNDLE}/eval_meta_data.csv"))}
    centered = []
    for t in yaml.safe_load(open(f"{BUNDLE}/core.yaml"))["icl_tasks"]:
        data = ev(t["dataset_uri"])
        random.Random(1337).shuffle(data)
        acc = _core_task(model, tok, data, t, CORE_N.get(t["label"], 500))
        rb = baselines[t["label"]] / 100
        centered.append((acc - rb) / (1 - rb))
        print(len(centered), t["label"], round(time.monotonic()-start, 1), file=sys.stderr, flush=True)
    assert len(centered) == 22
    bench = {"CORE": sum(centered) / len(centered)}
    bench["MMLU bits per byte"] = _mmlu_bpb(model, tok, ev("world_knowledge/mmlu.jsonl"))
    print("MMLU", round(time.monotonic()-start,1), file=sys.stderr, flush=True)
    gsm = ev("symbolic_problem_solving/gsm8k.jsonl")
    random.Random(1337).shuffle(gsm)
    bench["GSM8K bits per byte"] = _bpb(model, tok, [("Question: " + d["context"] + "\nAnswer:", " " + d["chain_of_thought"]
                                                      + "\n#### " + d["answer"]) for d in gsm[:500]])
    math_ = ev("symbolic_problem_solving/math.jsonl")
    random.Random(1337).shuffle(math_)
    bench["MATH bits per byte"] = _bpb(model, tok, [("Problem: " + d["context"] + "\nSolution:", " " + d["chain_of_thought"])
                                                     for d in math_[:500]])
    bench["HumanEval bits per byte"] = _bpb(model, tok, [(d["prompt"], d["canonical_solution"])
                                                         for d in ev("programming/human_eval.jsonl")])
    assert len(gsm) >= 500 and len(math_) >= 500
    return dict(step=meta["step"], tokens=meta["tokens_seen"], bench=bench)


if __name__ == "__main__":
    if sys.argv[1:] == ["--diagnostics"]:
        result = diagnostics("final")
    elif not sys.argv[1:]:
        model, meta = load("final")
        result = dict(step=meta["step"], val_bpb=validation(model, load_tokenizer(TOKENIZER)))
    else:
        raise SystemExit("usage: score.py [--diagnostics]")
    print(json.dumps(result, allow_nan=False))
