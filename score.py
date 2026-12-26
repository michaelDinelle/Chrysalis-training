"""Evaluate the same final checkpoint in two stages. Only validation BPB ranks trials."""
from concurrent.futures import ThreadPoolExecutor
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
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from chrysalis import model as architecture
from chrysalis.model import TOKENIZER, Seq
from chrysalis.tok import load as load_tokenizer

DEVICE = torch.device("cuda")
TRAIN = "data/train"
BUDGET, SEQ = 16384, 2048


@triton.jit
def _causal4(X, W, Pos, Y, N, D: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    col = i % D
    pos = tl.load(Pos + i // D, mask=i < N, other=0)
    x = tl.load(X + i, mask=i < N, other=0.).to(tl.float32)
    prev = tl.full((1024,), 0., tl.float32)
    for j in tl.static_range(1, 4):
        old = tl.load(X + i - j * D, mask=pos >= j, other=0.).to(tl.float32)
        prev += old * tl.load(W + j * D + col).to(tl.float32)
    tl.store(Y + i, x * (1. + tl.load(W + col).to(tl.float32)) + prev, mask=i < N)


def _conv(self, x, pos):
    x = x.contiguous()
    y = torch.empty_like(x)
    _causal4[(triton.cdiv(x.numel(), 1024),)](x, self.w, pos, y, x.numel(), x.shape[-1], enable_fp_fusion=False)
    return y


def _table_read(table, idx, rows, selected):
    # Evaluation has one token per position. Gather only its selected slots.
    return table[idx.remainder(rows)[:, None, None], selected]


@triton.jit
def _answer_loss(Z, Targets, P, Sink, Out, Cap: tl.constexpr, Copy: tl.constexpr, V: tl.constexpr):
    # Only two normalized logits enter this target's mixture. Sum over
    # the entire vocabulary, without materializing a dense copy distribution.
    tl.static_assert(V % 4096 == 0)
    r = tl.program_id(0)
    z = Z + r * V
    m = -float("inf")
    s = 0.
    for start in range(0, V, 4096):
        w = tl.load(z + start + tl.arange(0, 4096)).to(tl.float32)
        x = Cap * libdevice.tanh(w / Cap)
        mx = tl.maximum(m, tl.max(x, 0))
        s = s * tl.exp(m - mx) + tl.sum(tl.exp(x - mx), 0)
        m = mx
    lse = m + tl.log(s)
    t = tl.load(Targets + r)
    alpha = tl.exp(Cap * libdevice.tanh(tl.load(z + Copy).to(tl.float32) / Cap) - lse)
    lm = tl.exp(Cap * libdevice.tanh(tl.load(z + t).to(tl.float32) / Cap) - lse)
    p = lm * (1. + alpha * tl.load(Sink + r) / tl.maximum(1. - alpha, 1.e-6)) + alpha * tl.load(P + r)
    tl.store(Out + r, -tl.log(tl.maximum(tl.where(t == Copy, 0., p), 1.e-30)))


def _loss(model, h, idx, seq, rows, targets):
    full = torch.zeros_like(idx).scatter_(0, rows, targets)
    pc, sink = model.pointer(h, idx, full, seq)
    pc, sink = pc[rows], sink[rows]
    losses = torch.empty_like(pc)
    for start in range(0, len(rows), 4096):
        r = rows[start:start + 4096]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.head(h[F.pad(r, (0, -len(r) % 256))])[:len(r)]
        _answer_loss[(len(logits),)](logits, targets[start:], pc[start:], sink[start:], losses[start:],
                                     architecture.SOFTCAP, model.pointer.copy_id, logits.shape[1])
    return losses


class Pack:
    def __init__(self):
        self.shared = False
        self.aligned = 0
        self.tokens, self.cu = [], [0]
        self.rows, self.targets, self.sizes = [], [], []

    def doc(self, t):
        self.aligned += -(-len(t) // 64) * 64
        self.tokens.append(t)
        self.cu.append(self.cu[-1] + len(t))
        return self.cu[-2]

    def full(self, model, large=False):
        # Dense readouts need a bound on projected vocabulary rows as well as input tokens.
        if len(self.rows) >= getattr(model, "max_targets", math.inf):
            return True
        return self.size >= 20736 if large else self.aligned >= BUDGET

    @property
    def size(self):
        return self.cu[-1]


def _cuda(x):
    return torch.as_tensor(np.asarray(x, dtype=np.int64)).to(DEVICE, non_blocking=True)


@torch.no_grad()
def forward_packed(model, pack, *, track_hits=False):
    if hasattr(model, "score_packed"):
        return model.score_packed(pack, track_hits=track_hits)
    pad = -pack.size % 256
    if pad:
        pack.doc(np.zeros(pad, dtype=np.uint16))
    cu = torch.tensor(pack.cu)
    lengths = np.diff(pack.cu)
    pos = np.arange(pack.size) - np.repeat(pack.cu[:-1], lengths)
    tokens = np.concatenate(pack.tokens)
    idx = _cuda(tokens)
    seq = Seq(cu.int().to(DEVICE, non_blocking=True), cu.to(DEVICE, non_blocking=True),
              _cuda(pos), int(lengths.max()), cu_cpu=cu)
    rows, targets = _cuda(pack.rows), _cuda(pack.targets)
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        h = model.trunk(idx, seq)
    # Dense answer spans benefit from a target-only readout. The dense
    # mixture is still needed for exact matches, repeated rows, or a copy
    # token in the source. Short spans are faster with that path too.
    if not track_hits and not pack.shared and len(rows) >= 768 and model.pointer.copy_id not in tokens:
        return _loss(model, h, idx, seq, rows, targets)
    mix = model.mixture(h, idx, seq)
    n = len(rows)
    pad = -n % 128
    if pad:
        rows, targets = F.pad(rows, (0, pad)), F.pad(targets, (0, pad))
    result = []
    for r, t in zip(rows.split(256), targets.split(256)):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = model.logits(h[r])
        logits = mix(logits, r)
        result.append(logits.argmax(-1) == t if track_hits else F.cross_entropy(logits, t, reduction="none"))
    return torch.cat(result)[:n]


def _validation_row(r):
    from chrysalis.data import BOS, META_CLOSE, META_OPEN, PAD
    meta = (np.cumsum(r == META_OPEN) - np.cumsum(r == META_CLOSE) > 0) | (r == META_CLOSE)
    x, y = r[:-1], np.where(meta | (r == PAD), -1, r)[1:]
    return x, y, np.union1d([0], np.flatnonzero(x == BOS))


def validation(model, tok, row=_validation_row):
    per_source = []
    for src in sorted(os.listdir(TRAIN)):
        rows = np.fromfile(f"{TRAIN}/{src}/val.bin", np.uint16).reshape(-1, SEQ + 1).astype(np.int64)
        nats, nbytes, pack = 0.0, 0, Pack()
        for k, r in enumerate(rows):
            x, y, starts = row(r)
            count = 0
            for a, b in zip(starts, np.append(starts[1:], len(x))):
                keep = np.flatnonzero(y[a:b] >= 0)
                at = pack.doc(x[a:b])
                pack.rows += (at + keep).tolist()
                pack.targets += y[a:b][keep].tolist()
                count += len(keep)
            if count:
                pack.sizes.append(count)
            if pack.full(model) or k == len(rows) - 1:
                losses = [x.mean().item() for x in forward_packed(model, pack).cpu().split(pack.sizes)]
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


def _load_eval(path):
    model, meta = load(path)
    # Local to the scoring process. Serving and training still use the original kernels.
    architecture._table_read = _table_read
    for m in model.modules():
        if isinstance(m, architecture.Canon) and m.K == 4:
            m._conv = _conv.__get__(m)
    return model, meta


BUNDLE = "data/eval_bundle"
MAX_LEN = 4096


def _encode(tok, texts):
    # Batched tokenization without offsets. Remove the post-processor BOS here
    # and insert it once for the complete question, including its examples.
    for start in range(0, len(texts), 1024):
        tokens, sizes = tok.encode_np(texts[start:start + 1024])
        for seq in np.split(tokens, sizes.cumsum()[:-1]):
            yield seq[1:]


def _core_units(tok, data, task):
    kind = task["icl_task_type"]
    k = task["num_fewshot"][0]
    delim = task.get("continuation_delimiter", " ")
    bos = np.array([tok.token_to_id("<|bos|>")], dtype=np.uint16)
    if kind == "multiple_choice":
        texts = [[d["query"] + delim + c for c in d["choices"]] for d in data]
    elif kind == "schema":
        texts = [[c + delim + d["continuation"] for c in d["context_options"]] for d in data]
    elif kind == "language_modeling":
        texts = []
        for d in data:
            p = d["context"].strip() + delim
            texts.append([p.strip(), p + d["continuation"]])
    else:
        raise ValueError(f"unknown CORE task type {kind}")

    # With this tokenizer the blank-line separator ends a pretoken. Encode
    # each demonstration once, keeping that separator and the sampled order.
    if k:
        demos = list(_encode(tok, [q[1 if kind == "language_modeling" else d["gold"]] + "\n\n" for q, d in zip(texts, data)]))
    answers = _encode(tok, [s for q in texts for s in q])
    for i, q in enumerate(texts):
        prefix = [bos]
        if k:
            # Same ordered population as [j for j in range(n) if j != i].
            picks = random.Random(1234 + i).sample(range(len(data) - 1), k)
            prefix.extend(demos[j + (j >= i)] for j in picks)
        seqs = [next(answers) for _ in q]
        off = sum(map(len, prefix))
        if kind == "language_modeling":
            a, b = seqs
            if len(a) >= len(b) or not np.array_equal(a, b[:len(a)]):
                raise ValueError("invalid CORE language modeling prefix")
            seqs = [b]
            starts = [len(a)]
        else:
            right = kind == "schema"
            size = min(map(len, seqs))
            parts = [x[-size:][::-1] if right else x[:size] for x in seqs]
            diff = np.flatnonzero(np.any([p != parts[0] for p in parts[1:]], axis=0))
            shared = int(diff[0]) if len(diff) else size
            starts = [len(x) - shared if right else shared for x in seqs]
        spans = [(off + s, off + len(x)) for x, s in zip(seqs, starts)]
        yield [np.concatenate((*prefix, x)) for x in seqs], spans


def _score(model, units, *, track_hits=False, multiple_choice=False, large=False):
    pack, batches, counts, sizes = Pack(), [], [], []
    for toks, spans in units:
        # One prefix produces the same next-token distribution for every
        # single-token choice. Keep every target, including tied choices.
        share = multiple_choice and all(e - s == 1 for s, e in spans)
        pack.shared |= share
        for i, (t, (s, e)) in enumerate(zip(toks, spans, strict=True)):
            assert 1 <= s <= e <= len(t)
            if not share or not i:
                b = pack.doc(t)
            pack.rows.extend(range(b + s - 1, b + e - 1))
            pack.targets.extend(t[s:e])
            sizes.append(e - s)
        counts.append(len(toks))
        if pack.full(model, large):
            batches.append(forward_packed(model, pack, track_hits=track_hits))
            pack = Pack()
    if pack.size:
        batches.append(forward_packed(model, pack, track_hits=track_hits))
    values = torch.cat(batches).cpu().split(sizes)
    parts = ((None, bool(x.all()), len(x)) if track_hits else (x.mean().item(), None, len(x)) for x in values)
    return [[next(parts) for _ in range(n)] for n in counts]


def _core_hits(model, data, task, units):
    kind = task["icl_task_type"]
    exact = kind == "language_modeling"
    # Keep the original chunk-aligned batches for short sequences. Longer
    # prompts fill the GPU more efficiently at roughly 20k actual tokens.
    large = sum(len(seqs[0]) for seqs, _ in units) >= 256 * len(units)
    res = _score(model, units, track_hits=exact, multiple_choice=kind == "multiple_choice", large=large)
    if exact:
        return [r[0][1] for r in res]
    hits = []
    for item, options in zip(data, res, strict=True):
        losses = [option[0] for option in options]
        hits.append(losses.index(min(losses)) == item["gold"])
    return hits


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
        # All options determine the common token prefix. Only the gold span goes to CUDA.
        texts = [q + "\nAnswer: " + o[3:] for o in opts.split("\n")]
        toks = [e.ids for e in tok.encode_batch(texts)]
        start = next((i for i, col in enumerate(zip(*toks)) if len(set(col)) > 1), min(map(len, toks)))
        t = toks[d["gold"]]
        end = len(t)
        cut = max(0, end - MAX_LEN)
        units.append(([t[cut:]], [(start - cut, end - cut)]))
        nbytes += len(tok.decode(t[start:end]).encode())
    results = _score(model, units, track_hits=False)
    nats = sum(r[0][0] * r[0][2] for r in results)
    return nats / math.log(2) / nbytes


def diagnostics(path):
    return measure(load_tokenizer(TOKENIZER), lambda: _load_eval(path))


def measure(tok, load_model):
    """Run the entire diagnostic suite with the checkpoint's own tokenizer."""
    start = time.monotonic()
    with open(f"{BUNDLE}/eval_meta_data.csv") as f:
        baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(f)}

    def ev(path):
        with open(f"{BUNDLE}/eval_data/{path}") as f:
            return [json.loads(line) for line in f]

    def prepare(task):
        data = ev(task["dataset_uri"])
        random.Random(1337).shuffle(data)
        return data, list(_core_units(tok, data, task))

    with open(f"{BUNDLE}/core.yaml") as f:
        tasks = yaml.safe_load(f)["icl_tasks"]
    centered, count = [], 0
    with ThreadPoolExecutor(max_workers=1) as cpu:
        prompts = cpu.map(prepare, tasks)
        model, meta = load_model()
        for t, (data, units) in zip(tasks, prompts, strict=True):
            hits = _core_hits(model, data, t, units)
            assert len(hits) == len(data)
            count += len(hits)
            acc = float(np.mean(hits, dtype=np.float32))
            rb = 0.01 * baselines[t["label"]]
            centered.append((acc - rb) / (1 - rb))
            print(len(centered), t["label"], len(hits), round(time.monotonic()-start, 1), file=sys.stderr, flush=True)
    if len({t["label"] for t in tasks}) != 22 or len(centered) != 22 or count != 91037:
        raise ValueError(f"incomplete CORE suite: {len(centered)} tasks, {count} questions")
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
        model, meta = _load_eval("final")
        result = dict(step=meta["step"], val_bpb=validation(model, load_tokenizer(TOKENIZER)))
    else:
        raise SystemExit("usage: score.py [--diagnostics]")
    print(json.dumps(result, allow_nan=False))
