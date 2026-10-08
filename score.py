import csv
import gc
import json
import math
import os
import queue
import random
import sys
import threading
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from jinja2 import Template

from chrysalis.model import TOKENIZER, Model, MoE, Seq, saved_config
from chrysalis.tok import load as load_tokenizer

DEVICE = torch.device("mps")
BUNDLE, TRAIN = "data/eval_bundle", "data/train"
BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
MAX_LEN, BUDGET, SEQ = 4096, 16384, 2048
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


class Pack:
    def __init__(self, share):
        self.share, self.tokens, self.cu, self.pos, self.parent = share, [], [0], [], []
        self.size = 0
        self.rows, self.targets, self.sizes = [], [], []

    def doc(self, t, at, up):
        self.tokens += t
        self.pos += range(at, at + len(t))
        self.parent.append(up)
        self.cu.append(self.cu[-1] + len(t))
        self.size += -(-len(t) // 64) * 64
        return self.cu[-2]

    def add(self, toks, spans, base=0):
        p = max(common(toks) // 64 * 64, base) if self.share and len(toks) > 1 else base
        if p > base:
            up, root = len(self.parent), self.doc(toks[0][base:p], base, -1)
        for t, (s, e) in zip(toks, spans):
            assert s - 1 >= base, "an answer's first token must be predicted after the cached prompt"
            if p > base:
                b = self.doc(t[p:-1], p, up) if len(t) - 1 > p else None
                self.rows += [root + j - base if j < p else b + j - p for j in range(s - 1, e - 1)]
            else:
                b = self.doc(t[base:], base, -1)
                self.rows += range(b + s - 1 - base, b + e - 1 - base)
            self.targets += t[s:e]
            self.sizes.append(e - s)


@torch.no_grad()
def forward_packed(model, pack, prefix=None, chunk=256):
    tokens, rows, targets, cu, pos, parent = pack.tokens, pack.rows, pack.targets, pack.cu, pack.pos, pack.parent
    pad, extra = -len(tokens) % 256, -len(rows) % chunk
    tokens, cu, pos, parent = tokens + [0] * pad, cu + [cu[-1] + pad] * bool(pad), pos + list(range(pad)), parent + [-1] * bool(pad)
    rows, targets = rows + [0] * extra, targets + [0] * extra
    idx, cu = torch.tensor(tokens, device=DEVICE), torch.tensor(cu)
    seq = Seq(cu.int().to(DEVICE), cu.to(DEVICE), torch.tensor(pos, device=DEVICE), int((cu[1:] - cu[:-1]).max()),
              cu_cpu=cu, parent=parent if pack.share else None, prefix=prefix)
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        h = model.trunk(idx, seq)
    mix = model.mixture(h, idx, seq)
    rows, targets = torch.tensor(rows, device=DEVICE), torch.tensor(targets, device=DEVICE)
    losses, hits = [], []
    for a in range(0, len(rows), chunk):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = model.logits(h[rows[a:a + chunk]])
        logits = mix(logits, rows[a:a + chunk])
        t = targets[a:a + chunk]
        losses.append(F.cross_entropy(logits, t, reduction="none"))
        hits.append(logits.argmax(-1) == t)
    n = sum(pack.sizes)
    losses, hits = torch.cat(losses)[:n].cpu().split(pack.sizes), torch.cat(hits)[:n].cpu().split(pack.sizes)
    del h, seq, logits, mix
    torch.mps.empty_cache()
    return [x.mean().item() for x in losses], [bool(x.all()) for x in hits]


@torch.no_grad()
def prompt_cache(model, toks):
    pack = Pack(True)
    pack.doc(list(toks), 0, -1)
    pad = -len(pack.tokens) % 256
    tokens, cu = pack.tokens + [0] * pad, torch.tensor(pack.cu + [pack.cu[-1] + pad] * bool(pad))
    seq = Seq(cu.int().to(DEVICE), cu.to(DEVICE), torch.tensor(pack.pos + list(range(pad)), device=DEVICE),
              int((cu[1:] - cu[:-1]).max()), cu_cpu=cu, parent=pack.parent + [-1] * bool(pad), capture={"n": len(toks)})
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        model.trunk(torch.tensor(tokens, device=DEVICE), seq)
    del seq.capture["n"]
    return seq.capture


def prefetch(items):
    q, end = queue.Queue(1), object()

    def run():
        try:
            for x in items:
                q.put(x)
            q.put(end)
        except BaseException as e:
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not end:
        if isinstance(x, BaseException):
            raise x
        yield x


def _packs(units, base):
    pack, pending = Pack(True), []
    for toks, spans in units:
        pack.add(toks, spans, base)
        pending.append(len(toks))
        if pack.size >= BUDGET:
            yield pack, pending
            pack, pending = Pack(True), []
    if pending:
        yield pack, pending


def _score(model, units, base=0, cache=None):
    out = []
    for pack, pending in prefetch(_packs(units, base)):
        loss, hit = forward_packed(model, pack, prefix=cache)
        k = 0
        for n in pending:
            out.append(list(zip(loss[k:k + n], hit[k:k + n], pack.sizes[k:k + n])))
            k += n
    return out


def _core_task(model, tok, data, t, n):
    k, kind, delim = t["num_fewshot"][0], t["icl_task_type"], t.get("continuation_delimiter", " ")
    taken = set(random.Random(1234).sample(range(len(data)), k)) if k else set()
    shots = [data[j] for j in sorted(taken)]
    items = [d for j, d in enumerate(data) if j not in taken][:n]
    head = [build(d, kind, delim, shots, tok) for d in items[:32]]
    base = common([b[0][0] for b in head]) // 64 * 64 if k else 0
    prompt, order, rest = head[0][0][0][:base], [], []

    def stream():
        for i, d in enumerate(items):
            b = head[i] if i < len(head) else build(d, kind, delim, shots, tok)
            if base and all(x[:base] == prompt for x in b[0]):
                order.append(i)
                yield b
            else:
                rest.append((i, b))

    res = [None] * len(items)
    cache = prompt_cache(model, prompt) if base else None
    for i, r in zip(order, _score(model, stream(), base, cache)):
        res[i] = r
    del cache
    for (i, _), r in zip(rest, _score(model, (b for _, b in rest))):
        res[i] = r
    correct, loss, scored = 0, 0.0, 0
    for d, r in zip(items, res):
        losses = [x[0] for x in r]
        if kind == "language_modeling":
            correct += int(r[0][1])
            loss, scored = loss + losses[0], scored + 1
        else:
            correct += int(losses.index(min(losses)) == d["gold"])
            if math.isfinite(losses[d["gold"]]):
                loss, scored = loss + losses[d["gold"]], scored + 1
    return correct / len(items), loss / max(scored, 1)


def _lm_unit(tok, ctx, cont):
    enc = tok.encode(ctx + cont)
    ids, cut = enc.ids, max(0, len(enc.ids) - MAX_LEN)
    s = next(i for i, (a, _) in enumerate(enc.offsets) if i > 0 and a >= len(ctx))
    return [ids[cut:]], [(s - cut, len(ids) - cut)], len(tok.decode(ids[s:]).encode())


def _bpb(model, tok, pairs):
    units = [_lm_unit(tok, ctx, cont) for ctx, cont in pairs]
    nats = sum(r[0][0] * r[0][2] for r in _score(model, (u[:2] for u in units)))
    return nats / math.log(2) / sum(u[2] for u in units)


def eval_data():
    if not os.path.exists(BUNDLE):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(BUNDLE_URL, "data/eval_bundle.zip")
        with zipfile.ZipFile("data/eval_bundle.zip") as z:
            z.extractall("data")
        os.remove("data/eval_bundle.zip")


def validation(model, tok):
    from chrysalis.data import BOS, META_CLOSE, META_OPEN, PAD

    per_source = []
    for src in sorted(os.listdir(TRAIN)):
        rows = np.fromfile(f"{TRAIN}/{src}/val.bin", np.uint16).reshape(-1, SEQ + 1).astype(np.int64)
        nats, nbytes, pack = 0.0, 0, Pack(False)
        for k, r in enumerate(rows):
            meta = (np.cumsum(r == META_OPEN) - np.cumsum(r == META_CLOSE) > 0) | (r == META_CLOSE)
            x, y = r[:-1], np.where(meta | (r == PAD), -1, r)[1:]
            starts = np.union1d([0], np.flatnonzero(x == BOS))
            count = 0
            for a, b in zip(starts, np.append(starts[1:], len(x))):
                keep = np.flatnonzero(y[a:b] >= 0)
                at = pack.doc(x[a:b].tolist(), 0, -1)
                pack.rows += (at + keep).tolist()
                pack.targets += y[a:b][keep].tolist()
                count += len(keep)
            if count:
                pack.sizes.append(count)
            if pack.size >= BUDGET or k == len(rows) - 1:
                losses, _ = forward_packed(model, pack)
                nats += sum(loss * n for loss, n in zip(losses, pack.sizes))
                nbytes += int(tok.nbytes[pack.targets].sum())
                pack = Pack(False)
        per_source.append(nats / math.log(2) / nbytes)
    return sum(per_source) / len(per_source)


def load(path):
    from safetensors.torch import load_file

    meta = json.load(open(os.path.join(path, "meta.json")))
    model = Model(saved_config(meta["config"])).eval()
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()
    for m in model.modules():
        if isinstance(m, MoE):
            m.drop_masters()
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
    model = model.to(DEVICE)
    gc.collect()
    torch.mps.empty_cache()
    torch.mps.set_per_process_memory_fraction(0.8)
    return model, meta


def score(path):
    eval_data()
    model, meta = load(path)
    tok = load_tokenizer(TOKENIZER)
    ev = lambda p: [json.loads(line) for line in open(f"{BUNDLE}/eval_data/{p}")]
    baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(open(f"{BUNDLE}/eval_meta_data.csv"))}
    centered, answer = [], []
    for t in yaml.safe_load(open(f"{BUNDLE}/core.yaml"))["icl_tasks"]:
        data = ev(t["dataset_uri"])
        random.Random(1337).shuffle(data)
        (acc, loss), rb = _core_task(model, tok, data, t, CORE_N.get(t["label"], 500)), baselines[t["label"]] / 100
        centered.append((acc - rb) / (1 - rb))
        answer.append(loss)
    bench = {"CORE": sum(centered) / len(centered), "CORE answer loss": sum(answer) / len(answer)}
    mmlu = ev("world_knowledge/mmlu.jsonl")
    random.Random(1337).shuffle(mmlu)
    units, meta_q = [], []
    for d in mmlu[:1000]:
        q, opts = d["query"].split("\nChoices\n")
        item = dict(query=q + "\nAnswer:", choices=[o[3:] for o in opts.split("\n")], gold=d["gold"])
        toks, spans = build(item, "multiple_choice", " ", [], tok)
        units.append((toks, spans))
        meta_q.append((d["gold"], [len(tok.decode(x[s:e]).encode()) for x, (s, e) in zip(toks, spans)]))
    hits, nats, nbytes = 0, 0.0, 0
    for (gold, nb), r in zip(meta_q, _score(model, units)):
        per_byte = [x[0] * x[2] / max(b, 1) for x, b in zip(r, nb)]
        hits += int(per_byte.index(min(per_byte)) == gold)
        nats, nbytes = nats + r[gold][0] * r[gold][2], nbytes + nb[gold]
    bench["MMLU"], bench["MMLU bits per byte"] = hits / len(meta_q), nats / math.log(2) / nbytes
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
    bench["Validation bits per byte"] = validation(model, tok)
    return dict(step=meta["step"], tokens=meta["tokens_seen"], bench=bench)


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1])))
