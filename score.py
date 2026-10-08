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
import uuid
import zipfile

import torch
import torch.nn.functional as F
import yaml
from jinja2 import Template

from chrysalis.model import TOKENIZER, Model, MoE, Seq, saved_config
from chrysalis.tok import load as load_tokenizer

DEVICE = torch.device("mps")
BUNDLE, LONG = "data/eval_bundle", "data/long_eval"
BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
MAX_LEN, BUDGET, LONG_LEN = 4096, 16384, 32768
CORE_N = dict(squad=100, coqa=100, arc_easy=150, lambada_openai=150, bigbench_qa_wikidata=150, bigbench_operators=150,
              piqa=250, openbook_qa=300, hellaswag=300, hellaswag_zeroshot=300, boolq=300, commonsense_qa=300,
              bigbench_language_identification=200)
WORDS = ("amber brave calm dusty eager fancy gentle hollow icy jolly keen lucky misty noble proud quiet rapid silky "
         "tidy vivid witty zesty bold crisp faint grand apple badger cedar dragon ember falcon garden harbor island "
         "jaguar kettle lantern meadow needle orchid parrot quarry river saddle tiger valley walrus zebra anchor basket "
         "comet desert engine").split()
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


@torch.no_grad()
def _spans(model, ids, spans):
    pack = Pack(False)
    pack.doc(list(ids), 0, -1)
    for s, e in spans:
        pack.rows += range(s - 1, e - 1)
        pack.targets += ids[s:e]
        pack.sizes.append(e - s)
    return forward_packed(model, pack)


def _assemble(tok, parts):
    text, marks = "", []
    for piece, scored in parts:
        if scored:
            marks.append((len(text), len(text) + len(piece)))
        text += piece
    enc = tok.encode(text)
    starts = [a for a, _ in enc.offsets]
    at = lambda c: next((i for i in range(1, len(starts)) if starts[i] >= c), len(starts))
    return enc.ids, [(at(a), at(b)) for a, b in marks]


def _fill(paras, rng, budget, inserts):
    chosen, used = [], 0
    for i in rng.sample(range(len(paras)), len(paras)):
        if used + paras[i][1] > budget:
            break
        chosen.append(paras[i][0])
        used += paras[i][1]
    for s in inserts:
        chosen.insert(rng.randint(0, len(chosen)), s)
    return "\n".join(chosen)


def _fit(tok, build, length):
    budget = length
    while True:
        ids, spans = _assemble(tok, build(budget))
        if len(ids) <= length:
            return ids, spans
        budget -= len(ids) - length + 64


def _recall_items(tok, paras, task, rng, haystacks=8, queries=5):
    out = []
    for _ in range(haystacks):
        seed = rng.getrandbits(64)

        def build(budget):
            r = random.Random(seed)
            keys = r.sample([f"{a}-{b}" for a in WORDS for b in WORDS if a != b], 24)
            number = lambda: str(r.randint(1000000, 9999999))
            uid = lambda: str(uuid.UUID(int=r.getrandbits(128), version=4))
            if task == "json_kv":
                pairs, size = [], 0
                while size < budget - 64 * queries - 64:
                    k, v = uid(), uid()
                    pairs.append((k, v))
                    size += len(tok.encode(f'"{k}": "{v}", ').ids) - 1
                parts = [("Extract the value corresponding to the specified key in the JSON object below.\n\n"
                          + json.dumps(dict(pairs)) + "\n", False)]
                for k, v in r.sample(pairs, queries):
                    parts += [(f'\nKey: "{k}"\nCorresponding value:', False), (f" {v}", True), ("\n", False)]
                return parts
            kind = "uuid" if task == "mk_uuid" else "number"
            values = {k: [number() for _ in range(4)] if task == "mv" and i < queries else
                      [uid() if kind == "uuid" else number()] for i, k in enumerate(keys)}
            needles = [f"One of the special magic {kind}s for {k} is: {v}." for k in keys for v in values[k]]
            r.shuffle(needles)
            hay = _fill(paras, r, budget - 80 * queries - (36 if kind == "uuid" else 20) * len(needles), needles)
            parts = [(f"Some special magic {kind}s are hidden within the following text. Make sure to memorize it. "
                      f"I will quiz you about the {kind}s afterwards.\n{hay}\n", False)]
            for k in keys[:queries]:
                vs = sorted(values[k], key=hay.index)
                if task == "mv":
                    parts += [(f"\nWhat are all the special magic {kind}s for {k} mentioned in the provided text? The "
                               f"special magic {kind}s for {k} mentioned in the provided text are", False)]
                    for i, v in enumerate(vs):
                        parts += [(" " + v, True), ("," if i < len(vs) - 1 else ".", False)]
                else:
                    parts += [(f"\nWhat is the special magic {kind} for {k} mentioned in the provided text? The special "
                               f"magic {kind} for {k} mentioned in the provided text is", False), (" " + vs[0], True),
                              (".", False)]
            return parts

        out.append(_fit(tok, build, LONG_LEN))
    return out


def _icl_items(tok, rows, rng, tests=50):
    seed = rng.getrandbits(64)
    labels = sorted({x["label"] for x in rows["train"]})

    def build(budget):
        r = random.Random(seed)
        ids = dict(zip(labels, r.sample(range(len(labels)), len(labels))))
        by = {lab: r.sample([x for x in rows["train"] if x["label"] == lab], len([x for x in rows["train"] if x["label"] == lab]))
              for lab in labels}
        demos, used, k = [], 0, 0
        while used < budget - 48 * tests - 64 and any(by.values()):
            lab = labels[k % len(labels)]
            k += 1
            if by[lab]:
                x = by[lab].pop()
                t = f"{x['text']}\nlabel: {ids[lab]}\n\n"
                demos.append(t)
                used += len(tok.encode(t).ids) - 1
        r.shuffle(demos)
        parts = [("".join(demos), False)]
        for x in r.sample(rows["test"], tests):
            parts += [(f"{x['text']}\nlabel:", False), (f" {ids[x['label']]}", True), ("\n\n", False)]
        return parts

    return _fit(tok, build, LONG_LEN)


def long_context(model, tok):
    paras = [(p, len(tok.encode(p).ids) - 1) for p in json.load(open(f"{LONG}/filler.json"))]
    rng, accs = random.Random(LONG_LEN), []
    for task in ("json_kv", "mk_needle", "mk_uuid", "mv"):
        hit, n = 0, 0
        for ids, spans in _recall_items(tok, paras, task, rng):
            _, ok = _spans(model, ids, spans)
            hit, n = hit + sum(ok), n + len(ok)
        accs.append(hit / n)
    for name in ("trec", "banking77"):
        ids, spans = _icl_items(tok, json.load(open(f"{LONG}/{name}.json")), rng)
        _, ok = _spans(model, ids, spans)
        accs.append(sum(ok) / len(ok))
    return sum(accs) / len(accs)


def eval_data():
    if not os.path.exists(BUNDLE):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(BUNDLE_URL, "data/eval_bundle.zip")
        with zipfile.ZipFile("data/eval_bundle.zip") as z:
            z.extractall("data")
        os.remove("data/eval_bundle.zip")
    if not os.path.exists(f"{LONG}/banking77.json"):
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        os.makedirs(LONG, exist_ok=True)
        paras = set()
        for line in open(f"{BUNDLE}/eval_data/language_understanding/lambada_openai.jsonl"):
            d = json.loads(line)
            paras.add(d["context"] + " " + d["continuation"] + ".")
        json.dump(sorted(paras), open(f"{LONG}/filler.json", "w"))
        for name, repo, rev, label in (("trec", "CogComp/trec", "refs/convert/parquet", "coarse_label"),
                                       ("banking77", "legacy-datasets/banking77", "main", "label")):
            split = {}
            for s in ("train", "test"):
                files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                         if f.endswith(".parquet") and (f"/{s}/" in f or f"/{s}-" in f)]
                split[s] = [dict(text=r["text"].strip(), label=int(r[label])) for f in files
                            for r in pq.read_table(hf_hub_download(repo, f, repo_type="dataset", revision=rev)).to_pylist()]
            json.dump(split, open(f"{LONG}/{name}.json", "w"))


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
    bench["Long recall+ICL 32K"] = long_context(model, tok)
    return dict(step=meta["step"], tokens=meta["tokens_seen"], bench=bench)


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1])))
