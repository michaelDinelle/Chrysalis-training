"""CORE: the DCLM paper's 22-task suite, scored with the same protocol as nanochat's leaderboard so the numbers
compare directly (prompt templates, few-shot sampling seeds, answer spans, random-baseline centering).
Runs on the GPU box, or on a Mac (MPS, the model's PyTorch and Metal paths: the same scores within near-ties).

  python eval/core.py runs/a-chrysalis [--max-per-task 500]            # a run dir (its latest checkpoint) or a checkpoint dir
  python eval/core.py runs/a-chrysalis --watch 1000 --max-per-task 500  # next to train.py: every 1000 steps as it trains

Scores of checkpoints inside a run land in RUN/evals.jsonl, which the dashboard (monitor/) charts over training. The
watcher also keeps the weights of every checkpoint it scores in RUN/scored/step_N/ (hard links, 2.5 GB each for the
635M model), since the trainer deletes all but its last few checkpoints.
Many examples are packed into one forward pass as separate documents; tests/test_model.py proves packed
documents can't see each other, so this matches one-example-at-a-time scoring. Off CUDA, a question's choices also
share their prompt (Pack; tests/test_generate.py proves it gives each full sequence's logits).
"""
import argparse
import csv
import gc
import glob
import json
import math
import os
import queue
import random
import sys
import threading
import time
import urllib.request
import zipfile

# MPS puts every allocation of 10-512 MiB in a 1 GiB heap unless it is under memory pressure (past its low watermark),
# and a few live tensors then pin several such heaps: load()'s 3 GB guard tripped with 0.7 GB live. A low watermark
# just past the weights (0.1 of the GPU's working set, ~3 GB on a 36 GB Mac) makes it size heaps to fit. Not a cap.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.1")
# tokenizing spreads over every core by default; scoring runs beside the user's own work, and 2 threads keep up with the GPU
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from jinja2 import Template  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.generate import device  # noqa: E402
from chrysalis import model as cm  # noqa: E402  (cm.FAST_EVAL, read when scoring)
from chrysalis.model import Config, Model, MoE, Seq  # noqa: E402
from chrysalis.tok import load as load_tokenizer  # noqa: E402

DEVICE = device()  # CUDA on the GPU box; on a Mac the model's PyTorch paths on MPS (same scores, slower)
PEAK = [0]  # a Mac: the most the device held in the current task

BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
# Capability slices of CORE (research/10): what a change does to knowledge, reading and reasoning, not only the average
SLICES = {"knowledge": ["jeopardy", "bigbench_qa_wikidata", "arc_easy", "arc_challenge", "openbook_qa"],
          "reading": ["squad", "coqa", "boolq"],
          "reasoning": ["bigbench_cs_algorithms", "bigbench_operators", "bigbench_dyck_languages", "agi_eval_lsat_ar",
                        "commonsense_qa"]}
MAX_LEN = 4096  # the training context; longer prompts keep their last MAX_LEN tokens (1024 for GPT-2)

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
    """Length of the shared prefix (or suffix) of token lists."""
    n = min(len(s) for s in seqs)
    for i in range(n):
        j = -1 - i if right else i
        if any(s[j] != seqs[0][j] for s in seqs):
            return i
    return n


def build(item, kind, delim, shots, tok, max_len):
    """(token lists, answer spans [(start, end)]) for one example."""
    ctx = dict(fewshot_examples=shots, continuation_delimiter=delim, item=item)
    enc = lambda texts: [e.ids for e in tok.encode_batch(texts)]  # tokenizer adds <|bos|>
    if kind == "multiple_choice":
        toks = enc([Template(MC).render(choice=c, **ctx) for c in item["choices"]])
        start = common(toks)
        spans = [(start, len(t)) for t in toks]
    elif kind == "schema":
        toks = enc([Template(SCHEMA).render(context=c, **ctx) for c in item["context_options"]])
        suffix = common(toks, right=True)
        spans = [(len(t) - suffix, len(t)) for t in toks]
    else:  # language_modeling: only the prompt with the continuation is scored
        without = Template(LM).render(include_continuation=False, **ctx).strip()
        with_ = Template(LM).render(include_continuation=True, **ctx)
        a, b = enc([without, with_])
        assert b[: len(a)] == a and len(a) < len(b), "prompt without continuation must be a token prefix"
        toks, spans = [b], [(len(a), len(b))]
    out_t, out_s = [], []
    for t, (s, e) in zip(toks, spans):  # crop from the left, as nanochat does
        cut = max(0, len(t) - max_len)
        out_t.append(t[cut:])
        out_s.append((s - cut, e - cut))
    return out_t, out_s


class Pack:
    """Examples for one forward pass, as one stream of documents, and the rows whose logits score them: each choice's
    answer tokens are predicted by the rows just before them. With `share` (our model off CUDA, Seq.parent), a
    question's choices run their common prefix (the few-shot prompt and the question) once: it is a document of its
    own, and each choice a document that continues it, without its last token, which predicts nothing scored."""

    def __init__(self, share):
        self.share, self.tokens, self.cu, self.pos, self.parent = share, [], [0], [], []
        self.size = 0  # tokens with each document rounded up to 64 (the Gated DeltaNet chunks it fills): what memory scales with
        self.rows, self.targets, self.sizes = [], [], []  # sizes: answer tokens per choice

    def doc(self, t, at, up):
        """Appends a document of tokens t at positions at.. (continuing segment `up`, or -1); returns its first row."""
        self.tokens += t
        self.pos += range(at, at + len(t))
        self.parent.append(up)
        self.cu.append(self.cu[-1] + len(t))
        self.size += -(-len(t) // 64) * 64
        return self.cu[-2]

    def add(self, toks, spans, base=0):
        # the shared prompt ends on a 64-token boundary: each choice's Gated DeltaNet chunks are then the ones its own
        # sequence would have (the chunked delta rule rounds per chunk), so sharing changes no result. base: the first
        # tokens of every sequence are a cached prompt (prompt_cache, a multiple of 64), which the documents continue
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
def forward_packed(model, pack, chunk=1024, prefix=None):
    """(mean loss, every argmax right) for each choice in the pack, from one forward pass. The LM head runs only on
    the rows that score something, `chunk` at a time, so the [tokens, vocab] logits never exist at once and the
    evaluation fits on the GPU next to a training run. Off CUDA, the stream is padded to a multiple of 256 tokens
    and the rows to a multiple of `chunk` (a document and rows that are never read): MPS builds its kernels per
    tensor shape, and fixed shapes let it reuse them from pack to pack. A CPLM model's mixture holds a few [chunk,
    vocab] tensors at once: 256 rows a time keeps it within load()'s guard."""
    cplm = getattr(model, "pointer", None) is not None
    chunk = 256 if cplm else chunk
    tokens, rows, targets, cu, pos, parent = pack.tokens, pack.rows, pack.targets, pack.cu, pack.pos, pack.parent
    if DEVICE.type != "cuda":
        pad, extra = -len(tokens) % 256, -len(rows) % chunk
        tokens, cu, pos, parent = tokens + [0] * pad, cu + [cu[-1] + pad] * bool(pad), pos + list(range(pad)), parent + [-1] * bool(pad)
        rows, targets = rows + [0] * extra, targets + [0] * extra
    idx, cu = torch.tensor(tokens, device=DEVICE), torch.tensor(cu)
    seq = Seq(cu.int().to(DEVICE), cu.to(DEVICE), torch.tensor(pos, device=DEVICE), int((cu[1:] - cu[:-1]).max()),
              cu_cpu=cu, parent=parent if pack.share else None, prefix=prefix)
    head = getattr(model, "logits", None)  # None for the HF wrapper, which returns logits directly
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        if getattr(model, "lift", None) is not None:  # LIFT scores refined once: its own states (Model.refine)
            model.refine(idx, seq)
        h = model.trunk(idx, seq) if head else model(idx, seq)
    # CPLM: the copy-pointer mixture's log-probabilities, which the loss and argmax below take as they take logits
    mix = model.mixture(h, idx, seq) if cplm else None
    rows, targets = torch.tensor(rows, device=DEVICE), torch.tensor(targets, device=DEVICE)
    losses, hits = [], []
    for a in range(0, len(rows), chunk):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = head(h[rows[a:a + chunk]]) if head else h[rows[a:a + chunk]]
        if mix is not None:
            logits = mix(logits, rows[a:a + chunk])
        t = targets[a:a + chunk]
        losses.append(F.cross_entropy(logits, t, reduction="none"))
        hits.append(logits.argmax(-1) == t)
    n = sum(pack.sizes)
    losses, hits = torch.cat(losses)[:n].cpu().split(pack.sizes), torch.cat(hits)[:n].cpu().split(pack.sizes)
    if DEVICE.type == "mps":  # hand back the pack's heaps: MPS counts cached heaps against load()'s guard, and heaps
        del h, seq, logits, mix  # that one live tensor pins would otherwise pile up from pack to pack
        PEAK[0] = max(PEAK[0], torch.mps.driver_allocated_memory())
        torch.mps.empty_cache()
    return [x.mean().item() for x in losses], [bool(x.all()) for x in hits]


@torch.no_grad()
def prompt_cache(model, toks):
    """A cached prompt (Seq.prefix): toks, a multiple of 64 tokens, run once; each layer keeps what continuing it needs
    (attention keys and values, Gated DeltaNet final states and last 3 convolution inputs, Engram's last tokens and
    convolution inputs)."""
    pack = Pack(True)
    pack.doc(list(toks), 0, -1)
    pad = -len(pack.tokens) % 256
    tokens, cu = pack.tokens + [0] * pad, torch.tensor(pack.cu + [pack.cu[-1] + pad] * bool(pad))
    seq = Seq(cu.int().to(DEVICE), cu.to(DEVICE), torch.tensor(pack.pos + list(range(pad)), device=DEVICE),
              int((cu[1:] - cu[:-1]).max()), cu_cpu=cu, parent=pack.parent + [-1] * bool(pad), capture={"n": len(toks)})
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        idx = torch.tensor(tokens, device=DEVICE)
        if model.lift is not None:  # LIFT: both passes' states (Model.refine)
            model.refine(idx, seq)
        model.trunk(idx, seq)
    del seq.capture["n"]
    return seq.capture


def packs(data, kind, shots_n, delim, tok, max_len, budget, share):
    """The task's examples in packs of about `budget` tokens: (Pack, each example's gold answer and number of choices)."""
    pack, pending = Pack(share), []
    for i, item in enumerate(data):
        shots = []
        if shots_n > 0:
            rng = random.Random(1234 + i)
            shots = [data[j] for j in rng.sample([j for j in range(len(data)) if j != i], shots_n)]
        toks, spans = build(item, kind, delim, shots, tok, max_len)
        pack.add(toks, spans)
        pending.append((item.get("gold"), len(toks)))
        if (pack.size if cm.FAST_EVAL else len(pack.tokens)) >= budget:
            yield pack, pending
            pack, pending = Pack(share), []
    if pending:
        yield pack, pending


def prefetch(items):
    """The generator `items`, run on a background thread one item ahead: the next pack is built while the device scores
    this one (waiting on the device releases the GIL), and at most one waits. Its errors surface here."""
    q, end = queue.Queue(1), object()

    def run():
        try:
            for x in items:
                q.put(x)
            q.put(end)
        except BaseException as e:  # noqa: BLE001  (handed to the consumer)
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not end:
        if isinstance(x, BaseException):
            raise x
        yield x


def evaluate_task(model, tok, data, kind, shots_n, delim, budget, max_len, share=False):
    """(accuracy, answer loss): answer loss is the mean per-token loss on the correct continuation. Accuracy sits at
    chance for small models; answer loss moves smoothly from the start and predicts accuracy at scale (OLMo's
    model ladders), so it gives a benchmark signal at speed-run scale."""
    correct, answer_loss, scored = 0, 0.0, 0
    for pack, pending in prefetch(packs(data, kind, shots_n, delim, tok, max_len, budget, share)):
        loss, hit = forward_packed(model, pack)
        k = 0
        for gold, n in pending:
            scores, ok = loss[k:k + n], hit[k:k + n]
            k += n
            if kind == "language_modeling":
                correct += int(ok[0])
                answer_loss, scored = answer_loss + scores[0], scored + 1
            else:  # a choice that is a token prefix of another has no answer tokens and scores NaN, as in nanochat
                correct += int(scores.index(min(scores)) == gold)
                if math.isfinite(scores[gold]):  # (3 of PIQA's 1,838 examples); answer loss leaves those out
                    answer_loss, scored = answer_loss + scores[gold], scored + 1
    return correct / len(data), answer_loss / max(scored, 1)


class HF(torch.nn.Module):
    """A Hugging Face causal LM behind our packed interface. Used to validate this harness: GPT-2 must reproduce
    the reference CORE numbers in the eval bundle (nanochat's code: gpt2 0.1139, gpt2-xl 0.2565)."""

    def __init__(self, name):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.m = AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()

    def forward(self, idx, seq):
        cu = seq.cu64.tolist()
        parts = [idx[s:e] for s, e in zip(cu, cu[1:])]
        out, i = [], 0
        while i < len(parts):  # right-padded batches (safe for a causal model), padding kept under ~8k tokens
            j = i + 1
            while j < len(parts) and (j + 1 - i) * max(len(p) for p in parts[i:j + 1]) <= 8192:
                j += 1
            group = parts[i:j]
            batch = torch.nn.utils.rnn.pad_sequence(group, batch_first=True)
            logits = self.m(batch).logits.float()
            out += [logits[k, :len(p)] for k, p in enumerate(group)]
            i = j
        return torch.cat(out)


def core(model, tok, max_len, bundle, max_per_task, budget, only=()):
    """CORE over the bundle's 22 tasks (or the labels in `only`): one printed line per task, then the scores."""
    tasks = [t for t in yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"] if not only or t["label"] in only]
    baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(open(f"{bundle}/eval_meta_data.csv"))}
    # prefix sharing (Pack): our model off CUDA, with GDN (LinearAttention._packed) if it has linear attention
    share = DEVICE.type != "cuda" and isinstance(model, Model) and model.c.linear == "gdn"
    if DEVICE.type == "mps":  # within load()'s 3 GB working-memory guard: 16K tokens counted as Pack.size, each document
        # rounded up to its Gated DeltaNet chunks (32K overflow it); the earlier path (chrysalis.model.FAST_EVAL off) 8K
        # tokens, as it always packed them
        budget = 16384 if cm.FAST_EVAL else min(budget, 8192)
    results, centered, answer = {}, {}, {}
    for t in tasks:
        t0 = time.time()
        data = [json.loads(line) for line in open(f"{bundle}/eval_data/{t['dataset_uri']}")]
        random.Random(1337).shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]
        acc, answer[t["label"]] = evaluate_task(model, tok, data, t["icl_task_type"], t["num_fewshot"][0],
                                                t.get("continuation_delimiter", " "), budget, max_len, share)
        peak = ""
        if DEVICE.type == "mps":  # the most the task held on the device (weights included), read before each release
            peak, PEAK[0] = f", peak {PEAK[0] / 1e9:.1f} GB", 0
            torch.mps.empty_cache()
        rb = baselines[t["label"]] / 100
        results[t["label"]], centered[t["label"]] = acc, (acc - rb) / (1 - rb)
        print(f"{t['label']:<35} acc {acc:.4f}  centered {centered[t['label']]:+.4f}  answer loss {answer[t['label']]:.4f}"
              f"  ({time.time() - t0:.0f}s{peak})", flush=True)
    scores = dict(core=sum(centered.values()) / len(centered), answer_loss=sum(answer.values()) / len(answer),
                  results=results, centered=centered, answer=answer, slices={})
    for name, labels in SLICES.items():
        if all(t in centered for t in labels):
            c, a = (sum(d[t] for t in labels) / len(labels) for d in (centered, answer))
            scores["slices"][name] = dict(centered=c, answer_loss=a)
            print(f"SLICE {name} {c:.4f} answer loss {a:.4f}")
    print(f"CORE {scores['core']:.4f}")
    print(f"ANSWER_LOSS {scores['answer_loss']:.4f}", flush=True)
    return scores


SUITE = "2026-10-02b"  # the suite's version: its records carry it, so a changed suite never mixes with older scores
# CORE examples per task (else 500, or the whole task if smaller), by each task's signal against its noise over Chrysalis 4's
# checkpoints (2026-10-02, standard CORE at 500): a strong task keeps SNR >= 3 with fewer, and a flat one (no trend
# over training) gains nothing from more. CORE's standard error ~0.0095 (0.0078 at 500 each)
CORE_N = dict(squad=100, coqa=100, arc_easy=150, lambada_openai=150, bigbench_qa_wikidata=150, bigbench_operators=150,
              piqa=250, openbook_qa=300, hellaswag=300, hellaswag_zeroshot=300, boolq=300, commonsense_qa=300,
              bigbench_language_identification=200)
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def _packs(units, base, budget, share):
    """(Pack, choices per unit) of about `budget` tokens (Pack.size) from units (token lists, spans), each continuing
    a cached prompt of `base` tokens."""
    pack, pending = Pack(share), []
    for toks, spans in units:
        pack.add(toks, spans, base)
        pending.append(len(toks))
        if pack.size >= budget:
            yield pack, pending
            pack, pending = Pack(share), []
    if pending:
        yield pack, pending


def _score(model, units, budget, share, base=0, cache=None):
    """Each unit's choices: (mean answer loss in nats per token, every answer token the argmax, answer tokens)."""
    out = []
    for pack, pending in prefetch(_packs(units, base, budget, share)):
        loss, hit = forward_packed(model, pack, prefix=cache)
        k = 0
        for n in pending:
            out.append(list(zip(loss[k:k + n], hit[k:k + n], pack.sizes[k:k + n])))
            k += n
    return out


def _core_task(model, tok, data, t, n, budget, share, max_len):
    """One CORE task with fixed few-shot examples (seeded, left out of the scored ones), cached once (prompt_cache) as
    far as every example shares them, to a 64-token boundary; an example cropped to max_len runs whole.
    Returns (accuracy, answer loss)."""
    k, kind, delim = t["num_fewshot"][0], t["icl_task_type"], t.get("continuation_delimiter", " ")
    taken = set(random.Random(1234).sample(range(len(data)), k)) if k else set()
    shots = [data[j] for j in sorted(taken)]
    items = [d for j, d in enumerate(data) if j not in taken][:n]
    head = [build(d, kind, delim, shots, tok, max_len) for d in items[:32]]
    base = common([b[0][0] for b in head]) // 64 * 64 if share and k else 0
    prompt, order, rest = head[0][0][0][:base], [], []

    def stream():  # tokenized on the prefetch thread, while the GPU runs earlier packs
        for i, d in enumerate(items):
            b = head[i] if i < len(head) else build(d, kind, delim, shots, tok, max_len)
            if base and all(x[:base] == prompt for x in b[0]):
                order.append(i)
                yield b
            else:
                rest.append((i, b))

    res = [None] * len(items)
    cache = prompt_cache(model, prompt) if base else None
    for i, r in zip(order, _score(model, stream(), budget, share, base, cache)):
        res[i] = r
    del cache
    for (i, _), r in zip(rest, _score(model, (b for _, b in rest), budget, share)):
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


def _lm_unit(tok, ctx, cont, max_len):
    """(token lists, spans, bytes) scoring cont after ctx, tokenized together: a token across the boundary counts as
    context, so the scored tokens are exactly those whose text is cont's, and bytes is their UTF-8 length."""
    enc = tok.encode(ctx + cont)
    ids, cut = enc.ids, max(0, len(enc.ids) - max_len)
    s = next(i for i, (a, _) in enumerate(enc.offsets) if i > 0 and a >= len(ctx))
    return [ids[cut:]], [(s - cut, len(ids) - cut)], len(tok.decode(ids[s:]).encode())


def _bpb(model, tok, pairs, budget, share, max_len):
    """Bits per byte of each continuation after its context (likelihood only), over all of them: total loss over total
    UTF-8 bytes of the continuations."""
    units = [_lm_unit(tok, ctx, cont, max_len) for ctx, cont in pairs]
    nats = sum(r[0][0] * r[0][2] for r in _score(model, (u[:2] for u in units), budget, share))
    return nats / math.log(2) / sum(u[2] for u in units)


def suite(model, tok, bundle, max_len=MAX_LEN, budget=None):
    """The pretraining eval suite on one model, likelihood only (nothing generated), as {"bench": {...}, "tasks": {...}}:
    CORE's 22 tasks with each task's few-shot examples fixed and cached once (the standard draws them per question, so
    its scores differ slightly; eval/core.py's CORE gives those); MMLU (1,000 questions: the answer text the model finds
    likeliest per byte, and bits per byte of the right one); bits per byte of 500 of GSM8K's and of MATH's reference
    solutions and HumanEval's 164; passkey retrieval at 1K, 2K and 4K tokens (20 each)."""
    share = DEVICE.type != "cuda" and isinstance(model, Model) and model.c.linear == "gdn"
    budget = budget or (16384 if share and cm.FAST_EVAL else 8192)
    ev = lambda path: [json.loads(line) for line in open(f"{bundle}/eval_data/{path}")]  # noqa: E731
    bench, tasks = {}, {}
    t0 = time.time()
    baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(open(f"{bundle}/eval_meta_data.csv"))}
    centered, answer, secs = {}, {}, {}
    for t in yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"]:
        data, ts = ev(t["dataset_uri"]), time.time()
        random.Random(1337).shuffle(data)
        acc, answer[t["label"]] = _core_task(model, tok, data, t, CORE_N.get(t["label"], 500), budget, share, max_len)
        rb = baselines[t["label"]] / 100
        centered[t["label"]], secs[t["label"]] = (acc - rb) / (1 - rb), round(time.time() - ts, 1)
    bench["CORE"], bench["CORE answer loss"] = sum(centered.values()) / len(centered), sum(answer.values()) / len(answer)
    tasks.update(centered)
    t1 = time.time()
    mmlu = ev("world_knowledge/mmlu.jsonl")
    random.Random(1337).shuffle(mmlu)
    units, meta = [], []
    for d in mmlu[:1000]:
        q, opts = d["query"].split("\nChoices\n")
        item = dict(query=q + "\nAnswer:", choices=[o[3:] for o in opts.split("\n")], gold=d["gold"])
        toks, spans = build(item, "multiple_choice", " ", [], tok, max_len)
        units.append((toks, spans))
        meta.append((d["gold"], [len(tok.decode(x[s:e]).encode()) for x, (s, e) in zip(toks, spans)]))
    hits, nats, nbytes = 0, 0.0, 0
    for (gold, nb), r in zip(meta, _score(model, units, budget, share)):
        per_byte = [x[0] * x[2] / max(b, 1) for x, b in zip(r, nb)]
        hits += int(per_byte.index(min(per_byte)) == gold)
        nats, nbytes = nats + r[gold][0] * r[gold][2], nbytes + nb[gold]
    bench["MMLU"], bench["MMLU bits per byte"] = hits / len(meta), nats / math.log(2) / nbytes
    t2 = time.time()
    gsm = ev("symbolic_problem_solving/gsm8k.jsonl")
    random.Random(1337).shuffle(gsm)
    bench["GSM8K bits per byte"] = _bpb(model, tok, [("Question: " + d["context"] + "\nAnswer:", " " + d["chain_of_thought"]
                                                      + "\n#### " + d["answer"]) for d in gsm[:500]], budget, share, max_len)
    math_ = ev("symbolic_problem_solving/math.jsonl")
    random.Random(1337).shuffle(math_)
    bench["MATH bits per byte"] = _bpb(model, tok, [("Problem: " + d["context"] + "\nSolution:", " " + d["chain_of_thought"])
                                                     for d in math_[:500]], budget, share, max_len)
    bench["HumanEval bits per byte"] = _bpb(model, tok, [(d["prompt"], d["canonical_solution"])
                                                         for d in ev("programming/human_eval.jsonl")], budget, share, max_len)
    t3 = time.time()
    rng, unit_len = random.Random(1234), len(tok.encode(FILLER).ids)
    units = []
    for length in (1024, 2048, 3968):
        for _ in range(20):
            key, reps = str(rng.randint(10000, 99999)), (length - 64) // unit_len
            at = rng.randint(0, reps)
            ctx = ("There is an important number hidden in a lot of irrelevant text. Find it and remember it. "
                   + FILLER * at + f"The pass key is {key}. Remember it. {key} is the pass key. " + FILLER * (reps - at)
                   + "What is the pass key? The pass key is")
            units.append(_lm_unit(tok, ctx, " " + key, max_len)[:2])
    bench["Passkey"] = sum(int(r[0][1]) for r in _score(model, units, budget, share)) / len(units)
    t4 = time.time()
    tasks["_seconds"] = dict(core=round(t1 - t0, 1), mmlu=round(t2 - t1, 1), bpb=round(t3 - t2, 1), passkey=round(t4 - t3, 1),
                             core_tasks=secs)
    print("  ".join(f"{k} {v:.4f}" for k, v in bench.items()) + f"  ({t4 - t0:.0f}s: {tasks['_seconds']})", flush=True)
    return dict(bench=bench, tasks=tasks)


def tokenizer(model):
    """A checkpoint's own tokenizer: its config stores the path relative to the repo (Chrysalis 6 moved to a new one)."""
    return load_tokenizer(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), model.c.tokenizer))


def load(model, path):
    """A checkpoint's weights, in `model` if it has the checkpoint's architecture, else in a model built from the
    checkpoint's config (a run can change shape mid-way: depth growth). Returns (model, meta)."""
    from safetensors.torch import load_file

    meta = json.load(open(os.path.join(path, "meta.json")))
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()})
    model = None  # free the previous checkpoint's model before building this one
    # built and loaded on the CPU, so the device only ever holds what scoring reads: the MoE experts' bf16 copies, not
    # their fp32 weights (the scorer shares the GPU with a trainer)
    model = Model(cfg).eval()
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()  # learnable multipliers and the PC layer, into their matrices (before the experts drop their masters)
    for m in model.modules():
        if isinstance(m, MoE):
            m.drop_masters()
        if isinstance(m, torch.nn.Linear) and DEVICE.type == "mps":  # they only enter bf16 matmuls under autocast: the
            m.weight.data = m.weight.data.to(torch.bfloat16)          # same results from bf16 copies, 0.2 GB less
            if m.bias is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
    model = model.to(DEVICE)
    if DEVICE.type == "mps":  # scoring works in at most 3 GB beside the weights: fail fast rather than swap the Mac
        gc.collect()
        torch.mps.empty_cache()  # what an earlier checkpoint or test left cached would otherwise count as weights here
        torch.mps.set_per_process_memory_fraction((torch.mps.driver_allocated_memory() + 3e9) / torch.mps.recommended_max_memory())
    return model, meta


def record(run, meta, scores, per_task, started):
    """Appends one evaluation to RUN/evals.jsonl, which the dashboard (monitor/) charts over training. `started` and
    `time` bracket the evaluation, so the dashboard can tell its GPU sharing apart from a real throughput problem."""
    rec = dict(step=meta["step"], tokens=meta["tokens_seen"], started=round(started, 2), time=round(time.time(), 2),
               examples_per_task=per_task,
               bench={"CORE": scores["core"], "CORE answer loss": scores["answer_loss"]}, tasks=scores["centered"])
    with open(os.path.join(run, "evals.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def watch(run, every, bundle, args):
    """Scores each checkpoint whose step is a multiple of `every` as the trainer saves it, until the run finishes.
    Shares the GPU with the trainer, so it caps its own memory: measured at 5.3 GiB for the whole process on the
    635M-parameter model's largest packs, leaving the trainer's 22.6 GiB plus 3.6 GiB free on a 32 GB card."""
    if DEVICE.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.17)
    log, evals = os.path.join(run, "log.jsonl"), os.path.join(run, "evals.jsonl")
    seen = {r["step"] for r in map(json.loads, open(evals)) if r["examples_per_task"] == args.max_per_task} \
        if os.path.exists(evals) else set()
    model = None
    dones = lambda: sum('"event": "done"' in line for line in open(log)) if os.path.exists(log) else 0  # noqa: E731
    before = dones()  # a resumed run's log already holds the earlier session's "done"
    while True:
        done = dones() > before
        # the trainer's checkpoints, then kept weights that have no score yet (e.g. a step whose scoring failed)
        paths = sorted(glob.glob(os.path.join(run, "ckpt", "step_*"))) + sorted(glob.glob(os.path.join(run, "scored", "step_*")))
        last = max(paths, key=lambda q: int(q.rsplit("_", 1)[1]), default=None)  # the run's last checkpoint
        for path in paths:
            step = int(path.rsplit("_", 1)[1])
            final = done and path == last  # scored whatever its step
            if (step % every and not final) or step in seen:
                continue
            seen.add(step)
            started = time.time()
            marker = os.path.join(run, "evaluating.json")  # tells the dashboard why training just slowed down
            with open(marker, "w") as f:
                json.dump(dict(step=step, started=round(started, 2)), f)
            try:
                try:  # the trainer keeps only its last few checkpoints; hard links keep every scored one's weights
                    kept = os.path.join(run, "scored", os.path.basename(path))  # for evaluations added later
                    os.makedirs(kept, exist_ok=True)
                    for f in ["model.safetensors", "meta.json"]:
                        src, dst = os.path.join(path, f), os.path.join(kept, f)
                        if os.path.exists(dst) and not os.path.samefile(src, dst):  # a copy from another branch
                            os.remove(dst)
                        if not os.path.exists(dst):
                            os.link(src, dst)
                except FileNotFoundError as e:  # rotated away before we got to it: nothing left to score
                    print(f"step {step}: checkpoint gone before it was read ({e})", flush=True)
                    continue
                try:
                    model, meta = load(model, kept)
                except Exception as e:  # anything else is a real failure: say so, and try this step again next poll
                    print(f"step {step}: FAILED to load ({type(e).__name__}: {e}); retrying", flush=True)
                    seen.discard(step)
                    model = None
                    continue
                print(f"== step {step}", flush=True)
                record(run, meta, core(model, tokenizer(model), MAX_LEN, bundle, args.max_per_task, args.budget),
                       args.max_per_task, started)
            finally:
                os.remove(marker)
        if done:
            return
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="run dir, checkpoint dir, or hf:NAME (e.g. hf:openai-community/gpt2) to validate the harness")
    ap.add_argument("--max-per-task", type=int, default=-1, help="fast proxy: first N examples per task")
    ap.add_argument("--budget", type=int, default=16384, help="tokens per packed forward pass")
    ap.add_argument("--tasks", default="", help="comma-separated task labels to run (default: all 22)")
    ap.add_argument("--watch", type=int, default=0, metavar="STEPS",
                    help="with a run dir: score every checkpoint at a multiple of STEPS while the run trains")
    ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "/root/data"))
    args = ap.parse_args()

    bundle = f"{args.data}/eval_bundle"
    if not os.path.exists(bundle):
        zpath = f"{args.data}/eval_bundle.zip"
        urllib.request.urlretrieve(BUNDLE_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(args.data)
    if args.watch:
        return watch(args.ckpt, args.watch, bundle, args)
    run = None
    if args.ckpt.startswith("hf:"):
        from tokenizers.processors import TemplateProcessing

        name = args.ckpt[3:]
        model, tok, max_len = HF(name), Tokenizer.from_pretrained(name), 1024
        tok.post_processor = TemplateProcessing(single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 50256)])
        out_dir = f"runs/hf-{name.split('/')[-1]}"
        os.makedirs(out_dir, exist_ok=True)
    else:  # a run directory (uses ckpt/LATEST) or one checkpoint directory
        path = args.ckpt
        if os.path.exists(os.path.join(path, "ckpt", "LATEST")):
            path = os.path.join(path, "ckpt", open(os.path.join(path, "ckpt", "LATEST")).read().strip())
        model, meta = load(None, path)
        tok, max_len, out_dir = tokenizer(model), MAX_LEN, path
        parent = os.path.dirname(os.path.abspath(path))
        run = os.path.dirname(parent) if os.path.basename(parent) in ("ckpt", "scored") else None

    started, only = time.time(), [t for t in args.tasks.split(",") if t]
    scores = core(model, tok, max_len, bundle, args.max_per_task, args.budget, only)
    if only:  # a subset of the tasks isn't CORE: printed only
        return
    out = os.path.join(out_dir, f"core{'' if args.max_per_task < 0 else f'_{args.max_per_task}'}.json")
    json.dump(scores, open(out, "w"), indent=1)
    if run:
        record(run, meta, scores, args.max_per_task, started)


if __name__ == "__main__":
    main()
