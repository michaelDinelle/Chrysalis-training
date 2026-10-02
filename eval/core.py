"""CORE: the DCLM paper's 22-task suite, scored with the same protocol as nanochat's leaderboard so the numbers
compare directly (prompt templates, few-shot sampling seeds, answer spans, random-baseline centering).
Runs on the GPU box.

  python eval/core.py runs/a-chrysalis [--ema] [--max-per-task 500]    # a run dir (its latest checkpoint) or a checkpoint dir
  python eval/core.py runs/a-chrysalis --watch 1000 --max-per-task 500  # next to train.py: every 1000 steps as it trains

Scores of checkpoints inside a run land in RUN/evals.jsonl, which the dashboard (monitor/) charts over training. The
watcher also keeps the weights of every checkpoint it scores in RUN/scored/step_N/ (hard links, 2.5 GB each for the
635M model), since the trainer deletes all but its last few checkpoints.
Many examples are packed into one forward pass as separate documents; tests/test_model.py proves packed
documents can't see each other, so this matches one-example-at-a-time scoring.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
import urllib.request
import zipfile

import torch
import torch.nn.functional as F
import yaml
from jinja2 import Template
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chrysalis.generate import device  # noqa: E402
from chrysalis.model import Config, Model, MoE, Seq  # noqa: E402

DEVICE = device()  # CUDA on the GPU box; on a Mac the model's PyTorch paths on MPS (same scores, slower)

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


@torch.no_grad()
def forward_packed(model, seqs, chunk=1024):
    """Per-token loss and argmax for each sequence, all sequences in one packed forward pass. Our model's LM head runs
    over `chunk` tokens at a time, so the [tokens, vocab] logits never exist at once and the evaluation fits on the
    GPU next to a training run."""
    lens = [len(s) for s in seqs]
    cu = torch.tensor([0] + lens, device=DEVICE).cumsum(0)
    idx = torch.tensor([t for s in seqs for t in s], device=DEVICE)
    pos = torch.cat([torch.arange(n, device=DEVICE) for n in lens])
    seq = Seq(cu.int(), cu, pos, max(lens))
    head = getattr(model, "logits", None)  # None for the HF wrapper, which returns logits directly
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        h = model.trunk(idx, seq) if head else model(idx, seq)
    losses, preds = [], []
    for a in range(0, len(idx), chunk):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = head(h[a:a + chunk]) if head else h[a:a + chunk]
        t = idx[a + 1:a + chunk + 1]  # entry i predicts token i + 1
        losses.append(F.cross_entropy(logits[:len(t)], t, reduction="none"))
        preds.append(logits.argmax(-1))
    return torch.cat(losses), torch.cat(preds), idx, cu.tolist()


def evaluate_task(model, tok, data, kind, shots_n, delim, budget, max_len):
    """(accuracy, answer loss): answer loss is the mean per-token loss on the correct continuation. Accuracy sits at
    chance for small models; answer loss moves smoothly from the start and predicts accuracy at scale (OLMo's
    model ladders), so it gives a benchmark signal at speed-run scale."""
    correct, answer_loss, scored, pending = 0, 0.0, 0, []  # pending: (gold, kind, seq offsets, spans)

    def flush():
        nonlocal correct, answer_loss, scored, pending
        seqs = [s for p in pending for s in p[2]]
        losses, preds, idx, cu = forward_packed(model, seqs)
        k = 0
        for gold, _, toks, spans in pending:
            scores = []
            for (s, e) in spans:
                base = cu[k]
                loss = losses[base + s - 1: base + e - 1].mean().item()
                if kind == "language_modeling":
                    scores.append(torch.equal(preds[base + s - 1: base + e - 1], idx[base + s: base + e]))
                    answer_loss, scored = answer_loss + loss, scored + 1
                else:
                    scores.append(loss)
                k += 1
            if kind == "language_modeling":
                correct += int(scores[0])
            else:  # a choice that is a token prefix of another has no answer tokens and scores NaN, as in nanochat
                correct += int(scores.index(min(scores)) == gold)
                if math.isfinite(scores[gold]):  # (3 of PIQA's 1,838 examples); answer loss leaves those out
                    answer_loss, scored = answer_loss + scores[gold], scored + 1
        pending = []

    total = 0
    for i, item in enumerate(data):
        shots = []
        if shots_n > 0:
            rng = random.Random(1234 + i)
            shots = [data[j] for j in rng.sample([j for j in range(len(data)) if j != i], shots_n)]
        toks, spans = build(item, kind, delim, shots, tok, max_len)
        pending.append((item.get("gold"), kind, toks, spans))
        total += sum(len(t) for t in toks)
        if total >= budget:
            flush()
            total = 0
    if pending:
        flush()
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
    results, centered, answer = {}, {}, {}
    for t in tasks:
        t0 = time.time()
        data = [json.loads(line) for line in open(f"{bundle}/eval_data/{t['dataset_uri']}")]
        random.Random(1337).shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]
        acc, answer[t["label"]] = evaluate_task(model, tok, data, t["icl_task_type"], t["num_fewshot"][0],
                                                t.get("continuation_delimiter", " "), budget, max_len)
        rb = baselines[t["label"]] / 100
        results[t["label"]], centered[t["label"]] = acc, (acc - rb) / (1 - rb)
        print(f"{t['label']:<35} acc {acc:.4f}  centered {centered[t['label']]:+.4f}  answer loss {answer[t['label']]:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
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


def load(model, path, ema=False):
    """A checkpoint's weights, in `model` if it has the checkpoint's architecture, else in a model built from the
    checkpoint's config (a run can change shape mid-way: depth growth). Returns (model, meta)."""
    from safetensors.torch import load_file

    meta = json.load(open(os.path.join(path, "meta.json")))
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()})
    model = None  # free the previous checkpoint's model before building this one
    # built and loaded on the CPU, so the device only ever holds what scoring reads: the MoE experts' bf16 copies, not
    # their fp32 weights (the scorer shares the GPU with a trainer)
    model = Model(cfg).eval()
    model.load_state_dict(load_file(os.path.join(path, "ema.safetensors" if ema else "model.safetensors")))
    for m in model.modules():
        if isinstance(m, MoE):
            m.drop_masters()
    return model.to(DEVICE), meta


def record(run, meta, scores, per_task, started):
    """Appends one evaluation to RUN/evals.jsonl, which the dashboard (monitor/) charts over training. `started` and
    `time` bracket the evaluation, so the dashboard can tell its GPU sharing apart from a real throughput problem."""
    rec = dict(step=meta["step"], tokens=meta["tokens_seen"], started=round(started, 2), time=round(time.time(), 2),
               examples_per_task=per_task,
               bench={"CORE": scores["core"], "CORE answer loss": scores["answer_loss"]}, tasks=scores["centered"])
    with open(os.path.join(run, "evals.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def watch(run, every, tok, bundle, args):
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
                    for f in ["model.safetensors", "meta.json"] + (["ema.safetensors"] if args.ema else []):
                        src, dst = os.path.join(path, f), os.path.join(kept, f)
                        if os.path.exists(dst) and not os.path.samefile(src, dst):  # a copy from another branch
                            os.remove(dst)
                        if not os.path.exists(dst):
                            os.link(src, dst)
                except FileNotFoundError as e:  # rotated away before we got to it: nothing left to score
                    print(f"step {step}: checkpoint gone before it was read ({e})", flush=True)
                    continue
                try:
                    model, meta = load(model, kept, args.ema)
                except Exception as e:  # anything else is a real failure: say so, and try this step again next poll
                    print(f"step {step}: FAILED to load ({type(e).__name__}: {e}); retrying", flush=True)
                    seen.discard(step)
                    model = None
                    continue
                print(f"== step {step}", flush=True)
                record(run, meta, core(model, tok, MAX_LEN, bundle, args.max_per_task, args.budget), args.max_per_task, started)
            finally:
                os.remove(marker)
        if done:
            return
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="run dir, checkpoint dir, or hf:NAME (e.g. hf:openai-community/gpt2) to validate the harness")
    ap.add_argument("--ema", action="store_true", help="score the decay-phase EMA weights")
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
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.watch:
        return watch(args.ckpt, args.watch, Tokenizer.from_file(f"{repo}/tokenizer/tokenizer.json"), bundle, args)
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
        model, meta = load(None, path, args.ema)
        tok, max_len, out_dir = Tokenizer.from_file(f"{repo}/tokenizer/tokenizer.json"), MAX_LEN, path
        parent = os.path.dirname(os.path.abspath(path))
        run = os.path.dirname(parent) if os.path.basename(parent) in ("ckpt", "scored") else None

    started, only = time.time(), [t for t in args.tasks.split(",") if t]
    scores = core(model, tok, max_len, bundle, args.max_per_task, args.budget, only)
    if only:  # a subset of the tasks isn't CORE: printed only
        return
    out = os.path.join(out_dir, f"core{'_ema' if args.ema else ''}"
                       f"{'' if args.max_per_task < 0 else f'_{args.max_per_task}'}.json")
    json.dump(scores, open(out, "w"), indent=1)
    if run and not args.ema:
        record(run, meta, scores, args.max_per_task, started)


if __name__ == "__main__":
    main()
