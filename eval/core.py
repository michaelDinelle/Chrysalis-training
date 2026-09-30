"""CORE: the DCLM paper's 22-task suite, scored with the same protocol as nanochat's leaderboard so the numbers
compare directly (prompt templates, few-shot sampling seeds, answer spans, random-baseline centering).
Runs on the GPU box.

  python eval/core.py runs/a-chrysalis [--ema] [--max-per-task 500]    # a run dir (its latest checkpoint) or a checkpoint dir

Many examples are packed into one forward pass as separate documents; tests/test_model.py proves packed
documents can't see each other, so this matches one-example-at-a-time scoring.
"""
import argparse
import csv
import json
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
from chrysalis.model import Config, Model, Seq  # noqa: E402

BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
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
def forward_packed(model, seqs):
    """Per-token loss and argmax for each sequence, all sequences in one packed forward pass."""
    lens = [len(s) for s in seqs]
    cu = torch.tensor([0] + lens, device="cuda").cumsum(0)
    idx = torch.tensor([t for s in seqs for t in s], device="cuda")
    pos = torch.cat([torch.arange(n, device="cuda") for n in lens])
    seq = Seq(cu.int(), cu, pos, max(lens))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(idx, seq)
    losses = F.cross_entropy(logits[:-1], idx[1:], reduction="none")  # entry i predicts token i + 1
    preds = logits.argmax(-1)
    return losses, preds, idx, cu.tolist()


def evaluate_task(model, tok, data, kind, shots_n, delim, budget, max_len):
    """(accuracy, answer loss): answer loss is the mean per-token loss on the correct continuation. Accuracy sits at
    chance for small models; answer loss moves smoothly from the start and predicts accuracy at scale (OLMo's
    model ladders), so it gives a benchmark signal at speed-run scale."""
    correct, answer_loss, pending = 0, 0.0, []  # pending: (gold, kind, seq offsets, spans)

    def flush():
        nonlocal correct, answer_loss, pending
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
                    answer_loss += loss
                else:
                    scores.append(loss)
                k += 1
            if kind == "language_modeling":
                correct += int(scores[0])
            else:
                correct += int(scores.index(min(scores)) == gold)
                answer_loss += scores[gold]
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
    return correct / len(data), answer_loss / len(data)


class HF(torch.nn.Module):
    """A Hugging Face causal LM behind our packed interface. Used to validate this harness: GPT-2 must reproduce
    the reference CORE numbers in the eval bundle (nanochat's code: gpt2 0.1139, gpt2-xl 0.2565)."""

    def __init__(self, name):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.m = AutoModelForCausalLM.from_pretrained(name).cuda().eval()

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="run dir, checkpoint dir, or hf:NAME (e.g. hf:openai-community/gpt2) to validate the harness")
    ap.add_argument("--ema", action="store_true", help="score the decay-phase EMA weights")
    ap.add_argument("--max-per-task", type=int, default=-1, help="fast proxy: first N examples per task")
    ap.add_argument("--budget", type=int, default=16384, help="tokens per packed forward pass")
    ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "/root/data"))
    args = ap.parse_args()

    bundle = f"{args.data}/eval_bundle"
    if not os.path.exists(bundle):
        zpath = f"{args.data}/eval_bundle.zip"
        urllib.request.urlretrieve(BUNDLE_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(args.data)
    if args.ckpt.startswith("hf:"):
        from tokenizers.processors import TemplateProcessing

        name = args.ckpt[3:]
        model, tok, max_len = HF(name), Tokenizer.from_pretrained(name), 1024
        tok.post_processor = TemplateProcessing(single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 50256)])
        out_dir = f"runs/hf-{name.split('/')[-1]}"
        os.makedirs(out_dir, exist_ok=True)
    else:  # a run directory (uses ckpt/LATEST) or one checkpoint directory
        from safetensors.torch import load_file

        path = args.ckpt
        if os.path.exists(os.path.join(path, "ckpt", "LATEST")):
            path = os.path.join(path, "ckpt", open(os.path.join(path, "ckpt", "LATEST")).read().strip())
        meta = json.load(open(os.path.join(path, "meta.json")))
        cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()}
        model = Model(Config(**cfg)).cuda().eval()
        model.load_state_dict(load_file(os.path.join(path, "ema.safetensors" if args.ema else "model.safetensors"), device="cuda"))
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tok, max_len, out_dir = Tokenizer.from_file(f"{repo}/tokenizer/tokenizer.json"), MAX_LEN, path

    tasks = yaml.safe_load(open(f"{bundle}/core.yaml"))["icl_tasks"]
    baselines = {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(open(f"{bundle}/eval_meta_data.csv"))}
    results, centered, answer = {}, {}, {}
    for t in tasks:
        t0 = time.time()
        data = [json.loads(line) for line in open(f"{bundle}/eval_data/{t['dataset_uri']}")]
        random.Random(1337).shuffle(data)
        if args.max_per_task > 0:
            data = data[: args.max_per_task]
        acc, answer[t["label"]] = evaluate_task(model, tok, data, t["icl_task_type"], t["num_fewshot"][0],
                            t.get("continuation_delimiter", " "), args.budget, max_len)
        rb = baselines[t["label"]] / 100
        results[t["label"]], centered[t["label"]] = acc, (acc - rb) / (1 - rb)
        print(f"{t['label']:<35} acc {acc:.4f}  centered {centered[t['label']]:+.4f}  answer loss {answer[t['label']]:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    core = sum(centered.values()) / len(centered)
    answer_mean = sum(answer.values()) / len(answer)
    print(f"CORE {core:.4f}")
    print(f"ANSWER_LOSS {answer_mean:.4f}")
    out = os.path.join(out_dir, f"core{'_ema' if args.ema else ''}"
                       f"{'' if args.max_per_task < 0 else f'_{args.max_per_task}'}.json")
    json.dump(dict(core=core, answer_loss=answer_mean, results=results, centered=centered, answer=answer),
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
