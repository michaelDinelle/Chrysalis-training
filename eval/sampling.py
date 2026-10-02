"""Sampler quality on open-ended continuation: each sampler setting continues the same held-out passages (Wikipedia
paragraphs from SQuAD, stories and news from CoQA, via the CORE eval bundle) and is compared with the human
continuation on what degrades base-model text. Runs where the model runs (CUDA, a Mac, a CPU).

  python eval/sampling.py checkpoints/chrysalis-1/step_0003250 [--prompts 64] [--tokens 128]

- nll: the model's mean negative log-likelihood of the continuation's tokens (under its unfiltered distribution).
  Human text sets the target (Holtzman et al. 2020, "The Curious Case of Neural Text Degeneration"): far below it is
  bland and repetitive, far above it is incoherent.
- seq-rep-4: share of a continuation's 4-grams that already occurred in it (Welleck et al. 2019).
- diversity: the product over n = 2..4 of (1 - rep-n) (Su et al. 2022, "A Contrastive Framework for Neural Text
  Generation").
- loops: share of continuations whose last 64 tokens have seq-rep-4 above 0.5.
- stuck: Hewitt et al.'s forced-loop test (2022, "Truncation Sampling as Language Model Desmoothing"): the prompt's
  last 3 tokens repeated 5 more times, then 64 tokens; the share whose mean NLL is below 1, i.e. still looping. (GPT-2
  Small, at equal MAUVE: 54% with top-p, 37% with eta.)
- distinct-4: unique 4-grams over all 4-grams across every continuation (Li et al. 2016).
MAUVE (Pillutla et al. 2021) needs GPT-2 Large's features; it isn't run here.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from chrysalis.generate import PRESETS, Sampling, generate, load, tokenizer, warm  # noqa: E402
from chrysalis.model import Seq  # noqa: E402

BUNDLE = "eval_bundle/eval_data/reading_comprehension"


def passages(data, tok, n, prompt_len=48, ref_len=128):
    """n (prompt, human continuation) pairs, alternating Wikipedia and stories, each at least prompt_len + ref_len
    tokens long; the same ones every run."""
    wiki, stories = [], []
    for line in open(os.path.join(data, BUNDLE, "squad.jsonl")):
        p = json.loads(line)["context"].split("Context:", 1)[1].split("\nQuestion:", 1)[0].strip()
        if p not in wiki:
            wiki.append(p)
    for line in open(os.path.join(data, BUNDLE, "coqa.jsonl")):
        p = json.loads(line)["context"].split("Question:", 1)[0].split("Story:", 1)[-1].strip()
        if p not in stories:
            stories.append(p)
    out, seen = [], set()
    for a, b in zip(wiki, stories):
        for p in (a, b):
            ids = tok.encode(p).ids[1:]  # without <|bos|>; generate() adds it back
            prompt = tok.decode(ids[:prompt_len])
            if len(ids) >= prompt_len + ref_len and prompt not in seen:  # CoQA repeats stories with small edits
                seen.add(prompt)
                out.append((prompt, ids[prompt_len:prompt_len + ref_len]))
        if len(out) >= n:
            return out[:n]
    return out


def seq_rep(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def distinct(seqs, n=4):
    grams = [tuple(s[i:i + n]) for s in seqs for i in range(len(s) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def score(seqs, nll):
    return dict(nll=nll, seq_rep_4=sum(seq_rep(s) for s in seqs) / len(seqs),
                diversity=sum((1 - seq_rep(s, 2)) * (1 - seq_rep(s, 3)) * (1 - seq_rep(s, 4)) for s in seqs) / len(seqs),
                loops=sum(seq_rep(s[-64:]) > 0.5 for s in seqs) / len(seqs), distinct_4=distinct(seqs))


def run(model, tok, prompts, s):
    """Each prompt's continuation (token ids) and each continuation's NLLs under the model."""
    outs, nlls = [], []
    for i, prompt in enumerate(prompts):
        s.seed = i  # the same draws for every setting that shares a chain
        steps = [st for st in generate(model, tok, prompt, s) if st.finish != "stop" or st.text]
        outs.append([st.token for st in steps])
        nlls.append([-math.log(max(st.prob, 1e-30)) for st in steps])
    return outs, nlls


def human_nll(model, tok, pairs):
    """The model's mean NLL of the human continuations, given their prompts."""
    dev = next(model.parameters()).device
    total, n = 0.0, 0
    for prompt, ref in pairs:
        ids = torch.tensor(tok.encode(prompt).ids + ref, device=dev)
        cu = torch.tensor([0, len(ids)], device=dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(ids, Seq(cu.int(), cu, torch.arange(len(ids), device=dev), len(ids))).float()
        lp = logits[-len(ref) - 1:-1].log_softmax(-1).gather(1, ids[-len(ref):, None])
        total, n = total - lp.sum().item(), n + len(ref)
    return total / n


def forced_loop(tok, prompt):
    """The prompt with its last 3 tokens repeated 5 more times."""
    ids = tok.encode(prompt).ids[1:]
    return tok.decode(ids + ids[-3:] * 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--data", default=os.environ.get("CHRYSALIS_DATA", "data"))
    args = ap.parse_args()
    model, meta = load(args.ckpt)
    tok = tokenizer()
    warm(model, tok)
    pairs = passages(args.data, tok, args.prompts, ref_len=args.tokens)
    prompts = [p for p, _ in pairs]
    print(f"step {meta['step']}: {len(pairs)} passages, {args.tokens} tokens each")
    show = lambda name, r, extra="": print(f"{name:44s}", "  ".join(  # noqa: E731
        f"{k} {v:.3f}" for k, v in r.items()), extra, flush=True)
    show("human continuation", score([ref for _, ref in pairs], human_nll(model, tok, pairs)))
    for name, kw in SETTINGS:
        t0 = time.time()
        s = Sampling(**{**NEUTRAL, **kw}, max_tokens=args.tokens, stop_loops=False)
        outs, nlls = run(model, tok, prompts, s)
        r = score(outs, sum(map(sum, nlls)) / sum(map(len, nlls)))
        s.max_tokens = 64
        nlls = run(model, tok, [forced_loop(tok, p) for p in prompts], s)[1]
        r["stuck"] = sum(sum(x) / max(1, len(x)) < 1 for x in nlls) / len(nlls)
        show(name, r, f"({time.time() - t0:.0f}s)")


SETTINGS = [  # (label, Sampling fields), on top of NEUTRAL: temperature 1 and every filter off unless given
    ("greedy", dict(temperature=0.0)),
    ("pure sampling", {}),
    ("temperature 0.8, top-p 0.95, top-k 50", dict(temperature=0.8, top_p=0.95, top_k=50)),
    ("top-p 0.9", dict(top_p=0.9)),
    ("top-p 0.95", dict(top_p=0.95)),
    ("top-p 0.97", dict(top_p=0.97)),
    ("faithful: top-p 0.98", PRESETS["faithful"]),
    ("min-p 0.1", dict(min_p=0.1)),
    ("eta 0.0003", dict(eta=0.0003)),
    ("eta 0.0006", dict(eta=0.0006)),
    ("eta 0.002", dict(eta=0.002)),
    ("top-n-sigma 1", dict(top_n_sigma=1.0)),
    ("top-p 0.95, DRY 0.8", dict(top_p=0.95, dry_multiplier=0.8)),
    ("top-p 0.98, DRY 0.8", dict(top_p=0.98, dry_multiplier=0.8)),
    ("temperature 1.2, top-p 0.98, DRY 0.8", dict(temperature=1.2, top_p=0.98, dry_multiplier=0.8)),
    ("temperature 1.5, top-n-sigma 1, DRY 0.8", dict(temperature=1.5, top_n_sigma=1.0, dry_multiplier=0.8)),
    ("temperature 1.5, top-n-sigma 1.5, DRY 0.8", dict(temperature=1.5, top_n_sigma=1.5, dry_multiplier=0.8)),
    ("creative: temperature 1.5, top-n-sigma 2, DRY 0.8", PRESETS["creative"]),
]
NEUTRAL = dict(temperature=1.0, top_p=1.0)

if __name__ == "__main__":
    main()
