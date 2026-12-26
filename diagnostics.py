"""Diagnostic suite adapted from c7a5620, evaluated on independent complete CUDA prompts."""
import csv
import json
import math
import random
import sys
import time
import yaml
from jinja2 import Template

from score import Pack, forward_packed, load, load_tokenizer, TOKENIZER, BUDGET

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
    pack, pending, out = Pack(False), [], []

    def flush():
        loss, hit = forward_packed(model, pack, track_hits=track_hits)
        assert len(loss) == len(hit) == len(pack.sizes) == sum(pending)
        values = iter(zip(loss, hit, pack.sizes))
        out.extend([[next(values) for _ in range(n)] for n in pending])

    for toks, spans in units:
        for t, (s, e) in zip(toks, spans, strict=True):
            assert 1 <= s <= e <= len(t)
            b = pack.doc(t, 0, -1)
            pack.rows += range(b + s - 1, b + e - 1)
            pack.targets += t[s:e]
            pack.sizes.append(e - s)
        pending.append(len(toks))
        if pack.size >= BUDGET:
            flush()
            pack, pending = Pack(False), []
    if pending:
        flush()
    return out


def _core_task(model, tok, data, t, n):
    k, kind, delim = t["num_fewshot"][0], t["icl_task_type"], t.get("continuation_delimiter", " ")
    taken = set(random.Random(1234).sample(range(len(data)), k)) if k else set()
    shots = [data[j] for j in sorted(taken)]
    items = [d for j, d in enumerate(data) if j not in taken][:n]
    res = _score(model, (build(d, kind, delim, shots, tok) for d in items))
    assert len(res) == len(items)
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


def score(path):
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
        print(len(answer), t["label"], round(time.monotonic()-start, 1), file=sys.stderr, flush=True)
    assert len(answer) == 22
    bench = {"CORE": sum(centered) / len(centered), "CORE answer loss": sum(answer) / len(answer)}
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
    start = time.monotonic()
    print(json.dumps(score("final"), allow_nan=False))
