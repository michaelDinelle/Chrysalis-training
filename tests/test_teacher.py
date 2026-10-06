"""Teacher checks (prep/teacher.py). GPU box: python tests/test_teacher.py"""
import codecs
import itertools
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prep"))
import data  # noqa: E402
import teacher  # noqa: E402
from chrysalis.data import BOS, META_CLOSE, META_OPEN, PAD, Packed, _byte_decoder  # noqa: E402
from chrysalis.model import soft_targets  # noqa: E402
from chrysalis.tok import load  # noqa: E402

REPO = "Qwen/Qwen3-0.6B-Base"
KD_REPO, WIDTH = "Qwen/Qwen3-0.6B", 512  # the kd teacher; short rows, so documents continue across them
TEXTS = ["In 2024 the museum had 1234567 visitors, up 12.5% from 987654 in 1999.\n",
         "Done.\nNext:\n\n- item one;\n- item two).\n\tTabbed, then <|endoftext|> written out.\n",
         "Café vs café (decomposed), naïve, 東京タワー \U0001F5FC,  no-break.\n",
         "def f(x):\n    return x ** 2  # square\n\nprint(f(12345), [1, 22, 333])\n",
         "Markers written out are text: <|bos|>, <|eos|> and <|reserved_0|> end nothing.\n"]


def kd_pack(ours, root):
    """Rows laid out by prep/selection.py's own pieces and best_fit (half the documents with metadata, <|pad|> tails),
    from TEXTS (digit runs, punctuation before newlines, a decomposed accent, CJK, an emoji, code, special tokens' names
    written out, which both tokenizers read as text) and real documents, several longer than a row:
    root/c6/test/tok.bin. Returns (rows, texts)."""
    import selection

    texts = TEXTS + [t for t, _ in itertools.islice(data.read_docs("climbmix"), 16)]
    ps = [p for i, meta in enumerate((True, False))
          for p in selection.pieces(ours, texts[i::2], ["https://example.com/x"] * len(texts[i::2]), "test", WIDTH, meta)]
    rows = np.stack([np.pad(np.concatenate([ps[i] for i in b]), (0, WIDTH - sum(len(ps[i]) for i in b)),
                            constant_values=PAD) for b in selection.best_fit([len(p) for p in ps], WIDTH)])
    os.makedirs(f"{root}/c6/test", exist_ok=True)
    rows.tofile(f"{root}/c6/test/tok.bin")
    return rows, texts


def slow_layout(rows, ours, tok, eot):
    """kd_layout worked out position by position, the slow way: our tokens spelled one at a time, each segment's text
    tokenized again by the teacher, its tokens spelled one at a time, boundaries compared as byte offsets in dicts, and a
    second-rule target's candidates found by scanning the whole teacher vocabulary for its prefix, each candidate
    tokenized again by ours. Returns (the teacher's sequences; {(row, position): (sequence, its row that predicts)} for
    the first rule; {(row, position): (sequence, row, {candidate: our token after the prefix})} for the second; the
    segments' texts)."""
    dec = _byte_decoder()
    spell = lambda s: bytes(dec[c] for c in s)  # noqa: E731
    added = {i: a.content.encode() for i, a in tok.get_added_tokens_decoder().items()}
    vocab = {i: spell(s) for s, i in tok.get_vocab(with_added_tokens=False).items()}
    split, cands = {}, {}  # teacher id -> {byte offset: our token} of its bytes tokenized alone; prefix -> candidates

    def ours_at(v):
        if v not in split:
            try:
                ids = ours.encode(vocab[v].decode(), add_special_tokens=False).ids
            except UnicodeDecodeError:  # part of a character: our BPE on its bytes, as kd_tables
                ids = [x for t in ours.hf.model.tokenize(tok.id_to_token(v)) for x in
                       ours.flat[ours.off[t.id]: ours.off[t.id + 1]].tolist()]
            split[v], x = {}, 0
            for i in ids:
                split[v][x] = i
                x += len(spell(ours.id_to_token(i)))
        return split[v]

    def candidates(prefix):
        if prefix not in cands:
            cands[prefix] = {v: ours_at(v)[len(prefix)] for v, b in vocab.items()
                             if b.startswith(prefix) and len(prefix) in ours_at(v)}
        return cands[prefix]

    seqs, where, where2, texts = [], {}, {}, []
    for r, ids in enumerate(rows.tolist()):
        starts = sorted({0} | {p for p in range(len(ids) - 1) if ids[p] == BOS})
        for s, e in zip(starts, starts[1:] + [len(ids)]):
            doc = int(ids[s] == BOS)
            d0 = ids.index(META_CLOSE, s) + 1 if s + doc < e and ids[s + doc] == META_OPEN else s + doc
            d1 = d0
            while d1 < e and ids[d1] not in (PAD, BOS):
                d1 += 1
            spans, b = [], b""
            for t in ids[d0:d1]:
                tb = b"" if t < 16 else spell(ours.id_to_token(t))
                spans.append((len(b), len(b) + len(tb)))
                b += tb
            k0 = 0
            while k0 < len(b) and b[k0] >> 6 == 2:
                k0 += 1
            text, used = codecs.utf_8_decode(b[k0:], "strict", False)
            if not text:
                continue
            t_ids, owner, x = tok.encode(text, add_special_tokens=False).ids, {}, k0
            for j, t in enumerate(t_ids):
                n = len(added[t] if t in added else vocab[t])
                owner.update({y: (j, x, x + n) for y in range(x, x + n)})  # each byte's teacher token
                x += n
            for i, (a0, a1) in enumerate(spans):
                if a1 > a0 and a0 in owner and a1 <= owner[a0][2] and owner[a0][0] + doc >= 1:
                    j, c0, _ = owner[a0]
                    if c0 == a0:
                        where[r, d0 + i - 1] = (len(seqs), j - 1 + doc)
                    elif candidates(b[c0:a0]):
                        where2[r, d0 + i - 1] = (len(seqs), j - 1 + doc, candidates(b[c0:a0]))
            if k0 + used == len(b) and d1 < len(ids) and ids[d1] == BOS:
                where[r, d1 - 1] = (len(seqs), len(t_ids) - 1 + doc)
            seqs.append(([eot] if doc else []) + t_ids)
            texts.append(text)
    return seqs, where, where2, texts


def test_kd_layout():
    """kd_layout on the synthetic pack vs slow_layout: the same teacher sequences; the same first-rule positions, each
    read at the same teacher row; the same second-rule positions, rows and candidates with the same tokens of ours; and
    each segment's text, rebuilt from our tokens, a piece of its document. Also how often the teacher's realized token,
    mapped as its samples are, is our realized next token (the rest: the mapping's approximation, e.g. a word our BPE
    splits differently than the teacher's token alone)."""
    model, ours = teacher.Qwen3(KD_REPO), load(os.path.join(teacher.ROOT, "tokenizer/chrysalis6"))
    tables = teacher.kd_tables(model, ours)
    rows, texts = kd_pack(ours, tempfile.mkdtemp())
    seqs, at, rr, pp, (at2, rr2, pp2, cand, cmap, off) = teacher.kd_layout(rows, tables, model.eot)
    slow, where, where2, seg_texts = slow_layout(rows, ours, tables["tok"], model.eot)
    base = np.cumsum([0] + [len(s) for s in seqs])
    seg, seg2 = np.searchsorted(base, at, "right") - 1, np.searchsorted(base, at2, "right") - 1
    assert seqs == slow and {(r, p): (s, a - base[s]) for r, p, s, a in zip(rr, pp, seg, at)} == where
    assert {(r, p): (s, a - base[s], dict(zip(cand[off[i]:off[i + 1]].tolist(), cmap[off[i]:off[i + 1]].tolist())))
            for i, (r, p, s, a) in enumerate(zip(rr2, pp2, seg2, at2))} == where2
    assert all(any(x in t for t in texts) for x in seg_texts)
    nxt = lambda s, a: [seqs[i][j + 1] if j + 1 < len(seqs[i]) else model.eot for i, j in zip(s, a - base[s])]  # noqa: E731
    same = (tables["first"][nxt(seg, at)] == rows[rr, pp + 1]).mean()
    same2 = np.mean([dict(zip(cand[off[i]:off[i + 1]].tolist(), cmap[off[i]:off[i + 1]].tolist())).get(u) == y
                     for i, (u, y) in enumerate(zip(nxt(seg2, at2), rows[rr2, pp2 + 1]))])
    meta = (np.cumsum(rows == META_OPEN, 1) - np.cumsum(rows == META_CLOSE, 1) > 0) | (rows == META_CLOSE)
    targets = int((~meta & (rows != PAD))[:, 1:].sum())
    assert same > 0.95 and same2 > 0.85, (same, same2)
    assert not ((tables["after"] > BOS) & (tables["after"] < 16)).any()  # ids 1-15 mark structure: never a sample
    print(f"ok  kd_layout vs a slow re-tokenizing reference ({len(rows)} rows of {WIDTH}, {len(seqs)} segments, {targets:,} "
          f"targets): the same teacher sequences, the same {len(at):,} first-rule positions ({len(at) / targets:.1%}) and "
          f"{len(at2):,} second-rule positions ({len(at2) / targets:.1%}) with the same candidates ({len(cand) / len(at2):.0f} "
          f"each on average); the teacher's realized token maps to our realized next token at {same:.1%} and {same2:.1%}")


def test_kd_coverage():
    """kd_layout on real rows at the run's width, from six sources' documents packed as prep/selection.py packs them: the
    share of targets that take samples by the first rule, by the second, and the rest: tokens that cross the end of the
    teacher token they start in (measured 2026-10-05, ~6% of targets, a quarter of them our 3-digit groups against
    Qwen's single digits), which neither rule maps."""
    import selection

    model, ours = teacher.Qwen3(KD_REPO), load(os.path.join(teacher.ROOT, "tokenizer/chrysalis6"))
    tables, width = teacher.kd_tables(model, ours), 4097
    docs = [d for s, n in (("climbmix", 300), ("math", 150), ("code", 100), ("finepdfs", 30), ("reason_web", 150),
                           ("finephrase_table", 120)) for d in itertools.islice(data.read_docs(s), n)]
    ps = selection.pieces(ours, [t for t, _ in docs], [u for _, u in docs], "test", width, True)
    rows = np.stack([np.pad(np.concatenate([ps[i] for i in b]), (0, width - sum(len(ps[i]) for i in b)),
                            constant_values=PAD) for b in selection.best_fit([len(p) for p in ps], width)])
    _, at, _, _, sub = teacher.kd_layout(rows, tables, model.eot)
    meta = (np.cumsum(rows == META_OPEN, 1) - np.cumsum(rows == META_CLOSE, 1) > 0) | (rows == META_CLOSE)
    targets = int((~meta & (rows != PAD))[:, 1:].sum())
    one, two = len(at) / targets, len(sub[0]) / targets
    assert one + two > 0.9, (one, two)
    print(f"ok  kd coverage on {len(rows)} real rows of {width} ({targets:,} targets, 6 sources): {one:.1%} take samples by "
          f"the first rule, {two:.1%} by the second, {1 - one - two:.1%} none")


def test_kd_slots():
    """kd_slots vs a loop that maps each draw by tokenizing the teacher token's text again with ours (<|endoftext|> and
    <|im_end|>: <|bos|>; other added tokens and unused ids: dropped) and counts the draws in order until a 13th distinct
    token: a confident teacher, a spread one, and draws of special, partial-character and unused ids."""
    model, ours = teacher.Qwen3(KD_REPO), load(os.path.join(teacher.ROOT, "tokenizer/chrysalis6"))
    tables = teacher.kd_tables(model, ours)
    tok, dec = tables["tok"], _byte_decoder()
    added = tok.get_added_tokens_decoder()

    def whole(s):  # a byte-level token string spells whole characters
        try:
            return bool(bytes(dec[c] for c in s).decode())
        except UnicodeDecodeError:
            return False

    part = [i for s, i in tok.get_vocab(with_added_tokens=False).items() if not whole(s)][:20]
    common = [i for i in map(tok.token_to_id, ("Ġthe", "ĠThe", "ing", ".Ċ", "1", "2", "Ġ1", ",", "Ġ(", ")ĊĊ")) if i]
    pool = np.array(common + part + [151643, 151644, 151645, 151667, 151700] + list(range(1000, 1200)))
    rng = np.random.default_rng(0)
    draws = np.concatenate([rng.choice(pool[:5], (40, 50), p=[0.9, 0.04, 0.03, 0.02, 0.01]),
                            rng.choice(pool, (40, 50))])
    ids, cnt = teacher.kd_slots(torch.from_numpy(tables["first"][draws]))

    def mapped(t):
        if t in (151643, 151645):
            return BOS
        if t in added or t >= 151669:
            return -1
        b = bytes(dec[c] for c in tok.id_to_token(t))
        try:
            return ours.encode(b.decode(), add_special_tokens=False).ids[0]
        except UnicodeDecodeError:  # part of a character: our BPE on its bytes, as kd_tables
            return int(ours.flat[ours.off[ours.hf.model.tokenize(tok.id_to_token(t))[0].id]])

    for row, i, c in zip(draws.tolist(), ids.tolist(), cnt.tolist()):
        counts = {}
        for s in map(mapped, row):
            if s >= 0 and s not in counts and len(counts) == 12:
                break
            if s >= 0:
                counts[s] = counts.get(s, 0) + 1
        want = list(counts.items()) + [(0, 0)] * (12 - len(counts))
        assert list(zip(i, c)) == want, (row, list(zip(i, c)), want)
    print(f"ok  kd_slots vs a re-tokenizing loop: {len(draws)} positions (confident, spread, special, partial-character "
          f"and unused ids), the same ids and counts in the same slots; {len(part)} partial-character tokens drawn")


def test_kd_sample():
    """kd_sample's two-stage draws (a block of ids by its mass, then an id in it) against the softmax they sample: 1M
    draws from one row of logits, every id expected 20+ times within 6 standard deviations of its count, the rest
    together too; and the compiled block masses against the eager softmax's."""
    model = teacher.Qwen3(KD_REPO)
    logits = torch.randn(151936, device="cuda", generator=torch.Generator("cuda").manual_seed(0)) * 3
    rows, gen = logits.expand(500, -1).contiguous(), torch.Generator("cuda").manual_seed(1)
    got = sum(torch.bincount(teacher.kd_sample(model, rows, 50, gen).flatten(), minlength=len(logits)).double()
              for _ in range(40))
    want = logits.double().softmax(0) * got.sum()
    big = want >= 20
    z = torch.cat([(got - want)[big] / want[big].sqrt(), ((got - want)[~big].sum() / want[~big].sum().sqrt())[None]])
    mass = model.blocks(rows[:8], 128)[0]
    err = (mass - logits.softmax(0).view(-1, 128).sum(1)).abs().max().item()
    assert z.abs().max() < 6 and err < 1e-6, (z.abs().max(), err)
    print(f"ok  kd_sample: {got.sum():,.0f} draws, {int(big.sum())} ids expected 20+ times and the rest pooled, all "
          f"within {z.abs().max():.1f} standard deviations; compiled block masses within {err:.0e} of the softmax's")


def test_kd_restricted():
    """kd_restricted's draws against each row's softmax restricted to its candidates and renormalized: rows restricted
    to 300 random ids, to the 20 likeliest, to the 2 least likely (a total of ~1e-13), 1M draws each, every candidate
    expected 20+ times within 6 standard deviations of its count and the rest pooled; draws never leave a row's
    candidates; a row whose candidates hold no mass in fp32 draws nothing (-1)."""
    logits = torch.randn(151936, device="cuda", generator=torch.Generator("cuda").manual_seed(0)) * 3
    rows, rank = logits.expand(4, -1).clone(), logits.argsort().cpu().numpy()
    sets = [np.random.default_rng(0).choice(len(logits), 300, replace=False), rank[-20:], rank[:2], rank[100:110]]
    rows[3, torch.as_tensor(sets[3], device="cuda")] = -1e4  # nothing left in fp32
    cand, off = np.concatenate(sets), np.concatenate([[0], np.cumsum([len(s) for s in sets])])
    seg, gen = np.repeat(np.arange(len(sets)), np.diff(off)), torch.Generator("cuda").manual_seed(1)
    got = torch.zeros(len(cand), dtype=torch.float64, device="cuda")
    for _ in range(100):  # cmap = the candidates' own indices, so a draw says which candidate it took
        m = teacher.kd_restricted(rows, rows.logsumexp(1, keepdim=True), *(torch.as_tensor(a, device="cuda") for a in
                                  (cand, np.arange(len(cand)), seg, off)), 10_000, gen)
        assert (m[3] == -1).all() and all(((m[i] >= off[i]) & (m[i] < off[i + 1])).all() for i in range(3))
        got += torch.bincount(m[:3].flatten(), minlength=len(cand)).double()
    z = []
    for i in range(3):
        want = (rows[i].double()[torch.as_tensor(sets[i], device="cuda")]).softmax(0) * 1e6
        g, big = got[off[i]:off[i + 1]], want >= 20
        z += [(g - want)[big] / want[big].sqrt()] + ([((g - want)[~big].sum() / want[~big].sum().sqrt())[None]]
                                                     if (~big).any() else [])
    z = torch.cat(z).abs().max().item()
    assert z < 6, z
    print(f"ok  kd_restricted: 1M draws per row from 300, 20 and 2 candidates (the last two holding ~1e-13 of the mass), "
          f"all within {z:.1f} standard deviations of the renormalized softmax, none outside a row's candidates; a row "
          f"with no mass in fp32 draws nothing")


def test_kd_loader():
    """The whole kd pass with the post-trained teacher on the synthetic pack, read back by chrysalis/data.Packed: samples
    exactly at kd_layout's first- and second-rule positions (so never on metadata, padding or targets that cross a
    teacher token), at most 50 draws in at most 12 slots, and the realized next token among them where the teacher saw
    it coming. Then soft_targets' weights: 1 - alpha on the target and alpha times each token's share of the draws where
    there are draws, else 1 on the target, nothing for metadata and padding; with hard = 2, row weights 4/3 below the
    median of the teacher's top share and 2/3 elsewhere."""
    model, ours = teacher.Qwen3(KD_REPO), load(os.path.join(teacher.ROOT, "tokenizer/chrysalis6"))
    tables, root = teacher.kd_tables(model, ours), tempfile.mkdtemp()
    rows, _ = kd_pack(ours, root)
    keep, data.DATA = data.DATA, root
    teacher.kd(model, "test", "tok", tables, seq_len=WIDTH - 1)
    data.DATA = keep
    _, _, rr, pp, (_, rr2, pp2, *_) = teacher.kd_layout(rows, tables, model.eot)
    b = Packed(root, [(0, "tok", {"test": 1.0})], WIDTH - 1, len(rows), device="cpu", kd=12).cpu_batch()
    y, ids, cnt = b["y"].numpy(), b["kd_ids"].numpy(), b["kd_cnt"].numpy()
    n1, n2, has = rr * (WIDTH - 1) + pp, rr2 * (WIDTH - 1) + pp2, cnt.sum(1) > 0
    assert set(np.flatnonzero(has)) <= set(n1) | set(n2) and has[n1].mean() > 0.99 and has[n2].mean() > 0.99
    assert not has[y < 0].any() and cnt.sum(1).max() <= 50 and (cnt > 0).sum(1).max() <= 12
    assert not ((ids > BOS) & (ids < 16) & (cnt > 0)).any()  # <|bos|> is the only special id a sample takes
    hit, hit2 = ((ids[n] == y[n, None]).any(1).mean() for n in (n1, n2))
    assert hit > 0.5 and hit2 > 0.5, (hit, hit2)
    (labels, w, _), (_, _, rw) = (soft_targets(b["y"], b["kd_ids"], b["kd_cnt"], 0.8, hard=h) for h in (1.0, 2.0))
    tot, take = cnt.sum(1, keepdims=True), (cnt > 0) & (y >= 0)[:, None]
    want = np.concatenate([np.where(tot > 0, 0.2, 1.0), 0.8 * cnt / np.maximum(tot, 1)], 1) * (y >= 0)[:, None]
    assert np.allclose(w.numpy(), want) and np.array_equal(labels[:, 1:].numpy(), np.where(take, ids, -1))
    conf = np.where(has & (y >= 0), cnt.max(1) / np.maximum(tot[:, 0], 1), np.nan)
    med = np.sort(conf[~np.isnan(conf)])[(np.sum(~np.isnan(conf)) - 1) // 2]  # torch.nanmedian: the lower median
    assert np.allclose(rw.numpy(), np.where(conf < med, 4 / 3, 2 / 3))
    print(f"ok  kd pass ({KD_REPO}) read back by Packed: draws at exactly kd_layout's {len(n1):,} first-rule and "
          f"{len(n2):,} second-rule positions ({has[n1].mean():.1%}, {has[n2].mean():.1%} kept some), "
          f"{(cnt[has] > 0).sum(1).mean():.1f} tokens from {cnt[has].sum(1).mean():.1f} draws each, the realized next "
          f"token among them at {hit:.0%} and {hit2:.0%}; soft_targets' weights and hard-token rows as expected")


def test_matches_transformers():
    """Three documents of different lengths, packed in one forward of ours (compiled, and the eager reference) and run
    one at a time by transformers' Qwen3 (SDPA) in fp32, the reference, and in bf16. Ours must be at least as close to
    the reference as transformers' own bf16 forward in argmax agreement and the mean and 99th percentile of the
    log-probability error on the predicted tokens, and score each document within 0.5%: bf16 noise, not a difference in
    the model. (A 99% argmax agreement with transformers' bf16 can't hold: its logits are rounded to bf16, 0.125 apart,
    and 7.5% of these positions have their top two within 0.125; it agrees with its own fp32 on 98.1%.) The largest
    error, printed, is every implementation's at a document's first prediction, from <|endoftext|> alone (the attention
    sink, whose massive activations bf16 rounds coarsely): 0.4 to 1.1 nats, transformers' bf16 0.8."""
    from transformers import AutoModelForCausalLM

    long = (t for t, _ in data.read_docs("climbmix") if len(t) >= 6000)
    fast, eager = teacher.Qwen3(REPO), teacher.Qwen3(REPO, fast=False)
    docs = [fast.tok.encode(next(long)[:k], add_special_tokens=False).ids for k in (150, 1500, 6000)]
    seqs = [[fast.eot] + d for d in docs]
    cu = np.cumsum([0] + [len(s) for s in seqs])
    x = torch.tensor(np.concatenate(seqs), device="cuda")
    hf = {}
    for dtype in (torch.float32, torch.bfloat16):
        m = AutoModelForCausalLM.from_pretrained(REPO, dtype=dtype, attn_implementation="sdpa").cuda()
        with torch.inference_mode():
            hf[dtype] = torch.cat([m(torch.tensor([s], device="cuda")).logits[0].float().log_softmax(-1) for s in seqs])
        del m
    ref = hf[torch.float32]
    at = torch.tensor(np.delete(np.arange(len(x)), cu[1:] - 1), device="cuda")  # positions with a target
    sums = lambda lp: [lp[a:b - 1].gather(1, x[a + 1:b, None]).sum().item() for a, b in zip(cu[:-1], cu[1:])]  # noqa: E731
    true = sums(ref)

    def gaps(lp, s):  # argmax agreement; mean, 99th percentile and max |log_softmax diff| on the predicted tokens;
        d = (lp[at, x[at + 1]] - ref[at, x[at + 1]]).abs()  # the log-likelihood sums' largest relative error
        return ((lp.argmax(-1) == ref.argmax(-1)).float().mean().item(), d.mean().item(), d.quantile(0.99).item(),
                d.max().item(), max(abs(a - b) / abs(b) for a, b in zip(s, true)))

    got = {"transformers' bf16": gaps(hf[torch.bfloat16], sums(hf[torch.bfloat16]))}
    for name, model in (("compiled", fast), ("eager", eager)):
        lp = model.logits(model(x, torch.tensor(cu, dtype=torch.int32, device="cuda"), max(map(len, seqs)))).log_softmax(-1)
        s, counts = teacher.doc_logprobs(model, docs)  # the scorer's path: the fused log-softmax and pick
        assert list(counts) == [len(d) for d in docs], counts
        got[name] = gaps(lp, s.tolist())
    base = got["transformers' bf16"]
    for name in ("compiled", "eager"):
        g = got[name]
        assert g[0] >= base[0] and g[1] <= base[1] and g[2] <= base[2] and g[4] < 0.005, (name, g, base)
    names = ("compiled", "eager", "transformers' bf16")
    col = lambda j, f: " / ".join(f.format(got[k][j]) for k in names)  # noqa: E731
    print(f"ok  Qwen3 vs transformers' fp32 ({REPO}; documents of {', '.join(str(len(d)) for d in docs)} tokens packed "
          f"vs one at a time), {' / '.join(names)}: argmax agreement {col(0, '{:.2%}')}; |log_softmax diff| on the "
          f"predicted tokens mean {col(1, '{:.3f}')}, 99th percentile {col(2, '{:.3f}')}, max {col(3, '{:.2f}')}; "
          f"log-likelihood sums within {col(4, '{:.1e}')} relative")


def test_embed():
    """embed_texts vs Qwen3-Embedding-0.6B's model card code (transformers, fp32: left padding, last-token pooling, L2
    normalization) on the card's queries, with its instruction, its documents, and a long document cut to 2,000
    characters."""
    from transformers import AutoModel, AutoTokenizer

    repo = "Qwen/Qwen3-Embedding-0.6B"
    prompt = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
    queries = ["What is the capital of China?", "Explain gravity"]
    documents = ["The capital of China is Beijing.",
                 "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and "
                 "is responsible for the movement of planets around the sun.",
                 next(t for t, _ in data.read_docs("climbmix") if len(t) >= 3000)]
    model = teacher.Qwen3(repo)
    ours = torch.cat([teacher.embed_texts(model, queries, 2000, prompt), teacher.embed_texts(model, documents, 2000)])
    del model
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
    hf = AutoModel.from_pretrained(repo, dtype=torch.float32).cuda()
    batch = tok([prompt + q for q in queries] + [d[:2000] for d in documents], padding=True, truncation=True,
                max_length=8192, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        ref = F.normalize(hf(**batch).last_hidden_state[:, -1], dim=1)  # left padding: every text's last token
    cos = (ours.float() * ref).sum(1)
    assert ours.dtype == torch.float16 and cos.min() > 0.999, cos
    sim = (ours[:2].float() @ ours[2:4].float().T - ref[:2] @ ref[2:4].T).abs().max().item()
    print(f"ok  embed_texts vs Qwen3-Embedding-0.6B's model card code (fp32): cosine >= {cos.min():.5f} over {len(cos)} "
          f"texts; the card's query-document similarities within {sim:.1e}")


def test_last_states():
    """last_states vs transformers' output_hidden_states (fp32, the same <|endoftext|> first) for Qwen3-4B-Base: layer
    i's state at each text's last token is transformers' hidden_states[i + 1] (its last entry, final-normed, excepted).
    Within 1% except "the": right after <|endoftext|>, its state carries a massive activation from layer 9 on (norm 470
    to 856 against ~60, one dimension ~450), which bf16 amplifies: off by up to 24%, transformers' bf16 by 13%."""
    from transformers import AutoModelForCausalLM

    repo, layers = "Qwen/Qwen3-4B-Base", (0, 17, 34, 9)
    texts = ["the", " New York", "1 + 1 =", " photosynthesis converts light", "def __init__(self"]
    model = teacher.Qwen3(repo)
    ours = teacher.last_states(model, texts, layers).float()
    ids = [[model.eot] + model.tok.encode(t, add_special_tokens=False).ids for t in texts]
    del model
    torch.cuda.empty_cache()
    hf = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).cuda()
    with torch.inference_mode():
        ref = torch.stack([torch.stack([hs[i + 1][0, -1] for i in layers]) for hs in
                           (hf(torch.tensor([s], device="cuda"), output_hidden_states=True).hidden_states for s in ids)])
    cos = F.cosine_similarity(ours, ref, dim=-1)
    rel = ((ours - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
    assert ours.shape == (len(texts), len(layers), 2560) and cos.min() > 0.998, (cos, rel)
    print(f"ok  last_states vs transformers' hidden_states[i + 1] ({repo}, layers {layers}, {len(texts)} texts, fp32): "
          f"cosine >= {cos.min():.5f}, relative error <= {rel:.1e}")


def test_cut():
    """Qwen3(depth=k) builds and loads only the first k layers (the rest never reach the GPU) and gives the whole
    model's states below them: last_states bitwise equal on the same pack."""
    texts = ["the", " New York", "1 + 1 =", " photosynthesis converts light", "def __init__(self"]
    out, mem = [], []
    for depth in (None, 12):
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        model = teacher.Qwen3(REPO, depth=depth)
        mem.append(torch.cuda.memory_allocated() - base)
        out.append(teacher.last_states(model, texts, (3, 11)))
        del model
        torch._dynamo.reset()  # the compiled layers' caches let go of the model
    assert torch.equal(out[0], out[1]) and mem[1] < 0.7 * mem[0], mem
    print(f"ok  Qwen3 cut to its first 12 layers ({REPO}, 28): {mem[1] / 2**30:.2f} GiB on the GPU against "
          f"{mem[0] / 2**30:.2f}; last_states after layers 3 and 11 bitwise equal")


if __name__ == "__main__":
    test_kd_slots()
    test_kd_layout()
    test_kd_coverage()
    test_kd_sample()
    test_kd_restricted()
    test_kd_loader()
    test_matches_transformers()
    test_embed()
    test_last_states()
    test_cut()
