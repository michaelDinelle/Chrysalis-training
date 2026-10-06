"""Teacher passes, run on the GPU box before training: Qwen3 dense decoders in plain PyTorch over packed documents.

  python prep/teacher.py score math code --model Qwen/Qwen3-0.6B-Base --max-chars 1024 [--part i/n]
      # -> $CHRYSALIS_DATA/scores/Qwen3-0.6B-Base/{math,code}[_p<i>].npy, one source after another
  python prep/teacher.py kd math code --model Qwen/Qwen3-0.6B
      # -> $CHRYSALIS_DATA/c6/{math,code}/<phase>.kd.bin beside prep/selection.py's token-phase rows

score: every document's log-likelihood under the model, for MiniPLM's difference sampling, which compares it with a
reference model's on the same text (prep/selection.py). The reference has another tokenizer, so documents are cut by
characters (--max-chars), never by either model's tokens: both score exactly the same prefix. Saved per document, in
read_docs order, float64: [UTF-8 bytes of the scored prefix, tokens predicted, sum of their log-probabilities (nats)].
kd: the offline sampled-logit distillation targets (research/10x/2026-10-05/10-distill.md, row 1, with the post-trained
teacher): for each position of the packed rows, the teacher's samples of the next token mapped onto our vocabulary, as
chrysalis/data.Packed reads them (kd_tables, kd_layout, kd_sample, kd_restricted, kd_slots say how).
embed_texts: Qwen/Qwen3-Embedding-0.6B's embeddings of texts. last_states: a donor's residual stream (e.g.
Qwen/Qwen3-4B-Base's) at the last token of short texts, such as n-grams.

torch.compile fuses everything between the matrix products, flash attention and the LM head: the norms, RoPE, the
residual adds, SwiGLU's product, and the log-softmax with its target pick (one pass over the logits). Qwen3(repo,
fast=False) runs the same PyTorch code eagerly, the reference (tests/test_teacher.py).
"""
import argparse
import bisect
import codecs
import glob
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer, normalizers
from torch.nn.attention.varlen import varlen_attn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "prep"), ROOT]
import data  # noqa: E402  (prep/data.py)

# Else cuBLAS may add up split-K partial products in bf16: on a 1.7k-token pack, the MLP's down projection with the
# residual add (one addmm, as Inductor fuses them) came out 2.4x less precise. Packs of 32k tokens don't split K.
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def rope(x, cos, sin):
    """Qwen3's RoPE (rotate-half over the whole head) in fp32: x [N, heads, head_dim], cos and sin [N, head_dim / 2]."""
    a, b = x.float().chunk(2, -1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(x.dtype)


def attn_in(layer, h, cos, sin):
    """A layer up to attention, from the residual stream h [N, d]: queries and keys (RMSNorm per head, then RoPE) and
    values, [N, heads, head_dim]."""
    a = layer.self_attn
    shape = (h.shape[0], -1, a.q_norm.weight.shape[0])
    u = layer.input_layernorm(h)
    q = rope(a.q_norm(a.q_proj(u).view(shape)), cos, sin)
    k = rope(a.k_norm(a.k_proj(u).view(shape)), cos, sin)
    return q, k, a.v_proj(u).view(shape)


def attn_out(layer, h, y):
    """The rest of a layer: attention's output y [N, heads, head_dim] projected and added to h, then the SwiGLU MLP's."""
    m = layer.mlp
    h = h + layer.self_attn.o_proj(y.flatten(1))
    u = layer.post_attention_layernorm(h)
    return h + m.down_proj(F.silu(m.gate_proj(u)) * m.up_proj(u))


def target_logprobs(logits, y):
    """log_softmax(logits)[y] per row: logits [R, vocab] fp32, y [R]."""
    return logits.gather(1, y[:, None])[:, 0] - logits.logsumexp(1)


def block_probs(logits, block=128):
    """Each row's probability mass in each run of `block` consecutive ids, and its log-normalizer: logits [R, vocab] fp32
    -> ([R, vocab / block], [R, 1]). Compiled, two reads of the logits and nothing written at their size."""
    lse = logits.logsumexp(1, keepdim=True)
    return (logits - lse).exp().view(len(logits), -1, block).sum(2), lse


class Qwen3(nn.Module):
    """A Qwen3 dense decoder (Qwen/Qwen3-0.6B-Base, its larger siblings, Qwen/Qwen3-Embedding-0.6B) from its Hugging
    Face repo, bf16 on CUDA, inference only, over a packed stream: tokens x [N] in documents marked by cu [D+1] (int32),
    each attending causally within itself (varlen flash attention), RoPE positions restarting at 0 in each. As
    transformers' modeling_qwen3.py (v5.18): pre-norm blocks; attention with per-head RMSNorm on q and k before RoPE
    (rotate-half over the whole head, base rope_theta), GQA, no biases; SwiGLU MLP; final RMSNorm; lm_head tied to the
    embedding if tie_word_embeddings. Weights load strictly by transformers' names, so a checkpoint with anything else
    fails to load. tok: the repo's tokenizer; eot: its <|endoftext|>. fast: the compiled path, else the reference.
    depth: build and load only the first `depth` layers, for forward(layers=...) below it (a donor read at a middle
    layer never holds the rest)."""

    def __init__(self, repo, fast=True, depth=None):
        super().__init__()
        path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])
        c = json.load(open(f"{path}/config.json"))
        depth = depth or c["num_hidden_layers"]
        self.cut = depth < c["num_hidden_layers"]
        d, hd, ff, eps = c["hidden_size"], c["head_dim"], c["intermediate_size"], c["rms_norm_eps"]
        h, kvh, vocab = c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]
        lin = lambda i, o: nn.Linear(i, o, bias=False)  # noqa: E731
        with torch.device("meta"):  # no initialization: the checkpoint's tensors are assigned
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList(nn.ModuleDict(dict(
                input_layernorm=nn.RMSNorm(d, eps),
                self_attn=nn.ModuleDict(dict(q_proj=lin(d, h * hd), k_proj=lin(d, kvh * hd), v_proj=lin(d, kvh * hd),
                                             o_proj=lin(h * hd, d), q_norm=nn.RMSNorm(hd, eps), k_norm=nn.RMSNorm(hd, eps))),
                post_attention_layernorm=nn.RMSNorm(d, eps),
                mlp=nn.ModuleDict(dict(gate_proj=lin(d, ff), up_proj=lin(d, ff), down_proj=lin(ff, d)))))
                for _ in range(depth))
            self.norm = nn.RMSNorm(d, eps)
            self.lm_head = lin(d, vocab)
        w = {}
        for f in sorted(glob.glob(f"{path}/*.safetensors")):
            with safe_open(f, "pt", device="cuda") as fh:  # only the layers built reach the GPU
                w |= {k.removeprefix("model."): fh.get_tensor(k).to(torch.bfloat16) for k in fh.keys()
                      if not k.startswith("model.layers.") or int(k.split(".")[2]) < depth}
        if c["tie_word_embeddings"]:
            w["lm_head.weight"] = w["embed_tokens.weight"]
        self.load_state_dict(w, assign=True)
        self.requires_grad_(False)
        self.repo, self.inv_freq = repo, (1.0 / c["rope_theta"] ** (torch.arange(0, hd, 2) / hd)).cuda()  # as theirs
        self.tok = Tokenizer.from_file(f"{path}/tokenizer.json")
        self.eot = self.tok.token_to_id("<|endoftext|>")
        self.attn_in, self.attn_out, self.logprobs, self.blocks = (torch.compile(f) if fast else f
                                                                   for f in (attn_in, attn_out, target_logprobs, block_probs))

    def forward(self, x, cu, max_len, layers=None):
        """Tokens x [N] in documents cu [D+1] (int32), the longest max_len tokens: the final-normed hidden states [N, d]
        (bf16). With layers (0-based indices), instead the residual stream after each of those layers, [N, len(layers),
        d], and no later layer runs. Layer i's is transformers' hidden_states[i + 1], except the last layer's: transformers
        puts the final-normed states there."""
        assert layers or not self.cut, "a model cut to its first layers has no final states"
        n, c = x.shape[0], cu.long()
        pos = torch.arange(n, device=x.device) - c[:-1].repeat_interleave(c.diff(), output_size=n)
        ang = pos[:, None].float() * self.inv_freq  # once per pack
        cos, sin = ang.cos(), ang.sin()
        h, keep = self.embed_tokens(x), {}
        for i, layer in enumerate(self.layers[: max(layers) + 1] if layers else self.layers):
            q, k, v = self.attn_in(layer, h, cos, sin)
            y = varlen_attn(q, k, v, cu, cu, max_len, max_len, window_size=(-1, 0), enable_gqa=True)
            h = self.attn_out(layer, h, y)
            if layers and i in layers:
                keep[i] = h
        return torch.stack([keep[i] for i in layers], 1) if layers else self.norm(h)

    def logits(self, h):
        """fp32 logits [R, vocab] of hidden states h [R, d], straight from cuBLAS's fp32 accumulators (transformers
        rounds them to bf16, 0.125 apart between 16 and 32)."""
        return torch.mm(h, self.lm_head.weight.t(), out_dtype=torch.float32)


def packs(seqs, size=1 << 15):
    """Consecutive token lists in packs of up to `size` tokens, counting one more per list (the <|endoftext|>
    doc_logprobs puts first); a longer list is a pack alone."""
    pack, n = [], 0
    for s in seqs:
        if pack and n + len(s) + 1 > size:
            yield pack
            pack, n = [], 0
        pack.append(s)
        n += len(s) + 1
    if pack:
        yield pack


def doc_logprobs(model, docs, rows=4096):
    """Each document's log-likelihood: (sum over its tokens of log p(x_t | x_<t), tokens predicted). docs: token id
    lists. Qwen's <|endoftext|> is put before every document, so its first real token is predicted too: a document of
    T tokens has T predictions. The documents run packed, in one forward; the logits are taken `rows` positions at a
    time, log_softmax in fp32, so no [N, vocab] tensor exists. Returns the sums as a float64 tensor on the GPU, not yet
    synced (the caller prepares the next pack meanwhile), and the counts as an array."""
    n = np.array([len(d) + 1 for d in docs])
    cu = np.concatenate([[0], np.cumsum(n)])
    x = torch.tensor(np.concatenate([[model.eot] + d for d in docs]), device="cuda")
    h = model(x, torch.tensor(cu, dtype=torch.int32, device="cuda"), int(n.max()))
    at = torch.tensor(np.delete(np.arange(cu[-1]), cu[1:] - 1), device="cuda")  # a document's last token predicts none
    lp = torch.cat([model.logprobs(model.logits(h[r]), x[r + 1]) for r in at.split(rows)])
    doc = torch.tensor(np.repeat(np.arange(len(docs)), n - 1), device="cuda")
    return torch.zeros(len(docs), dtype=torch.float64, device="cuda").index_add_(0, doc, lp.double()), n - 1


def at_last(model, seqs, layers=None):
    """The model's output (forward) at each token list's last token, the lists run in packs."""
    out = []
    for p in packs(seqs):
        cu = np.cumsum([0] + [len(s) for s in p])
        h = model(torch.tensor(np.concatenate(p), device="cuda"), torch.tensor(cu, dtype=torch.int32, device="cuda"),
                  max(map(len, p)), layers)
        out.append(h[torch.tensor(cu[1:] - 1, device="cuda")])
    return torch.cat(out)


def embed_texts(model, texts, max_chars, prompt=""):
    """Qwen3-Embedding's embeddings, as its model card computes them: prompt + each text's first max_chars characters,
    with the <|endoftext|> its tokenizer appends; the final-normed hidden state at that token, L2-normalized: float16
    [n, d]. prompt: "" for documents; for queries "Instruct: {task}\\nQuery:" (the card's sentence-transformers "query"
    prompt has the task "Given a web search query, retrieve relevant passages that answer the query")."""
    ids = [e.ids for e in model.tok.encode_batch_fast([prompt + t[:max_chars] for t in texts])]
    return F.normalize(at_last(model, ids).float(), dim=-1).half()


def last_states(model, texts, layers):
    """The residual stream after each of `layers` (0-based; forward says how that maps to transformers'
    hidden_states) at each text's last token, the text read after <|endoftext|> as a document's start (else a one-token
    text's state would be the first position's, the attention sink's): bf16 [n, len(layers), d]."""
    ids = [[model.eot] + e.ids for e in model.tok.encode_batch_fast(list(texts), add_special_tokens=False)]
    return at_last(model, ids, layers)


def score(model, source, max_chars, part=(0, 1), limit=None):
    """The score command for one source: its documents (part (i, n): every n-th from the i-th; limit: only the first so
    many), each cut to its first max_chars characters, scored in packs and saved as the module docstring says."""
    i, n = part
    docs = itertools.islice(itertools.islice(data.read_docs(source), i, None, n), limit)
    nbytes, counts, sums, done, t0 = [], [], [], 0, time.time()
    last = (0, t0)  # tokens and time at the last progress line

    def tokenized():
        for batch in itertools.batched((t[:max_chars] for t, _ in docs), 1024):
            nbytes.extend(len(t.encode()) for t in batch)
            yield from (e.ids for e in model.tok.encode_batch_fast(list(batch), add_special_tokens=False))

    for p in packs(tokenized()):
        s, c = doc_logprobs(model, p)
        sums.append(s)
        counts.append(c)
        done += c.sum()
        if len(sums) % 200 == 0:
            print(f"{time.strftime('%H:%M:%S')} {source}: {done / 1e6:,.1f}M tokens, "
                  f"{(done - last[0]) / (time.time() - last[1]):,.0f} tokens/s over the last 200 packs", flush=True)
            last = (done, time.time())
    assert sums, f"no documents in {data.DATA}/docs/{source}"
    out = np.stack([np.array(nbytes, np.float64), np.concatenate(counts), torch.cat(sums).cpu().numpy()], 1)
    path = f"{data.DATA}/scores/{model.repo.split('/')[-1]}/{source}{f'_p{i}' if n > 1 else ''}.npy"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, out)
    secs = time.time() - t0
    print(f"{source}: {len(out):,} documents, {done / 1e6:,.1f}M tokens in {secs:.0f} s ({done / secs:,.0f} tokens/s), "
          f"{-out[:, 2].sum() / done:.3f} nats/token -> {path}", flush=True)


def kd_tables(model, ours):
    """What the kd pass maps with, a dict.
    after: [teacher vocab, longest + 1] int32, per teacher token our token starting at each byte offset of its bytes
      tokenized alone (our pre-tokenizer included; a token holding part of a character: our BPE on its bytes), -1 where
      none starts. Column 0 maps a sample at a boundary both tokenizers share (10-distill.md's first rule); column L a
      sample whose first L bytes our tokens already emitted (its second). <|endoftext|> and <|im_end|> end a document,
      so they map to our <|bos|>, the token that follows a document in a row, the only special id a sample may take
      (1-15 mark structure); the other added tokens, the unused ids and anything mapping to 1-15 map to -1, their
      samples dropped. first: column 0, int64.
    spelled, order: the teacher's regular tokens' bytes, sorted, and their ids, so the tokens starting with given bytes
      are a range (kd_candidates); cache: kd_candidates' results by prefix.
    t_len: each teacher id's length in bytes. o_flat, o_off: our tokens' bytes, flat, with offsets (special tokens: none).
    tok: the teacher's tokenizer for our text: no NFC normalization, so its tokens spell our bytes exactly, and
      special-token strings read as text."""
    from chrysalis.data import BOS, _byte_decoder
    from chrysalis.tok import SPECIALS

    dec = _byte_decoder()
    spell = lambda s: bytes(dec[c] for c in s)  # noqa: E731  (a byte-level token string's bytes)
    ours_b = [b""] * len(SPECIALS) + [spell(ours.id_to_token(i)) for i in range(len(SPECIALS), ours.get_vocab_size())]
    o_off = np.concatenate([[0], np.cumsum([len(b) for b in ours_b])])
    vocab = model.lm_head.weight.shape[0]
    t_len, text, part, spelled = np.zeros(vocab, np.int64), {}, {}, {}
    for s, i in model.tok.get_vocab(with_added_tokens=False).items():
        spelled[i] = spell(s)
        t_len[i] = len(spelled[i])
        try:
            text[i] = spelled[i].decode()
        except UnicodeDecodeError:
            part[i] = s
    for i, a in model.tok.get_added_tokens_decoder().items():
        t_len[i] = len(a.content.encode())
    seqs = dict(zip(text, (e.ids for e in ours.encode_batch_fast(list(text.values()), add_special_tokens=False))))
    for i, s in part.items():  # demolished as Scaffolded demolishes HF's ids
        seqs[i] = [x for t in ours.hf.model.tokenize(s) for x in ours.flat[ours.off[t.id]: ours.off[t.id + 1]].tolist()]
    ids = np.fromiter(seqs, np.int64, len(seqs))
    n = np.fromiter(map(len, seqs.values()), np.int64, len(seqs))
    flat = np.fromiter(itertools.chain.from_iterable(seqs.values()), np.int64, n.sum())
    nb = np.diff(o_off)[flat]
    end = np.cumsum(nb)
    start = end - nb - np.repeat(end[np.cumsum(n) - n] - nb[np.cumsum(n) - n], n)  # within each teacher token
    after = np.full((vocab, t_len.max() + 1), -1, np.int32)
    after[np.repeat(ids, n), start] = flat
    after[(after > BOS) & (after < len(SPECIALS))] = -1  # ids 1-15 mark structure (CPLM's gate, metadata, Dyck): never
    after[[model.tok.token_to_id(t) for t in ("<|endoftext|>", "<|im_end|>")], 0] = BOS  # a target; <|bos|> ends a doc
    order = np.array(sorted(spelled, key=spelled.get), np.int64)
    tok = Tokenizer.from_str(model.tok.to_str())
    tok.normalizer = normalizers.Sequence([])
    tok.encode_special_tokens = True
    return dict(after=after, first=after[:, 0].astype(np.int64), spelled=[spelled[i] for i in order], order=order,
                cache={}, t_len=t_len, o_flat=np.frombuffer(b"".join(ours_b), np.uint8), o_off=o_off, tok=tok)


def kd_candidates(tables, prefix):
    """The teacher tokens that can follow `prefix`, bytes our tokens emitted inside a teacher token: they start with it,
    run past it, and our tokens split them right after it ("our next token after π in v", 10-distill.md's second rule;
    a token we'd spell otherwise, " these" after our " the" of " theology", can't be what follows). Returns (their ids,
    our token that follows there), cached by prefix."""
    if prefix not in tables["cache"]:
        sp, after = tables["spelled"], tables["after"]
        v = tables["order"][bisect.bisect_left(sp, prefix): bisect.bisect_right(sp, prefix + b"\xff" * after.shape[1])]
        s = after[v, len(prefix)]
        tables["cache"][prefix] = v[s >= 0], s[s >= 0].astype(np.int64)
    return tables["cache"][prefix]


def kd_layout(rows, tables, eot):
    """A batch of packed rows [B, W], read as chrysalis/data.Packed reads them: segments start at a row's start and at
    each <|bos|>; metadata and <|pad|> are never targets. A segment's document bytes are the teacher's text, with
    <|endoftext|> first if it starts a document, from its first whole character (a long document's later pieces start
    where the one before was cut, maybe inside a character). The targets that take the teacher's samples, by where
    our next token sits against the teacher's tokens (10-distill.md):
      - it starts where a teacher token starts and ends within it (first rule): samples mapped by `first`; so does a
        document's last position, whose next token is the following document's <|bos|>;
      - it starts inside a teacher token, after bytes our tokens emitted, and ends within it (second rule): samples
        from the teacher's distribution there restricted to kd_candidates of those bytes, if there are any;
      - it ends past the teacher token it starts in: none (count 0).
    Returns (the teacher's sequences; per first-rule target: its row in the sequences run packed, its row in the batch,
    its position in the row; and for the second rule, those three, then the candidates' teacher ids and our ids,
    flat, with each target's offsets into them)."""
    from chrysalis.data import BOS, META_CLOSE, META_OPEN, PAD

    t_len, o_flat, o_off, tok = tables["t_len"], tables["o_flat"], tables["o_off"], tables["tok"]
    o_len = np.diff(o_off)
    segs, texts = [], []
    for r, ids in enumerate(np.asarray(rows, np.int64)):
        nb = o_len[ids]
        end = np.cumsum(nb)
        row_bytes = o_flat[np.repeat(o_off[ids] - (end - nb), nb) + np.arange(end[-1])].tobytes()
        starts = np.union1d([0], np.flatnonzero(ids[:-1] == BOS))
        for s, e in zip(starts, np.append(starts[1:], len(ids))):
            doc = int(ids[s] == BOS)
            d0 = s + doc
            if d0 < e and ids[d0] == META_OPEN:
                d0 += np.flatnonzero(ids[d0:e] == META_CLOSE)[0] + 1
            stop = np.flatnonzero((ids[d0:e] == PAD) | (ids[d0:e] == BOS))
            d1 = d0 + (stop[0] if len(stop) else e - d0)
            b = row_bytes[end[d0] - nb[d0]: end[d1 - 1]] if d1 > d0 else b""
            k0 = 0  # continuation bytes, 10xxxxxx, of a character cut before this piece
            while k0 < len(b) and b[k0] & 0xC0 == 0x80:
                k0 += 1
            text, used = codecs.utf_8_decode(b[k0:], "strict", False)  # without a cut character at the end
            if text:
                segs.append((r, d0, d1, doc, k0, k0 + used == len(b), nb[d0:d1], b))
                texts.append(text)
    seqs, one, two, base = [], [], [], 0
    for (r, d0, d1, doc, k0, whole, nb, b), e in zip(segs, tok.encode_batch_fast(texts, add_special_tokens=False)):
        t = np.asarray(e.ids, np.int64)
        tl = t_len[t]
        c = k0 + np.cumsum(tl) - tl  # the teacher's tokens' first bytes, as ours below: offsets into the document
        a = np.cumsum(nb) - nb
        j = np.searchsorted(c, a, "right") - 1  # the teacher token holding our token's first byte
        ok = (j >= 0) & (a + nb <= c[j.clip(min=0)] + tl[j.clip(min=0)]) & (nb > 0) & (j + doc >= 1)
        at = base + j - 1 + doc  # in [<|endoftext|>,] t: token j is predicted by the row before it
        k = np.flatnonzero(ok & (c[j.clip(min=0)] == a))
        one += [(at[k], np.full(len(k), r), d0 + k - 1)]
        if whole and d1 < rows.shape[1] and rows[r, d1] == BOS:  # the document's end: the teacher's last row
            one += [([base + len(t) - 1 + doc], [r], [d1 - 1])]
        for i in np.flatnonzero(ok & (c[j.clip(min=0)] < a)):
            v, s = kd_candidates(tables, b[c[j[i]]: a[i]])
            if len(v):
                two.append((at[i], r, d0 + i - 1, v, s))
        seqs.append(([eot] if doc else []) + e.ids)
        base += len(seqs[-1])
    cat = lambda x: np.concatenate(x).astype(np.int64) if len(x) else np.zeros(0, np.int64)  # noqa: E731
    at, rr, pp = (cat([np.asarray(x[i]) for x in one]) for i in range(3))
    sub = [np.array([x[i] for x in two], np.int64) for i in range(3)] + [cat([x[3] for x in two]), cat([x[4] for x in two])]
    sub.append(np.concatenate([[0], np.cumsum([len(x[3]) for x in two])]).astype(np.int64))
    return seqs, at, rr, pp, sub


def kd_sample(model, logits, draws=50, gen=None, block=128):
    """`draws` i.i.d. samples, τ = 1, from each row of logits [R, vocab] fp32: [R, draws] ids in draw order. Each draw
    picks a run of `block` ids by its mass (model.blocks: block_probs), then an id in it by its probability: exact, as
    P(block) P(id | block) = P(id), with two reads of the logits: 4.5x faster than softmax then torch.multinomial on
    2,048 rows of Qwen3's 151,936 (tests/test_teacher.py checks the draws against the softmax)."""
    mass, lse = model.blocks(logits, block)
    b = torch.multinomial(mass, draws, replacement=True, generator=gen)  # [R, draws] blocks
    p = (logits.view(len(logits), -1, block).gather(1, b[..., None].expand(-1, -1, block)) - lse[..., None]).exp()
    return b * block + torch.multinomial(p.flatten(0, 1), 1, generator=gen).view(b.shape)


def kd_restricted(logits, lse, cand, cmap, seg, off, draws=50, gen=None):
    """`draws` samples per row of logits [P, vocab] fp32 (log-normalizer lse [P, 1]) from its distribution restricted to
    its candidates, cand[off[i]:off[i + 1]] (seg: each candidate's row), and renormalized; returned as their maps, cmap
    (our ids): [P, draws], -1 where the candidates hold no mass in fp32. Each row's candidates are normalized to sum 1,
    then one fp64 cumulative sum over all of them takes every row's draws by inverse CDF. All on the GPU, no host
    sync."""
    p = (logits[seg, cand] - lse[seg, 0]).exp().double()
    total = torch.zeros(len(off) - 1, dtype=torch.float64, device=logits.device).index_add_(0, seg, p)
    cs = F.pad((p / total[seg]).nan_to_num().cumsum(0), (1, 0))
    lo, hi = cs[off[:-1]], cs[off[1:]]
    u = lo[:, None] + (hi - lo)[:, None] * torch.rand(len(lo), draws, dtype=torch.float64, device=logits.device,
                                                       generator=gen)
    i = (torch.searchsorted(cs, u, right=True) - 1).clamp(off[:-1, None], off[1:, None] - 1)
    return torch.where(total[:, None] > 0, cmap[i], -1)


def kd_draws(model, seqs, at, sub, first, draws=50, gen=None, rows=2048):
    """The teacher's samples of the next token as our ids, [len(at) + len(sub's rows), draws] (-1: dropped): at rows
    `at` of the sequences run packed, drawn from the whole distribution (kd_sample) and mapped by `first`; at sub's
    rows, from the distribution restricted to their candidates (kd_restricted). A few thousand rows of logits at a
    time. Everything goes to the GPU pinned and non-blocking, so nothing here waits for it: the caller's .cpu() is the
    batch's one host sync (each sync drains the queue, and on a shared GPU another job's kernels fill the gap)."""
    at2, _, _, cand, cmap, off = sub
    cu = np.cumsum([0] + [len(s) for s in seqs])
    gpu = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory().cuda(non_blocking=True)  # noqa: E731
    x, cu_t, at, at2, cand, cmap, off_t, seg = map(gpu, (np.concatenate(seqs), cu.astype(np.int32), at, at2, cand, cmap,
                                                         off, np.repeat(np.arange(len(at2)), np.diff(off))))
    h = model(x, cu_t, int(np.diff(cu).max()))
    out = [first[kd_sample(model, model.logits(h[a]), draws, gen)] for a in at.split(rows)]
    for s in range(0, len(at2), rows):
        e = min(s + rows, len(at2))
        logits, part = model.logits(h[at2[s:e]]), slice(off[s], off[e])
        out.append(kd_restricted(logits, model.blocks(logits)[1], cand[part], cmap[part], seg[part] - s,
                                 off_t[s:e + 1] - off[s], draws, gen))
    return torch.cat(out)


def kd_slots(m, k=12):
    """Draws mapped to our ids [P, S] (-1: dropped), in draw order, as ids and counts in k slots: the draws before the
    (k + 1)-th distinct token, counted by token. That prefix is an i.i.d. sample of its own size; keeping the k most
    frequent of all S draws instead would overweight them wherever the teacher is unsure (one token at p = 0.2 among 40
    singletons: ~10 of ~21 kept draws). Returns (ids, counts), [P, k] int64, slots in order of first appearance, empty
    ones 0."""
    same = m[:, :, None] == m[:, None, :]
    fst = same.int().argmax(2)  # each draw's first draw of the same token
    new = (m >= 0) & (fst == torch.arange(m.shape[1], device=m.device))
    rank = new.cumsum(1)  # distinct tokens so far
    keep = (m >= 0) & (rank <= k)
    slot = torch.where(keep, rank.gather(1, fst) - 1, k)  # k: a spare slot for what's not kept
    cnt = torch.zeros(len(m), k + 1, dtype=torch.long, device=m.device).scatter_add_(1, slot, keep.long())
    ids = torch.zeros_like(cnt).scatter_(1, torch.where(new, slot, k), m.clamp(min=0))
    return ids[:, :k], cnt[:, :k]


def kd(model, source, phase, tables, seq_len=4096, k=12, draws=50, batch=8, limit=None, seed=0):
    """The kd command for one source's phase: $DATA/c6/<source>/<phase>.kd.bin, uint8 [rows, seq_len + 1, 3k]: per
    position k uint16 ids, then k uint8 counts, for the next token (zeros where there are no samples, and in rows past
    limit). Rows go `batch` at a time (about 32k tokens), the next batch laid out on a thread meanwhile."""
    from chrysalis.data import META_CLOSE, META_OPEN, PAD

    path = f"{data.DATA}/c6/{source}/{phase}"
    rows = np.memmap(f"{path}.bin", np.uint16, "r").reshape(-1, seq_len + 1)
    out = np.memmap(f"{path}.kd.bin", np.uint8, "w+", shape=(*rows.shape, 3 * k))
    n, first = len(rows) if limit is None else min(limit, len(rows)), torch.as_tensor(tables["first"], device="cuda")
    gen = torch.Generator("cuda").manual_seed(seed)
    stats, t0 = np.zeros(5), time.time()  # targets; with samples by the first rule, the second; distinct tokens; draws

    def finish(a, rr, pp, sub, n1, ids, cnt):  # the batch's results to the file and the stats
        nonlocal stats
        ids, cnt = ids.cpu().numpy(), cnt.cpu().numpy()
        out[a + np.concatenate([rr, sub[1]]), np.concatenate([pp, sub[2]])] = np.concatenate(
            [ids.astype("<u2").view(np.uint8), cnt.astype(np.uint8)], 1)
        r = np.asarray(rows[a: min(a + batch, n)])
        meta = (np.cumsum(r == META_OPEN, 1) - np.cumsum(r == META_CLOSE, 1) > 0) | (r == META_CLOSE)
        has = cnt.sum(1) > 0
        stats += [(~meta & (r != PAD))[:, 1:].sum(), has[:n1].sum(), has[n1:].sum(), (cnt > 0).sum(), cnt.sum()]
        if (a // batch) % 100 == 99 or a + batch >= n:
            secs, got = time.time() - t0, stats[1] + stats[2]
            print(f"{time.strftime('%H:%M:%S')} {source} {phase}: {min(a + batch, n):,}/{len(rows):,} rows, "
                  f"{min(a + batch, n) * seq_len / secs:,.0f} positions/s; {got / stats[0]:.1%} of targets take samples "
                  f"({stats[1] / stats[0]:.1%} at a shared boundary, {stats[2] / stats[0]:.1%} inside a teacher token), "
                  f"{stats[3] / got:.1f} tokens from {stats[4] / got:.1f} draws each", flush=True)

    with ThreadPoolExecutor(1) as pool:  # batch b + 1 is laid out on the thread and queued on the GPU before b is read
        nxt, prev = pool.submit(kd_layout, rows[:min(batch, n)], tables, model.eot), None
        for a in range(0, n, batch):
            seqs, at, rr, pp, sub = nxt.result()
            if a + batch < n:
                nxt = pool.submit(kd_layout, rows[a + batch: min(a + 2 * batch, n)], tables, model.eot)
            res = (a, rr, pp, sub, len(at), *kd_slots(kd_draws(model, seqs, at, sub, first, draws, gen), k))
            if prev:
                finish(*prev)
            prev = res
        finish(*prev)
    out.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("sources", nargs="+")
    s.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    s.add_argument("--max-chars", type=int, default=1024, help="score each document's first characters (as selection.py)")
    s.add_argument("--part", default="0/1", help="i/n: every n-th document from the i-th, so n processes split a source")
    s.add_argument("--limit", type=int, help="score only the first documents (of the part)")
    d = sub.add_parser("kd")
    d.add_argument("sources", nargs="+")
    d.add_argument("--model", default="Qwen/Qwen3-0.6B", help="the post-trained teacher (10-distill.md row 4)")
    d.add_argument("--phases", default="tok,decay_meta,decay", help="the token phases (the bags take no targets)")
    d.add_argument("--seq-len", type=int, default=4096)
    d.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer/chrysalis6"))
    d.add_argument("--limit", type=int, help="only each phase's first rows")
    a = ap.parse_args()
    teacher = Qwen3(a.model)
    if a.cmd == "score":
        for source in a.sources:
            score(teacher, source, a.max_chars, tuple(int(x) for x in a.part.split("/")), a.limit)
    else:
        from chrysalis.tok import load

        tables = kd_tables(teacher, load(a.tokenizer))
        for source in a.sources:
            for phase in a.phases.split(","):
                if os.path.exists(f"{data.DATA}/c6/{source}/{phase}.bin"):
                    kd(teacher, source, phase, tables, a.seq_len, limit=a.limit)
