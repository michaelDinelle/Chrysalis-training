import json
import os
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from chrysalis.model import (HEAD_DIM, HEADS, KV_HEADS, MLP, ROPE_THETA, TOKENIZER, VOCAB, Attention, Model, MoE, Seq,
                             saved_config)
from kernels import metal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_LEN, STEPPED_PROMPT, PREFETCH = 4096, 92, 11
BF = torch.bfloat16


def device():
    return torch.device("mps")


def load(path):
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
    return Engine(model.to(device())), meta


class Engine:
    @torch.no_grad()
    def __init__(self, model):
        dev, D, L = model.head.weight.device, model.c.d, len(model.blocks)
        f32 = lambda *ts: torch.cat([t.detach().float().flatten() for t in ts]).contiguous()
        b16 = lambda *ts: torch.cat([t.detach().to(BF) for t in ts]).contiguous()
        self.model, self.dev, self.D = model, dev, D
        self.F = next((b.mlp.up.weight.shape[0] for b in model.blocks if isinstance(b.mlp, MLP)), D)
        self.EH = next((b.mlp.hid for b in model.blocks if isinstance(b.mlp, MoE)), D)
        self.lib = metal.decode_lib(D, self.F, self.EH, L + 1, VOCAB, -(-(VOCAB + 256) // 32), HEADS, KV_HEADS)
        self.embed, self.bigram = model.embed.weight.float().contiguous(), model.bigram.table
        self.lam, self.rows = float(model.bigram.lam), model.bigram.table.shape[0]
        self.blocks = []
        for b in model.blocks:
            d1, d2, mix, mlp = b.dar1, b.dar2, b.mix, b.mlp
            k = dict(pc=f32(d1.query, d2.query, d1.w, d2.w, d2.keep_w, b.n1.norm.w, b.n2.norm.w, b.canon.w, d1.bias,
                            d1.scale, d2.bias, d2.scale, d2.keep_bias, d2.keep_scale),
                     gw=b16(b.n1.down.weight.flatten(), b.n1.up.weight.T.flatten(), b.n2.down.weight.flatten(),
                            b.n2.up.weight.T.flatten()),
                     wo=mix.o.weight.contiguous(), goff=mix.qkv.weight.shape[0], attn=isinstance(mix, Attention),
                     moe=isinstance(mlp, MoE))
            if k["attn"]:
                mm = mix.mome
                k.update(win=b16(mix.qkv.weight, mix.gate.weight, mm.gate.weight, F.pad(mm.mix.weight, (0, D - 32))),
                         bias=b16(torch.zeros(k["goff"] + mix.gate.weight.shape[0], device=dev), mm.gate.bias,
                                  torch.zeros(2, device=dev)),
                         kcw=f32(mix.canon.w), table=mm.table.contiguous(), qnw=f32(mix.qn.w), knw=f32(mix.kn.w),
                         sink=f32(mix.sink), rowof=(mm.row_of % mm.rows).int().contiguous())
            else:
                k.update(win=b16(mix.qkv.weight, mix.gate.weight, mix.a.weight, mix.b.weight), cw=f32(mix.conv.weight),
                         A_log=f32(mix.A_log), dt_bias=f32(mix.dt_bias), onw=f32(mix.onorm.w), h0=mix.h0.float())
            if k["moe"]:
                k.update(win2=b16(mlp.router.weight, mlp.shared.up.weight), rb=f32(mlp.bias), wgu=mlp.wb_gu,
                         wdn=mlp.wb_down, ws=mlp.shared.down.weight.contiguous())
            else:
                k.update(wup=mlp.up.weight.contiguous(), wdown=mlp.down.weight.contiguous())
            self.blocks.append(k)
        self.fq, self.nw = f32(model.final_dar), f32(model.norm.w)
        self.whead = b16(model.head.weight, model.pointer.qk)
        self.gain, self.psink = float(model.pointer.gain), f32(model.pointer.sink)
        self.inv = ROPE_THETA ** (-torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64)
        z = lambda *s, dtype=BF: torch.zeros(*s, dtype=dtype, device=dev)
        f = torch.float32
        self.src, self.dpart, self.xn, self.y, self.u, self.m, self.hb = (z(L + 1, 2, D), z(2, D), z(D),
                                                                         z(HEADS * HEAD_DIM), z(D), z(D), z(D))
        self.st = list(z(L, 8, dtype=f))
        self.P = z(max(k["win"].shape[0] for k in self.blocks))
        self.hid, self.eh, self.qo = z(max(self.F, 128 + self.EH)), z(3 * self.EH), z(HEADS * HEAD_DIM)
        self.hs, self.apart, self.logits = self.hid[128:], z(MAX_LEN // 256 * HEADS * 132, dtype=f), z(VOCAB + 256, dtype=f)
        self.pcopy, self.asink, self.drym = z(VOCAB, dtype=f), z(1, dtype=f), z(VOCAB, dtype=torch.int32)
        self.cnt, self.zp, self.ab = z(4, dtype=torch.int32), z(-(-(VOCAB + 256) // 32), dtype=f), z(D // 8, dtype=f)
        self.xs, self.fs, self.spart = z(VOCAB, dtype=f), z(VOCAB, dtype=f), z(64 * 20, dtype=f)
        self.hist = z(4 * 4096, dtype=torch.int32)

    def mv(self, W, x, y, K, N, mode=0, split=0, bias=None):
        (self.lib.mv_d if K == self.D else self.lib.mv_f)(W, x, y, y if bias is None else bias, N, mode, split,
                                                          threads=-(-N // 8) * 256, group_size=256)

    def trunk(self, c, p):
        lib, D, groups = self.lib, self.D, (self.D // 64 + PREFETCH) * 1024
        for i, k in enumerate(self.blocks):
            j, N, nxt = max(i - 1, 0), k["win"].shape[0], k["win2"] if k["moe"] else k["wup"]
            lib.blk_in(self.src, c.toks, self.embed, self.bigram, self.u, self.m, self.blocks[j]["pc"], c.ct[j],
                       self.st[j], k["pc"], k["gw"], self.st[i], self.dpart, self.xn, i + 1, p, self.lam, self.rows,
                       k["win"], k["win"].numel() // 8, self.ab, self.cnt, threads=groups, group_size=1024)
            if k["attn"]:
                lib.proj_attn(k["win"], self.xn, self.P, k["bias"], k["kcw"], c.kt[i], k["table"], c.toks, k["qnw"],
                              k["knw"], self.inv, c.K[i], c.V[i], self.qo, k["rowof"], self.cnt, N, p,
                              threads=-(-N // 32) * 1024, group_size=1024)
                ns = p // 256 + 1
                lib.attn_part(self.qo, c.K[i], c.V[i], self.apart, p + 1, threads=(ns * 256, KV_HEADS),
                              group_size=(256, 1))
                lib.mv_attn(k["wo"], self.apart, k["sink"], self.P, self.u, k["goff"], ns, threads=-(-D // 8) * 256,
                            group_size=256)
            else:
                self.mv(k["win"], self.xn, self.P, D, N)
                lib.gdn_step(self.P, k["cw"], c.ut[i], c.S[i], k["A_log"], k["dt_bias"], self.y, p,
                             threads=(4 * 256, HEADS), group_size=(256, 1))
                lib.mv_gdn(k["wo"], self.y, self.P, k["onw"], self.u, k["goff"], threads=-(-D // 8) * 256,
                           group_size=256)
            lib.blk_mid(self.dpart, self.u, k["pc"], k["gw"], self.st[i], self.xn, nxt, nxt.numel() // 8, self.ab,
                        self.cnt, threads=groups, group_size=1024)
            if k["moe"]:
                self.mv(k["win2"], self.xn, self.hid, D, 128 + self.EH, 2, 128)
                lib.moe_up(k["wgu"], self.xn, self.hid, k["rb"], self.eh, threads=-(-3 * self.EH // 8) * 256,
                           group_size=256)
                lib.moe_down(k["wdn"], k["ws"], self.eh, self.hs, self.hid, k["rb"], self.m, threads=-(-D // 8) * 256,
                             group_size=256)
            else:
                self.mv(k["wup"], self.xn, self.hid, D, self.F, 2, 0)
                self.mv(k["wdown"], self.hid, self.m, self.F, D)
        lib.blk_out(self.src, self.u, self.m, self.blocks[-1]["pc"], c.ct[-1], self.st[-1], self.fq, self.nw, self.hb,
                    threads=1024, group_size=1024)

    def head(self, c, p, score=True):
        row0 = 0 if score else VOCAB
        self.lib.head_ptr(self.whead, self.hb, self.logits, self.zp, self.psink, c.keys, c.toks, self.pcopy, self.asink,
                          self.cnt, self.gain, p, row0, threads=-(-(VOCAB + 256 - row0) // 32) * 1024, group_size=1024)

    def sample(self, c, p, slot):
        if c.flags & 1:
            self.lib.dry(c.toks, c.brk, self.drym, p + 1, threads=-(-(p + 1) // 256) * 256, group_size=256)
        for ph in [1] + [2, 3] * bool(c.flags & 4) + [4, 5] * bool(c.flags & 8) + [6] * bool(c.flags & 32) + [7, 8]:
            self.lib.samp(self.logits, self.zp, self.pcopy, self.asink, c.counts, self.drym, c.prm, c.toks, c.res[slot],
                          self.xs, self.fs, self.spart, self.hist, p, c.seed, ph, threads=32 if ph == 8 else VOCAB,
                          group_size=32 if ph == 8 else 1024)

    def step(self, c, p, slot):
        self.trunk(c, p)
        return self.emit(c, p, slot)

    def emit(self, c, p, slot):
        self.head(c, p)
        self.sample(c, p, slot)
        host, ready = c.res[slot].to("cpu", non_blocking=True), torch.mps.Event()
        ready.record()
        return host, ready

    @torch.no_grad()
    def prefill(self, c, ids):
        n = len(ids)
        if n < STEPPED_PROMPT:
            for p in range(n - 1):
                self.trunk(c, p)
                self.head(c, p, score=False)
            return self.step(c, n - 1, 0)
        pad = -n % 256
        cu = torch.tensor([0, n] + ([n + pad] if pad else []))
        pos = torch.tensor(list(range(n)) + list(range(pad)), device=self.dev)
        seq = Seq(cu.int().to(self.dev), cu.to(self.dev), pos, int((cu[1:] - cu[:-1]).max()), cu_cpu=cu, parent=None,
                  prefix=None, capture={"n": n})
        with torch.autocast(self.dev.type, dtype=BF):
            h = self.model.trunk(torch.tensor(ids + [0] * pad, device=self.dev), seq)
        cap = seq.capture
        for i, b in enumerate(self.model.blocks):
            c.ct[i].copy_(cap[b.canon])
            if isinstance(b.mix, Attention):
                c.K[i][:n], c.V[i][:n] = cap[b.mix]
                c.kt[i].copy_(cap[b.mix.canon])
            else:
                c.S[i].copy_(cap[b.mix]["S"][0])
                for j in range(3):
                    c.ut[i][(n - 3 + j) % 4] = cap[b.mix]["tail"][j]
        c.keys[:n] = cap[self.model.pointer][0]
        self.hb.copy_(h[n - 1])
        return self.emit(c, n - 1, 0)


class Cache:
    def __init__(self, eng, ids, s, tok):
        z = lambda *shape, dtype=BF: torch.zeros(*shape, dtype=dtype, device=eng.dev)
        attn = [k["attn"] for k in eng.blocks]
        self.ct = [z(3, eng.D) for _ in eng.blocks]
        self.S = [None if a else k["h0"].clone() for a, k in zip(attn, eng.blocks)]
        self.ut = [None if a else z(4, 3 * HEADS * HEAD_DIM) for a in attn]
        self.K = [z(MAX_LEN, KV_HEADS, HEAD_DIM) if a else None for a in attn]
        self.V = [z(MAX_LEN, KV_HEADS, HEAD_DIM) if a else None for a in attn]
        self.kt = [z(3, KV_HEADS * HEAD_DIM) if a else None for a in attn]
        self.keys, self.toks = z(MAX_LEN, eng.model.pointer.sink.shape[0]), z(MAX_LEN + 2, dtype=torch.int32)
        self.toks[:len(ids)] = torch.tensor(ids, dtype=torch.int32)
        self.counts, self.res = z(VOCAB, dtype=torch.float32), z(2, 12, dtype=torch.float32)
        prm, self.flags = params(s)
        self.prm = torch.tensor(prm, dtype=torch.float32, device=eng.dev)
        self.seed = (s.seed if s.seed is not None else time.time_ns()) % 2**32
        self.brk = breakers(tok, eng.dev)


def tokenizer(path=None):
    from chrysalis.tok import load

    return load(path or os.path.join(ROOT, TOKENIZER))


@dataclass
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.98
    top_k: int = 0
    min_p: float = 0.0
    top_n_sigma: float = 0.0
    eta: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    stop_loops: bool = True
    max_tokens: int = 200
    seed: int | None = None
    stop: list[str] = field(default_factory=list)


PRESETS = {"faithful": dict(temperature=1.0, top_p=0.98),
           "creative": dict(temperature=1.5, top_p=1.0, top_n_sigma=2.0, dry_multiplier=0.8)}


@dataclass
class Step:
    token: int
    text: str
    prob: float
    top: list[tuple[str, float]]
    finish: str | None = None


ALTERNATIVES = 5


def params(s):
    dry = s.dry_multiplier > 0 and s.dry_base >= 1
    flags = (dry | (s.top_n_sigma > 0) << 1 | (0 < s.top_k < VOCAB) << 2 | (0 < s.top_p < 1) << 3 | (s.min_p > 0) << 4
             | (s.eta > 0) << 5 | bool(s.presence_penalty or s.frequency_penalty) << 6)
    return [s.temperature, s.top_k, s.top_p, min(s.min_p, 1.0), s.eta, s.top_n_sigma, s.presence_penalty,
            s.frequency_penalty, s.dry_multiplier, s.dry_base, s.dry_allowed_length, flags], flags


def breakers(tok, dev, chars="\n:\"*"):
    key = (id(tok), str(dev))
    if key not in _BREAKERS:
        _BREAKERS[key] = tok, torch.tensor([any(c in tok.decode([i], skip_special_tokens=False) for c in chars)
                                            for i in range(tok.get_vocab_size())], device=dev)
    return _BREAKERS[key][1]


_BREAKERS = {}


def looping(out, times=3, span=24, longest=64):
    n = len(out)
    for k in range(1, min(longest, n // times) + 1):
        m = max(span, times * k)
        if m <= n and out[-1] == out[-1 - k] and out[n - m:n - k] == out[n - m + k:]:
            return True
    return False


def generate(eng, tok, prompt, s: Sampling):
    ids, out, shown = tok.encode(prompt).ids[-(MAX_LEN - 1):], [], ""
    c, bos, n = Cache(eng, ids, s, tok), tok.token_to_id("<|bos|>"), len(ids)
    pending = [eng.prefill(c, ids)]
    for i in range(s.max_tokens):
        last = i == s.max_tokens - 1 or n + len(out) + 1 >= MAX_LEN
        if not last:
            pending.append(eng.step(c, n + i, (i + 1) % 2))
        host, ready = pending.pop(0)
        ready.synchronize()
        r = host.tolist()
        choice, prob, A = int(r[0]), r[1], ALTERNATIVES
        alts = [(tok.decode([int(j)], skip_special_tokens=False), v) for v, j in zip(r[2:2 + A], r[2 + A:])]
        finish = "stop" if choice == bos else "length" if last else None
        text = ""
        if choice != bos:
            out.append(choice)
            full = tok.decode(out)
            if not full.endswith("\ufffd"):
                text, shown = full[len(shown):], full
                hit = min((shown.find(x) for x in s.stop if x and x in shown), default=-1)
                if hit >= 0:
                    text, finish = text[:max(0, len(text) - (len(shown) - hit))], "stop"
            if not finish and s.stop_loops and looping(out):
                finish = "loop"
        yield Step(choice, text, prob, alts, finish)
        if finish:
            return


def warm(eng, tok=None):
    tok = tok or tokenizer()
    for prompt in ("".join(map(str, range(230))), "Hi"):
        for _ in generate(eng, tok, prompt, Sampling(max_tokens=2, stop_loops=False)):
            pass
