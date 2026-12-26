import gc
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from chrysalis import model as architecture
from chrysalis.model import TOKENIZER, Seq
from chrysalis.tok import load as load_tokenizer

DEVICE = torch.device("cuda")
TRAIN = "data/train"
BUDGET, SEQ = 16384, 2048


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


@torch.no_grad()
def forward_packed(model, pack, prefix=None, chunk=256, *, track_hits=True):
    tokens, rows, targets, cu, pos, parent = (
        pack.tokens,
        pack.rows,
        pack.targets,
        pack.cu,
        pack.pos,
        pack.parent,
    )
    pad, extra = -len(tokens) % 256, -len(rows) % chunk
    tokens, cu, pos, parent = (
        tokens + [0] * pad,
        cu + [cu[-1] + pad] * bool(pad),
        pos + list(range(pad)),
        parent + [-1] * bool(pad),
    )
    rows, targets = rows + [0] * extra, targets + [0] * extra
    idx, cu = torch.tensor(tokens, device=DEVICE), torch.tensor(cu)
    seq = Seq(
        cu.int().to(DEVICE),
        cu.to(DEVICE),
        torch.tensor(pos, device=DEVICE),
        int((cu[1:] - cu[:-1]).max()),
        cu_cpu=cu,
        parent=parent if pack.share else None,
        prefix=prefix,
    )
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
        h = model.trunk(idx, seq)
    mix = model.mixture(h, idx, seq)
    rows, targets = torch.tensor(rows, device=DEVICE), torch.tensor(targets, device=DEVICE)
    losses, hits = [], []
    for a in range(0, len(rows), chunk):
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            logits = model.logits(h[rows[a : a + chunk]])
        logits = mix(logits, rows[a : a + chunk])
        t = targets[a : a + chunk]
        losses.append(F.cross_entropy(logits, t, reduction="none"))
        if track_hits:
            hits.append(logits.argmax(-1) == t)
    n = sum(pack.sizes)
    losses = torch.cat(losses)[:n].cpu().split(pack.sizes)
    hit_flags = [bool(x.all()) for x in torch.cat(hits)[:n].cpu().split(pack.sizes)] if track_hits else [None] * len(losses)
    del h, seq, logits, mix
    return [x.mean().item() for x in losses], hit_flags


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


def load(path, arch=architecture):
    from safetensors.torch import load_file

    meta = json.load(open(os.path.join(path, "meta.json")))
    model = arch.Model(arch.saved_config(meta["config"])).eval()
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
    model.merge()
    for m in model.modules():
        if isinstance(m, arch.MoE):
            m.sync()
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.to(torch.bfloat16)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
    model = model.to(DEVICE)
    gc.collect()
    return model, meta


if __name__ == "__main__":
    model, meta = load("final")
    value = validation(model, load_tokenizer(TOKENIZER))
    print(json.dumps(dict(step=meta["step"], val_bpb=value), allow_nan=False))
