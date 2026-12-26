"""Size the immutable pools using the original seed and reference schedule."""
from collections import Counter

import numpy as np

from run import constants


def plan():
    t = constants("train.py")
    rng = np.random.default_rng(0)
    need = Counter()
    for step in range(760):
        ph, key = (
            ("bag", "BAG_MIX")
            if step < 152
            else ("tok", "MIX")
            if step < 418
            else ("decay_meta", "DECAY_MIX")
            if step < 646
            else ("decay", "DECAY_MIX")
        )
        w = t[key]
        p = np.array(list(w.values()), float)
        for _ in range(8):
            for i in rng.choice(len(p), 16, p=p / p.sum()):
                need[list(w)[i], ph] += 1
    return {
        n: {"val": 32, **{k: int(np.ceil(v * 1.04)) for (s, k), v in need.items() if s == n}}
        for n in sorted({n for n, _ in need})
    }
