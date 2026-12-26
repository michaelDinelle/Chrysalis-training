"""Shared training schedule and data mix. Safe to import without PyTorch."""

import time

SECONDS = 300
COLD = 11
BATCH = 262144
BAG = 8
BAG_END = 0.20
DECAY_START = 0.55
META_END = 0.85

MIX = dict(
    climbmix=0.2,
    dclm=0.16,
    finephrase_faq=0.04,
    finephrase_tutorial=0.04,
    finephrase_table=0.05,
    finephrase_math=0.05,
    ufw_qa=0.07,
    finepdfs=0.07,
    math=0.08,
    tpt=0.04,
    code_py=0.08,
    code=0.07,
    reason_web=0.015,
    reason_omi2=0.015,
    reason_stem=0.008,
    reason_nmath=0.006,
    reason_ncode=0.006,
)
BAG_MIX = dict(
    climbmix=0.2,
    dclm=0.16,
    finephrase_faq=0.04,
    finephrase_tutorial=0.04,
    finephrase_table=0.05,
    finephrase_math=0.05,
    ufw_qa=0.07,
    finepdfs=0.07,
    math=0.12,
    code=0.15,
    reason_web=0.015,
    reason_omi2=0.015,
    reason_stem=0.008,
    reason_nmath=0.006,
    reason_ncode=0.006,
)
DECAY_MIX = dict(
    climbmix=0.1,
    dclm=0.1,
    finephrase_faq=0.03,
    finephrase_tutorial=0.03,
    finephrase_table=0.03,
    finephrase_math=0.04,
    ufw_qa=0.05,
    finepdfs=0.1,
    math=0.1,
    code_py=0.10,
    code=0.08,
    tpt=0.06,
    reason_web=0.03,
    reason_omi2=0.03,
    reason_stem=0.02,
    reason_nmath=0.02,
    reason_ncode=0.02,
    nemo_mc=0.02,
    nemo_gen=0.02,
    nemo_fact=0.02,
)
MIXES = {"bag": BAG_MIX, "tok": MIX, "decay_meta": DECAY_MIX, "decay": DECAY_MIX}


def phase(progress):
    if progress < BAG_END:
        return "bag"
    if progress < DECAY_START:
        return "tok"
    return "decay_meta" if progress < META_END else "decay"


class Clock:
    def __init__(self, synchronize, now=time.perf_counter):
        self.sync, self.now = synchronize, now
        self.steps = self.elapsed = self.previous = 0
        self.origin = None

    def begin(self):
        if self.elapsed >= SECONDS:
            raise RuntimeError("budget exhausted")
        self.sync()
        if self.steps == COLD:
            self.origin = self.now()
        return self.elapsed / SECONDS

    def finish(self):
        self.sync()
        self.steps += 1
        self.previous = self.elapsed
        if self.origin is not None:
            self.elapsed = self.now() - self.origin
        return self.elapsed >= SECONDS
