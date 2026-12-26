"""Fixed timing contract. No experiment parameters live here."""

import time

SECONDS = 300
COLD = 11
BATCH = 262144
BAG = 8
BAG_END = 0.20
DECAY_START = 0.55
META_END = 0.85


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
