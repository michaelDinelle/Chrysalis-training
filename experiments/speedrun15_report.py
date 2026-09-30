"""15-minute speed run report (experiments/speedrun15.sh): is Chrysalis ready to scale?

  python experiments/speedrun15_report.py runs/speedrun15
  python experiments/speedrun15_report.py best runs/speedrun15/384-plain-lr   # best learning rate among those runs

Compute multiplier: both architectures run the identical step schedule and are evaluated every 1/8 of it. For each
plain evaluation in the stable phase (warmup excluded), the training FLOPs Chrysalis needed to reach the same
validation loss, read off its own curve in log-compute: 2.0x = same loss for half the compute. The decayed finals are
compared directly, on validation loss and on CORE answer loss (mean loss on the correct continuations of the 22
tasks), so a gain that shows up on web text but not on benchmark answers is caught.

Verdict, fixed before each run:
  two sizes (384x6, 512x8):
    READY TO SCALE: multiplier >= 1.5x at both sizes and not shrinking (512x8 >= 0.9 x 384x6), and Chrysalis ahead
                    on final validation loss and on answer loss at both sizes.
    NOT READY:      multiplier < 1.1x at 512x8, or behind on answer loss at 512x8.
  three sizes (+640x10, added after the two-size run came back borderline at 1.79x -> 1.58x):
    READY TO SCALE: multiplier >= 1.5x at every size, 640x10 >= 0.9 x 512x8 (the slide has stopped), and ahead on
                    final validation and answer loss at every size.
    NOT READY:      multiplier < 1.2x at 640x10, or behind on answer loss at 640x10.
  otherwise:        BORDERLINE.
"""
import glob
import json
import math
import re
import statistics
import sys


def load(d):
    try:
        recs = [json.loads(line) for line in open(f"{d}/log.jsonl")]
    except FileNotFoundError:
        return None
    head = next((r for r in recs if r.get("event") == "start"), None)
    if head is None or not any(r.get("event") == "done" for r in recs):
        return None
    a = head["args"]
    steps, tokens_per_step = head["steps"], a["batch_tokens"]
    decay, warm = int(steps * (1 - a["decay_frac"])), a["warmup"]
    flops = lambda s: head["flops_per_token"] * (s + 1) * tokens_per_step  # evaluated after step s's update
    vals = [(r["step"], r["val"]["mean"]) for r in recs if "val" in r]
    tps = [r["tok_s"] for r in recs if "tok_s" in r and r["step"] > 0]
    return dict(stable=[(flops(s), v) for s, v in vals if warm <= s < decay], final=vals[-1][1],
                answer=answer_loss(d), tps=statistics.median(tps) if tps else 0)


def answer_loss(d):
    try:
        return float(open(f"{d}/core.log").read().split("\nANSWER_LOSS")[-1])
    except (FileNotFoundError, ValueError):
        return None


def runs(prefix):
    """{lr: run} for finished runs named PREFIX<lr>."""
    out = {}
    for d in glob.glob(prefix + "*"):
        m = re.fullmatch(re.escape(prefix) + r"([0-9.]+)", d)
        if m and load(d):
            out[m.group(1)] = load(d)
    return out


def cost_to_reach(points, loss):
    """Cost at which a (cost, loss) curve reaches `loss`, log-linear between points; True if extrapolated."""
    pts = sorted(points)
    segs = list(zip(pts, pts[1:]))
    seg = next(((a, b) for a, b in segs if min(a[1], b[1]) <= loss <= max(a[1], b[1])), None)
    extrapolated = seg is None
    if extrapolated:
        seg = segs[0] if loss > pts[0][1] else segs[-1]
    (c0, l0), (c1, l1) = seg
    t = (l0 - loss) / (l0 - l1) if l0 != l1 else 0.0
    return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0))), extrapolated


if sys.argv[1] == "best":
    found = runs(sys.argv[2])
    print(min(found, key=lambda lr: found[lr]["final"]))
    raise SystemExit

R = sys.argv[1]
fmt = lambda x, f="{:.3f}": "-" if x is None else f.format(x)
print(f"{'size':<8}{'multiplier over the run':<30}{'final val loss':<26}{'answer loss':<26}tok/s (shared GPU)")
mult, final_gap, answer_gap = {}, {}, {}
for w in (384, 512, 640):
    arms = {}
    for a in ("plain", "chrysalis"):
        found = runs(f"{R}/{w}-{a}-lr")
        if found:
            arms[a] = found[min(found, key=lambda lr: found[lr]["final"])]
    if len(arms) < 2 or len(arms["chrysalis"]["stable"]) < 2:
        continue
    p, c = arms["plain"], arms["chrysalis"]
    ms = []
    for cost, loss in p["stable"]:
        need, extra = cost_to_reach(c["stable"], loss)
        ms.append((cost / need, extra))
    mult[w] = ms[-1][0]
    final_gap[w] = p["final"] - c["final"]
    answer_gap[w] = None if None in (p["answer"], c["answer"]) else p["answer"] - c["answer"]
    curve = " ".join(f"{m:.2f}{'*' if e else ''}" for m, e in ms)
    print(f"{w}x{w // 64:<5}{curve:<30}{p['final']:.3f} / {c['final']:.3f} ({final_gap[w]:+.3f})    "
          f"{fmt(p['answer'])} / {fmt(c['answer'])} ({fmt(answer_gap[w], '{:+.3f}')})    "
          f"{p['tps']:,.0f} / {c['tps']:,.0f}")
print("  multiplier: Chrysalis's compute advantage at each plain checkpoint, early to late (* = extrapolated).")
print("  loss pairs are plain / Chrysalis; gaps are plain minus Chrysalis (positive = Chrysalis better).")

if set(mult) == {384, 512, 640}:
    ahead = all(final_gap[w] > 0 and (answer_gap[w] or 0) > 0 for w in mult) and None not in answer_gap.values()
    trend = " -> ".join(f"{mult[w]:.2f}x" for w in (384, 512, 640))
    if min(mult.values()) >= 1.5 and mult[640] >= 0.9 * mult[512] and ahead:
        print(f"verdict: READY TO SCALE. {trend} at 384x6 / 512x8 / 640x10, ahead on validation and answer loss")
    elif mult[640] < 1.2 or (answer_gap[640] is not None and answer_gap[640] <= 0):
        print(f"verdict: NOT READY. {trend}; answer-loss gap at 640x10 {fmt(answer_gap[640], '{:+.3f}')}")
    else:
        print(f"verdict: BORDERLINE. {trend}; answer-loss gaps "
              + " / ".join(fmt(answer_gap[w], '{:+.3f}') for w in (384, 512, 640)))
elif set(mult) != {384, 512}:
    print(f"verdict: incomplete ({len(mult)} sizes finished)")
else:
    ahead = all(final_gap[w] > 0 and (answer_gap[w] or 0) > 0 for w in mult) and None not in answer_gap.values()
    trend = f"{mult[384]:.2f}x at 384x6 -> {mult[512]:.2f}x at 512x8"
    if min(mult.values()) >= 1.5 and mult[512] >= 0.9 * mult[384] and ahead:
        print(f"verdict: READY TO SCALE. {trend}, ahead on validation and benchmark answer loss at both sizes")
    elif mult[512] < 1.1 or (answer_gap[512] is not None and answer_gap[512] <= 0):
        print(f"verdict: NOT READY. {trend}; answer-loss gap at 512x8 {fmt(answer_gap[512], '{:+.3f}')}")
    else:
        print(f"verdict: BORDERLINE. {trend}; answer-loss gaps {fmt(answer_gap[384], '{:+.3f}')} / "
              f"{fmt(answer_gap[512], '{:+.3f}')}")
