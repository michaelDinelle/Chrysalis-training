"""Speed-run report (experiments/speedrun.sh): how much compute Chrysalis saves over plain at each size, and the verdict.

  python experiments/speedrun_report.py runs/speedrun                      # table + verdict
  python experiments/speedrun_report.py best runs/speedrun/384-plain-lr    # best learning rate among those runs

Compute multiplier = FLOPs plain spent on its full run / FLOPs Chrysalis needs to reach the same validation loss,
read off Chrysalis's own curve (its 1/4, 1/2 and full decays, interpolated in log-compute). 2.0x means Chrysalis
matches plain with half the compute. The 5090-hours multiplier is the same with GPU time in place of FLOPs.

Verdict rule, fixed before the runs:
  GO:        multiplier >= 1.3x at every size, not shrinking with size (640x10 >= 0.9 x 384x6), and Chrysalis ahead
             on CORE at 640x10 by more than twice the seed noise.
  NO-GO:     multiplier < 1.1x at 640x10, or shrinking fast (< 0.75 x 384x6): ablate one component at a time.
  otherwise: ambiguous; add 768x12.
"""
import glob
import json
import math
import os
import re
import statistics
import sys


def run(d):
    """Finished run -> dict(flops, tokens, val, tps); unfinished or missing -> None."""
    try:
        recs = [json.loads(line) for line in open(f"{d}/log.jsonl")]
    except FileNotFoundError:
        return None
    done = [r for r in recs if r.get("event") == "done"]
    vals = [r for r in recs if "val" in r]
    if not done or not vals:
        return None
    head = [r for r in recs if r.get("event") in ("start", "resume")][-1]
    tps = [r["tok_s"] for r in recs if "tok_s" in r and r["step"] > head["step"]]  # skip the compile step
    tok = done[-1]["tokens_seen"]
    return dict(flops=head["flops_per_token"] * tok, tokens=tok, val=vals[-1]["val"]["mean"],
                tps=statistics.median(tps) if tps else None)


def core(d):
    try:
        return float(open(f"{d}/core.log").read().split("\nCORE")[-1])
    except (FileNotFoundError, ValueError):
        return None


def lrs(prefix):
    """{lr string: run} for the finished runs PREFIX<lr> (not their branches, seeds or controls)."""
    out = {}
    for d in glob.glob(prefix + "*"):
        m = re.fullmatch(re.escape(prefix) + r"([0-9.]+)", d)
        if m and run(d):
            out[m.group(1)] = run(d)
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
    found = lrs(sys.argv[2])
    print(min(found, key=lambda lr: found[lr]["val"]))
    raise SystemExit

R = sys.argv[1]
# speedrun30.sh trains both architectures at once, so logged tok/s are shared-GPU numbers. The GPU-hours multiplier
# then uses solo speeds measured with FP8 + compile (2026-09-30), known at 512x8 only.
concurrent = os.path.exists(f"{R}/.concurrent")
SOLO = {512: {"plain": 358e3, "chrysalis": 183e3}}
print(f"{'size':<8}{'plain':>8}{'chrys':>8}{'gap':>8}{'x FLOPs':>10}{'x 5090-h':>10}{'CORE plain':>12}{'CORE chrys':>12}"
      f"{'tok/s plain':>13}{'tok/s chrys':>13}")
mult, cores = {}, {}
for w in (384, 512, 640):
    mains = {a: lrs(f"{R}/{w}-{a}-lr") for a in ("plain", "chrysalis")}
    if not all(mains.values()):
        continue
    best = {a: min(m, key=lambda lr: m[lr]["val"]) for a, m in mains.items()}
    name = {a: f"{R}/{w}-{a}-lr{best[a]}" for a in best}
    main = {a: mains[a][best[a]] for a in best}
    curve = {a: [main[a]] + [r for r in map(run, glob.glob(name[a] + "-at*")) if r] for a in best}
    if len(curve["chrysalis"]) < 2:
        continue
    row = []
    tps = {a: SOLO.get(w, {}).get(a) if concurrent else main[a]["tps"] for a in best}
    for key in ("flops", "hours"):
        if key == "hours" and None in tps.values():
            row.append("n/a ")
            continue
        c_plain = main["plain"]["flops"] if key == "flops" else main["plain"]["tokens"] / tps["plain"]
        pts = [(r["flops"] if key == "flops" else r["tokens"] / tps["chrysalis"], r["val"]) for r in curve["chrysalis"]]
        c, extra = cost_to_reach(pts, main["plain"]["val"])
        row.append(f"{c_plain / c:.2f}{'*' if extra else ' '}")
        if key == "flops":
            mult[w] = c_plain / c
    cores[w] = {a: core(name[a]) for a in best}
    fmt = lambda x: "-" if x is None else f"{x:.4f}"
    print(f"{w}x{w // 64:<5}{main['plain']['val']:8.4f}{main['chrysalis']['val']:8.4f}"
          f"{main['plain']['val'] - main['chrysalis']['val']:+8.4f}{row[0]:>10}{row[1]:>10}"
          f"{fmt(cores[w]['plain']):>12}{fmt(cores[w]['chrysalis']):>12}"
          f"{main['plain']['tps'] or 0:>13,.0f}{main['chrysalis']['tps'] or 0:>13,.0f}")
    for a in best:
        if best[a] in ("0.002", "0.032"):
            print(f"  note: {a}'s best learning rate {best[a]} is at the edge of the bracket")
print("  gap = plain minus Chrysalis validation loss (positive: Chrysalis better). * = extrapolated beyond the curve.")
if concurrent:
    print("  both architectures trained at once: tok/s columns are shared-GPU; x 5090-h uses solo speeds (512x8 only)")

# Controls at 384x6: seed noise and the plain model's FP8 cost.
noise_val, noise_core = [], []
for a in ("plain", "chrysalis"):
    m = lrs(f"{R}/384-{a}-lr")
    if not m:
        continue
    lr = min(m, key=lambda k: m[k]["val"])
    s = run(f"{R}/384-{a}-lr{lr}-seed1")
    if s:
        noise_val.append(abs(s["val"] - m[lr]["val"]))
        c0, c1 = core(f"{R}/384-{a}-lr{lr}"), core(f"{R}/384-{a}-lr{lr}-seed1")
        if c0 is not None and c1 is not None:
            noise_core.append(abs(c0 - c1))
    if a == "plain" and run(f"{R}/384-plain-lr{lr}-bf16"):
        d = m[lr]["val"] - run(f"{R}/384-plain-lr{lr}-bf16")["val"]
        print(f"FP8 cost to plain at 384x6: {d:+.4f} validation loss (seed noise {max(noise_val or [0]):.4f})")
if noise_val:
    print(f"seed noise at 384x6: validation loss {max(noise_val):.4f}, CORE {max(noise_core or [0]):.4f}")

if len(mult) < 3 and {384, 512} <= set(mult):  # the 30-minute run (experiments/speedrun30.sh), fixed beforehand
    m384, m512 = mult[384], mult[512]
    if m512 >= 1.5 and m512 >= 0.9 * m384:
        print(f"verdict (30-minute run): ON TRACK. {m384:.2f}x -> {m512:.2f}x compute saved. Next: 3 sizes + CORE")
    elif m512 < 1.1 or m512 < 0.75 * m384:
        print(f"verdict (30-minute run): OFF TRACK ({m384:.2f}x -> {m512:.2f}x). Next: ablate one part at a time")
    else:
        print(f"verdict (30-minute run): TOO CLOSE ({m384:.2f}x -> {m512:.2f}x). Next: the full run decides")
elif len(mult) < 3:
    print(f"verdict: pending ({len(mult)} of 3 sizes done)")
else:
    m384, m640 = mult[384], mult[640]
    c = cores[640]
    core_ok = None not in c.values() and c["chrysalis"] - c["plain"] > 2 * max(noise_core or [0])
    if min(mult.values()) >= 1.3 and m640 >= 0.9 * m384 and core_ok:
        print(f"verdict: GO. Chrysalis saves {m384:.2f}x -> {mult[512]:.2f}x -> {m640:.2f}x compute and leads on CORE")
    elif m640 < 1.1 or m640 < 0.75 * m384:
        print(f"verdict: NO-GO as is ({m384:.2f}x -> {m640:.2f}x). Ablate one component at a time at 512x8")
    else:
        print(f"verdict: ambiguous ({m384:.2f}x -> {mult[512]:.2f}x -> {m640:.2f}x; CORE lead {core_ok}). Add 768x12")
