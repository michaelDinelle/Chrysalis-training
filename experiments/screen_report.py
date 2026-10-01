"""Screen report (experiments/screen.sh, research/10 §5): does each lever beat the current recipe, at every size?

  python experiments/screen_report.py runs/screens

Each arm is compared with the baseline at its size (the 12-layer growth arms with the 12-layer fixed-depth arm):
- multiplier: for each baseline evaluation in the stable phase, the training FLOPs the arm needed to reach the same
  validation loss, read off its own curve in log-compute. FLOPs are summed step by step, so depth growth's smaller
  model before the growth costs less. Validation loss is the mean over the baseline's sources, so arms with other
  data mixes are measured on the same text.
- the decayed finals: validation loss, CORE, answer loss and the knowledge / reading / reasoning slices.
- noise: two standard deviations of the three baseline seeds at 384x6, for every size (the pre-registered protocol).
Pass rules (research/10 §5) are applied at the end; a lever counts only if it passes at all three sizes.

  python experiments/screen_report.py survivors runs/screens 384   # the arms that go on to the next size

Successive halving (pre-registered): an arm goes on to the next size if, at this size, it is ahead of its control on
its own measure and no worse beyond noise elsewhere: superposition (the better bag) and growth on the compute
multiplier (> 1); NITP, 64 experts, reasoning and knowledge data on answer loss (overall, knowledge, reasoning,
knowledge and reading); MoME if no worse than Engram; no-memory only while memory still helps (else memory has
failed); learning rate 0.004 always (the optimum tends to fall with size), 0.016 only if it beats 0.008.
"""
import glob
import json
import math
import os
import re
import statistics
import sys

SIZES = (384, 512, 640)
SLICES = ("knowledge", "reading", "reasoning")


def load(d):
    """A finished run: stable-phase (FLOPs, val) points and its decayed final scores; None if unfinished."""
    try:
        recs = [json.loads(line) for line in open(f"{d}/log.jsonl")]
    except FileNotFoundError:
        return None
    start = next((r for r in recs if r.get("event") == "start"), None)
    if start is None or not any(r.get("event") == "done" for r in recs):
        return None
    a = start["args"]
    fpt = {start["step"]: start["flops_per_token"]}  # FLOPs per position from that step on
    fpt.update({r["step"]: r["flops_per_token"] for r in recs if r.get("event") == "grow"})
    marks = sorted(fpt)

    def flops(s):  # training FLOPs through step s's update
        total = 0.0
        for i, m in enumerate(marks):
            end = marks[i + 1] if i + 1 < len(marks) else s + 1
            total += fpt[m] * max(0, min(end, s + 1) - m) * a["batch_tokens"]
        return total

    base_sources = [kv.split("=")[0] for kv in (BASE_MIX + "," + BASE_DECAY).split(",")]
    vals = [(r["step"], statistics.mean(r["val"][n] for n in dict.fromkeys(base_sources))) for r in recs if "val" in r]
    decay = start["decay_start"] if "decay_start" in start else start["steps"] * (1 - a["decay_frac"])
    tst_end = next((r["step"] for r in recs if r.get("event") == "tst_end"), 0)
    stable = [(flops(s), v) for s, v in vals if max(a["warmup"], tst_end) <= s < decay]
    last = [r["val"] for r in recs if "val" in r][-1]
    out = dict(stable=stable, final=vals[-1][1], web=statistics.mean(last[n] for n in ("dclm", "ew_hq")))
    out.update(core_scores(d))
    return out


def core_scores(d):
    try:
        text = open(f"{d}/core.log").read()
    except FileNotFoundError:
        return {}
    out = {}
    for m in re.finditer(r"^SLICE (\w+) ([-0-9.]+) answer loss ([-0-9.]+)", text, re.M):
        out[m.group(1)], out[m.group(1) + " answer"] = float(m.group(2)), float(m.group(3))
    for key, label in (("core", "CORE"), ("answer", "ANSWER_LOSS")):
        m = re.search(rf"^{label} ([-0-9.]+)", text, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def cost_to_reach(points, loss):
    """Cost at which a (cost, loss) curve first reaches `loss`, log-linear between points; True if extrapolated."""
    pts = sorted(points)
    segs = list(zip(pts, pts[1:]))
    seg = next(((a, b) for a, b in segs if min(a[1], b[1]) <= loss <= max(a[1], b[1])), None)
    extrapolated = seg is None
    if extrapolated:
        seg = segs[0] if loss > pts[0][1] else segs[-1]
    (c0, l0), (c1, l1) = seg
    t = (l0 - loss) / (l0 - l1) if l0 != l1 else 0.0
    return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0))), extrapolated


def multiplier(base, arm):
    if len(arm["stable"]) < 2 or not base["stable"]:
        return None, False
    cost, loss = base["stable"][-1]
    need, extra = cost_to_reach(arm["stable"], loss)
    return cost / need, extra


R = sys.argv[2] if sys.argv[1] == "survivors" else sys.argv[1]
script = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "screen.sh")).read()
BASE_MIX = re.search(r'^MIX="([^"]+)"', script, re.M).group(1)
BASE_DECAY = re.search(r'^DECAY="([^"]+)"', script, re.M).group(1)
runs = {os.path.basename(d): r for d in glob.glob(f"{R}/*") if os.path.isdir(d) and (r := load(d))}

if sys.argv[1] == "survivors":  # only the list goes to stdout
    real_stdout, sys.stdout = sys.stdout, open(os.devnull, "w")

seeds = [runs[n] for n in ("384-base", "384-base-seed1", "384-base-seed2") if n in runs]
METRICS = ("final", "core", "answer", *SLICES, *(s + " answer" for s in SLICES))
noise = {k: 2 * statistics.stdev(r[k] for r in seeds) for k in METRICS if len(seeds) == 3 and all(k in r for r in seeds)}
if "384-base-rerun" in runs and "384-base" in runs:  # what pairing leaves: two runs with the same seed and data order
    print("paired noise at 384x6 (the baseline run twice, seed 0): "
          + ", ".join(f"{k} {abs(runs['384-base-rerun'][k] - runs['384-base'][k]):.4f}" for k in METRICS
                      if k in runs["384-base"] and k in runs["384-base-rerun"]))
print("noise floor (2 sd of 3 baseline seeds at 384x6): "
      + (", ".join(f"{k} {v:.4f}" for k, v in noise.items()) if noise else "not yet (needs 3 seeds)"))

ARMS = {  # arm suffix -> (what it tests, its control)
    "know": ("knowledge and reading data in the decay", "base"),
    "know-rep": ("the same knowledge share, each fact seen ~4 times", "base"),
    "reason": ("20% reasoning data", "base"),
    "tst4": ("token superposition, bag 4", "base"), "tst6": ("token superposition, bag 6", "base"),
    "tst8": ("token superposition, bag 8", "base"),
    "fixed12": ("12 layers, fixed (deeper, narrower)", "base"),
    "grow50": ("depth growth at 50%", "fixed12"), "grow70": ("depth growth at 70%", "fixed12"),
    "e64": ("64 experts", "base"), "nomem": ("no n-gram memory", "base"),
    "mome": ("MoME memory instead of Engram", "base"),
    "nitp": ("NITP auxiliary loss", "base"),
    "lr0.004": ("learning rate 0.004", "base"), "lr0.016": ("learning rate 0.016", "base"),
}
better = {"final": -1, "answer": -1, "core": 1, **{s: 1 for s in SLICES}, **{s + " answer": -1 for s in SLICES}}
results = {}  # arm -> size -> {metric: delta (positive = better)}, "mult"
for suffix, (what, ctrl) in ARMS.items():
    print(f"\n{what}  ({suffix} vs {ctrl})")
    for w in SIZES:
        arm, base = runs.get(f"{w}-{suffix}"), runs.get(f"{w}-{ctrl}")
        if not arm or not base:
            continue
        m, extra = multiplier(base, arm)
        d = {k: better[k] * (arm[k] - base[k]) for k in better if k in arm and k in base}
        d["mult"] = m
        if arm.get("web") is not None and base.get("web") is not None:
            d["web"] = arm["web"] - base["web"]
        results.setdefault(suffix, {})[w] = d
        sig = lambda k: "*" if k in noise and abs(d.get(k, 0)) > noise[k] else " "  # noqa: E731
        print(f"  {w}: multiplier {'-' if m is None else f'{m:.2f}x'}{'(extrapolated)' if extra else ''}  "
              + "  ".join(f"{k} {d[k]:+.4f}{sig(k)}" for k in ("final", "core", "answer", *SLICES) if k in d))
print("\n  deltas: positive = the arm is better; * = beyond the noise floor")


if sys.argv[1] == "survivors":
    sys.stdout = real_stdout
    w = int(sys.argv[3])
    n = lambda k: noise.get(k, 0.0)  # noqa: E731
    d = lambda a: results.get(a, {}).get(w, {})  # noqa: E731
    up = []
    tst = [a for a in ("tst4", "tst6", "tst8") if (d(a).get("mult") or 0) > 1.0 and d(a).get("answer", -1) > -n("answer")]
    if tst:
        up.append(max(tst, key=lambda a: d(a)["mult"]))
    grow = [a for a in ("grow50", "grow70") if (d(a).get("mult") or 0) > 1.0]
    if grow or (d("fixed12").get("mult") or 0) > 1.0:
        up += ["fixed12", *grow]
    if d("nitp").get("answer", -1) > 0 and d("nitp").get("final", -1) > -n("final"):
        up.append("nitp")
    if (d("know").get("knowledge answer", -1) + d("know").get("reading answer", -1)) / 2 > 0:
        up += ["know", "know-rep"]
    if d("reason").get("reasoning answer", -1) > 0 and d("reason").get("knowledge answer", -1) > -n("knowledge answer"):
        up.append("reason")
    if d("e64").get("knowledge answer", -1) > 0:
        up.append("e64")
    if d("mome").get("knowledge answer", -9) > -n("knowledge answer") and d("mome").get("final", -9) > -n("final"):
        up.append("mome")
    if d("nomem").get("knowledge answer", 1) < 0:
        up.append("nomem")
    up.append("lr0.004")
    if d("lr0.016").get("final", -1) > 0:
        up.append("lr0.016")
    print(" ".join(up))
    raise SystemExit


def beats(suffix, k):  # beyond noise, in the right direction, at every size
    r = results.get(suffix, {})
    return len(r) == 3 and k in noise and all(r[w].get(k, -1) > noise[k] for w in SIZES)


def no_worse(suffix, k):
    r = results.get(suffix, {})
    return len(r) == 3 and k in noise and all(r[w].get(k, 0) > -noise[k] for w in SIZES)


def mults(suffix):
    r = results.get(suffix, {})
    return [r[w]["mult"] for w in SIZES] if len(r) == 3 and all(r[w]["mult"] for w in SIZES) else None


print("\nverdicts (research/10 §5):")
tst = next((s for s in ("tst6", "tst4", "tst8") if mults(s)), None)
checks = {
    "knowledge data": beats("know", "knowledge") and beats("know", "reading") and no_worse("know", "core")
    and all(results["know"][w].get("web", 1) <= 0.01 for w in SIZES),
    "reasoning data": beats("reason", "reasoning") and no_worse("reason", "knowledge"),
    "token superposition": bool(tst) and min(mults(tst)) >= 1.3 and mults(tst)[2] >= 0.9 * mults(tst)[0]
    and no_worse(tst, "core"),
    "depth growth": any(mults(s) and mults(s)[0] >= 1.15 and mults(s)[2] >= mults(s)[0] for s in ("grow50", "grow70")),
    "64 experts": beats("e64", "knowledge"),
    "n-gram memory (vs none)": all(-results.get("nomem", {}).get(w, {}).get("knowledge", 0) > noise.get("knowledge", 9)
                                   for w in SIZES) and len(results.get("nomem", {})) == 3,
    "NITP": beats("nitp", "answer") or beats("nitp", "core"),
    "MoME (vs Engram)": no_worse("mome", "knowledge") and all(results["mome"][w].get("final", -1) >= 0 for w in SIZES),
    "learning rate 0.008 transfers": all(results.get(s, {}).get(w, {}).get("final", 1) <= 0 for s in ("lr0.004", "lr0.016")
                                         for w in SIZES) and all(len(results.get(s, {})) == 3 for s in ("lr0.004", "lr0.016")),
}
for name, ok in checks.items():
    print(f"  {name:<32} {'PASS' if ok else 'no (or not finished)'}")
