"""Final validation loss per run (and per source): python experiments/summarize.py runs/a-lr-*"""
import json
import sys

rows = []
for run in sys.argv[1:]:
    recs = [json.loads(line) for line in open(f"{run}/log.jsonl")]
    vals = [r for r in recs if "val" in r]
    steps = [r for r in recs if "tok_s" in r]
    if not vals:
        continue
    v = vals[-1]
    ema = v.get("val_ema")
    best = ema if ema and ema["mean"] < v["val"]["mean"] else v["val"]
    rows.append((best["mean"], run, v["step"], v["val"]["mean"], ema["mean"] if ema else float("nan"), best,
                 steps[-1]["tok_s"] if steps else 0))
names = [k for k in rows[0][5] if k != "mean"] if rows else []
print(f"{'run':<22}{'step':>6}{'val':>8}{'ema':>8}  " + "".join(f"{n:>11}" for n in names) + f"{'tok/s':>9}")
for _, run, step, raw, ema, best, tps in sorted(rows):  # per-source columns: whichever of raw / EMA is better
    print(f"{run.split('/')[-1]:<22}{step:>6}{raw:8.3f}{ema:8.3f}  " + "".join(f"{best[n]:11.3f}" for n in names) + f"{tps:9d}")
