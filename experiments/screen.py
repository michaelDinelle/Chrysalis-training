"""Screens for the next Chrysalis (research/10 §5), scheduled for wall-clock on one GPU. Run on the GPU box:

  python experiments/screen.py          # repo root; re-runnable: finished runs and scores are skipped

The arms, sizes and budgets are experiments/screen.sh's (its job() trains and scores one run; this script decides
what runs when). One queue across all three sizes:
- the 512 and 640 baselines start as soon as memory allows: they are the long poles;
- an arm goes on to the next size the moment its own result is in and passes the pre-registered rule
  (experiments/screen_report.py survivors), instead of waiting for the whole size to finish;
- jobs are packed by free GPU memory (a new job's estimate is reserved until it has reached its peak) in the order
  that unblocks the most: the 512 baseline, the 384 arms, the 512 arms, the 640 baseline, the 640 arms. Runs already
  in flight (e.g. from screen.sh) are counted, not restarted; a job that fails twice is left out.
Report: python experiments/screen_report.py runs/screens
"""
import os
import re
import subprocess
import sys
import time

R = "runs/screens"
SIZES = (384, 512, 640)
ALL = "base-rerun base-seed1 base-seed2 tst4 tst8 nitp e64 mome nomem reason fixed12 grow50 grow70 lr0.004 lr0.016 know know-rep".split()
GB = {384: 8, 512: 12, 640: 12}  # peak memory of one run (384 measured; 640 at 8k-token micro-batches)
WARMUP_S = 240  # a new job's memory is reserved until it has compiled and reached its peak
started = {}  # name -> (process, start time, reserved GB)
failures = {}


def done(name):
    return os.path.exists(f"{R}/{name}/core.log") and "CORE" in open(f"{R}/{name}/core.log").read()


def need(w, arm):
    return GB[w] * (1.4 if arm in ("fixed12", "grow50", "grow70") else 1.3 if arm == "e64" else 1.0)


def in_flight(name):  # a run some other driver started: its training or scoring output changed in the last 5 minutes
    return any(os.path.exists(f) and time.time() - os.path.getmtime(f) < 300 for f in (f"{R}/{name}.out", f"{R}/{name}/core.log"))


def free_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0]) / 1024


def survivors(w):
    out = subprocess.run([sys.executable, "experiments/screen_report.py", "survivors", R, str(w)], capture_output=True, text=True)
    return out.stdout.split()


def wanted():
    """(size, arm) jobs that should exist now: every arm at 384, the baselines everywhere, survivors one size up."""
    jobs = [(384, a) for a in ["base", *ALL]] + [(512, "base"), (640, "base")]
    for w, nxt in ((384, 512), (512, 640)):
        jobs += [(nxt, a) for a in survivors(w)]
    # the decay-phase arms start from their baseline's state at the decay: not before it exists
    return [(w, a) for w, a in jobs if a not in ("know", "know-rep") or os.path.exists(f"{R}/{w}-base/ckpt/pre_decay/meta.json")]


def launch(w, arm):
    name = f"{w}-{arm}"
    log = open(f"{R}/{name}.job.log", "a")
    p = subprocess.Popen(["bash", "-c", f"source experiments/screen.sh --functions; job {w} {arm}"], stdout=log,
                         stderr=subprocess.STDOUT)
    started[name] = (p, time.time(), need(w, arm))
    print(f"{time.strftime('%H:%M')} start {name}", flush=True)


os.makedirs(R, exist_ok=True)
while True:
    for name, (p, _, _) in list(started.items()):
        if p.poll() is not None:
            if not done(name):
                failures[name] = failures.get(name, 0) + 1
            print(f"{time.strftime('%H:%M')} {'done' if done(name) else 'ended without a score'} {name}", flush=True)
            del started[name]
    jobs = [(w, a) for w, a in wanted() if not done(f"{w}-{a}") and failures.get(f"{w}-{a}", 0) < 2]
    todo = [(w, a) for w, a in jobs if f"{w}-{a}" not in started and not in_flight(f"{w}-{a}")]
    if not todo and not started and not any(in_flight(f"{w}-{a}") for w, a in jobs):
        break
    reserved = sum(gb for _, t, gb in started.values() if time.time() - t < WARMUP_S)
    order = lambda j: {(512, True): 0, (384, False): 1, (384, True): 1, (512, False): 2, (640, True): 3}.get(  # noqa: E731
        (j[0], j[1] == "base"), 4)
    for w, a in sorted(todo, key=order):
        if free_gb() - reserved >= need(w, a) + 1.5:
            launch(w, a)
            reserved += need(w, a)
    time.sleep(20)
subprocess.run(f"{sys.executable} experiments/screen_report.py {R} | tee {R}/report.txt", shell=True)
print("all screens finished", flush=True)
