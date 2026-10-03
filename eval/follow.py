"""Follow a training run from the Mac: copy each checkpoint the box keeps for it (rental/keep.sh) as it appears, score
it with the eval suite (eval/core.py suite), and send the scores back to the box, where the dashboard reads them. Training
keeps the whole GPU. Copying runs beside scoring, so each checkpoint's copy on the box is freed as soon as its weights
are here intact, however long scoring takes (the newest stays until the next one arrives, or the run ends). Ends when
the run has finished and every kept checkpoint is scored.

  .venv/bin/python eval/follow.py chrysalis-5 --box root@HOST --port PORT      # on the Mac, repo root
  .venv/bin/python eval/follow.py chrysalis-2 --box root@HOST --port PORT --once   # a finished run's checkpoints here
"""
import argparse
import fcntl
import glob
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402  (eval/core.py: load, core, MAX_LEN)
from tokenizers import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--box", default=os.environ.get("CHRYSALIS_BOX"), help="user@host of the GPU box")
ap.add_argument("--port", default=os.environ.get("CHRYSALIS_PORT", "22"))
ap.add_argument("--data", default="data", help="holds eval_bundle/")
ap.add_argument("--poll", type=int, default=120, help="seconds between looks at the box")
ap.add_argument("--once", action="store_true", help="a finished run: score the checkpoints already here, send, exit")
args = ap.parse_args()
os.nice(10)  # scoring yields the CPU to the user's own work (the GPU scheduler already favours the window server)
if not args.box:
    raise SystemExit("--box user@host (or CHRYSALIS_BOX) is required")

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
local = os.path.join(repo, "checkpoints", args.run)
remote = f"chrysalis/runs/{args.run}"
evals = os.path.join(local, "evals.jsonl")
os.makedirs(local, exist_ok=True)
tok = Tokenizer.from_file(os.path.join(repo, "tokenizer", "tokenizer.json"))
bundle = os.path.join(args.data, "eval_bundle")
lock, scoring, copied = threading.Lock(), {}, threading.Event()  # scoring: the checkpoint being scored now


def ssh(cmd):
    return subprocess.run(["ssh", "-p", args.port, args.box, cmd], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True).stdout


def rsync(src, dst):
    subprocess.run(["rsync", "-a", "-e", f"ssh -p {args.port}", src, dst], stdin=subprocess.DEVNULL, capture_output=True)


def scored():  # steps already scored here by this version of the suite
    if not os.path.exists(evals):
        return set()
    return {r["step"] for r in map(json.loads, open(evals)) if r.get("suite") == core.SUITE}


def mark():  # the dashboard's marker for the checkpoint being scored, its time a heartbeat (a dead follower's expires)
    with lock:
        ssh(f"echo '{json.dumps(dict(scoring, time=round(time.time(), 2), where='mac'))}' > {remote}/evaluating.json"
            if scoring else f"rm -f {remote}/evaluating.json")


def copy():  # each poll: copy the checkpoints the box kept, free the box's copies that arrived intact
    while True:
        finished = ssh(f"test -f {remote}.DONE && echo yes").strip() == "yes"  # checked first: nothing is kept after it
        rsync(f"{args.box}:{remote}/scored/", local + "/")  # rsync renames each file only once it has fully arrived
        sizes = dict(line.split() for line in ssh(
            f"cd {remote}/scored 2>/dev/null && for d in step_*; do echo $d $(stat -c %s $d/model.safetensors); done"
        ).splitlines() if len(line.split()) == 2)
        newest = max(sizes, default=None)
        for name, size in sizes.items():  # the newest only once the run ended: keep.sh would link it again meanwhile
            here = os.path.join(local, name, "model.safetensors")
            if (name != newest or finished) and os.path.exists(here) and os.path.getsize(here) == int(size):
                ssh(f"rm -rf {remote}/scored/{name}")
                sizes[name] = None
        if scoring:
            mark()
        if finished and not any(sizes.values()):
            copied.set()
            return
        time.sleep(args.poll)


if not os.path.exists(evals):  # start from the box's scores (a resumed run), so the copy sent back never drops them
    rsync(f"{args.box}:{remote}/evals.jsonl", evals)
copier = threading.Thread(target=copy, daemon=True)
if args.once:
    copied.set()  # nothing to copy: the loop below ends once every local checkpoint is scored
else:
    copier.start()
while True:
    alive = copier.is_alive()  # read first: once it has stopped, everything it copied is already here
    ready = [p for p in sorted(glob.glob(os.path.join(local, "step_*"))) if int(p.rsplit("_", 1)[1]) not in scored()
             and all(os.path.exists(os.path.join(p, f)) for f in ("model.safetensors", "meta.json"))]
    if not ready:
        if not alive:
            break
        time.sleep(10)
        continue
    gpu = open("/tmp/chrysalis-mps.lock", "w")  # one Mac GPU job at a time: wait for any other (benchmarks) to end
    fcntl.flock(gpu, fcntl.LOCK_EX)
    started = time.time()
    model, meta = core.load(None, ready[0])
    with lock:
        scoring.update(step=meta["step"], started=round(started, 2))
    mark()
    s = core.suite(model, tok, bundle)
    del model
    gpu.close()  # frees the lock
    rec = dict(step=meta["step"], tokens=meta["tokens_seen"], started=round(started, 2), time=round(time.time(), 2),
               suite=core.SUITE, bench=s["bench"], tasks=s["tasks"], where="mac")
    with open(evals, "a") as f:
        f.write(json.dumps(rec) + "\n")
    rsync(evals, f"{args.box}:{remote}/evals.jsonl")  # the score first, then the marker goes: never a gap between
    with lock:
        scoring.clear()
    mark()
    print(f"step {meta['step']}: CORE {s['bench']['CORE']:.4f} in {(time.time() - started) / 60:.1f} min", flush=True)
if not copied.is_set():
    raise SystemExit("copying stopped before the run finished (its error is above); start eval/follow.py again")
print("run finished; every kept checkpoint is here and scored", flush=True)
